#!/usr/bin/env python3
"""
scripts/train_marl_experiment.py

"Proper" MARL training wrapper:
- trace-level train/val/test split
- train on train metas only
- periodic evaluation on val metas
- save best checkpoint based on val metric (default: minimize blocked traffic)
- optional predictor wrapper with configurable checkpoint path

Run from repo root:
  set PYTHONPATH=src
  python scripts/train_marl_experiment.py --data_dir data/raw --epochs 1000 --rollout_steps 200 --eval_every 20 --eval_episodes 20 --use_predictor --predictor_ckpt models/forecaster_h8_hid128_best.pt --normalize_pred

Notes:
- Uses your existing PPO implementation in sc_marl.algos.train_marl
- Uses SubcarrierAllocationEnv(metas=...) to control which traces are used
"""

from __future__ import annotations
import argparse
import os
import time
import math
import random
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch

from sc_marl.data.trace_store import TraceStore, TraceMeta
from sc_marl.env.subcarrier_env import SubcarrierAllocationEnv

# Reuse existing PPO code
import sc_marl.algos.train_marl as tm

# Optional predictor wrapper
try:
    from sc_marl.forecasting.predictor_wrapper import PredictorWrapper
    _HAS_PRED = True
except Exception:
    _HAS_PRED = False


def split_metas(metas: List[TraceMeta], val_frac: float, test_frac: float, seed: int) -> Tuple[List[TraceMeta], List[TraceMeta], List[TraceMeta]]:
    idxs = list(range(len(metas)))
    random.Random(seed).shuffle(idxs)
    n_test = int(math.ceil(len(metas) * test_frac))
    n_val = int(math.ceil(len(metas) * val_frac))
    test_idx = idxs[:n_test]
    val_idx = idxs[n_test:n_test + n_val]
    train_idx = idxs[n_test + n_val:]
    return [metas[i] for i in train_idx], [metas[i] for i in val_idx], [metas[i] for i in test_idx]


@dataclass
class EvalSummary:
    avg_reward: float
    avg_blocked: float
    avg_reconf: float
    pct_steps_any_ran_sla_viol: float


def evaluate_policy(
    env: SubcarrierAllocationEnv,
    actor: tm.SharedActor,
    device: str,
    episodes: int = 10,
    max_steps_per_ep: Optional[int] = None,
) -> EvalSummary:
    """
    Run deterministic-ish evaluation (still samples actions from policy distribution).
    Collects avg reward, avg blocked, avg reconfigs, and RAN SLA violation frequency if info provides it.
    """
    actor.eval()
    rewards_all = []
    blocked_all = []
    reconf_all = []
    ran_viol_steps = 0
    total_steps = 0

    with torch.no_grad():
        for _ in range(episodes):
            obs, info = env.reset()
            done = False
            steps = 0
            while not done:
                per_agent_obs = tm.build_agent_obs(obs)  # (S,feat)
                x = torch.from_numpy(per_agent_obs).to(device)
                logits = actor(x)
                dist = torch.distributions.Categorical(logits=logits)
                acts = dist.sample().cpu().numpy().astype(np.int64)

                obs, reward, done, truncated, info = env.step(acts)
                rewards_all.append(float(reward))

                blk = info.get("blocked")
                if blk is not None:
                    blocked_all.append(float(np.sum(blk)))
                else:
                    blocked_all.append(0.0)

                reconf_all.append(int(info.get("reconfigs_total", 0)))

                # If env info contains per-step SLA violation boolean, track it.
                # Your guardrail eval already computes this, but env may not expose it here.
                # We try best-effort: if info has "ran_sla_viol" bool.
                if info.get("ran_sla_viol") is True:
                    ran_viol_steps += 1

                total_steps += 1
                steps += 1
                if truncated:
                    break
                if max_steps_per_ep is not None and steps >= max_steps_per_ep:
                    break

    actor.train()
    avg_reward = float(np.mean(rewards_all)) if rewards_all else 0.0
    avg_blocked = float(np.mean(blocked_all)) if blocked_all else 0.0
    avg_reconf = float(np.mean(reconf_all)) if reconf_all else 0.0
    pct_viol = (100.0 * ran_viol_steps / max(1, total_steps))
    return EvalSummary(avg_reward=avg_reward, avg_blocked=avg_blocked, avg_reconf=avg_reconf, pct_steps_any_ran_sla_viol=pct_viol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--rollout_steps", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=20)
    ap.add_argument("--eval_episodes", type=int, default=20)

    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--test_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)

    # PPO params (same defaults as train_marl.py)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent_coef", type=float, default=0.01)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--max_grad_norm", type=float, default=0.5)

    # predictor
    ap.add_argument("--use_predictor", action="store_true")
    ap.add_argument("--predictor_ckpt", type=str, default="models/forecaster_h8_hid128_best.pt")
    ap.add_argument("--past_k", type=int, default=8)
    ap.add_argument("--normalize_pred", action="store_true", help="If your PredictorWrapper supports normalization, enable it (optional).")

    # telemetry realism knobs (train-time env corruption)
    ap.add_argument("--telemetry_noise_std_pct", type=float, default=0.0)
    ap.add_argument("--telemetry_dropout_prob", type=float, default=0.0)
    ap.add_argument("--actuation_delay_steps", type=int, default=0)

    # saving
    ap.add_argument("--checkpoint_dir", default="models")
    ap.add_argument("--metric", choices=["blocked", "reward"], default="blocked", help="Model selection metric on val.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    store = TraceStore(args.data_dir)
    metas = store.list_trace_metas()
    train_m, val_m, test_m = split_metas(metas, args.val_frac, args.test_frac, args.seed)
    print(f"Traces: total={len(metas)} train={len(train_m)} val={len(val_m)} test={len(test_m)}")

    # Build envs with the split metas
    env_train = SubcarrierAllocationEnv(
        trace_store=store,
        metas=train_m,
        telemetry_noise_std_pct=args.telemetry_noise_std_pct,
        telemetry_dropout_prob=args.telemetry_dropout_prob,
        actuation_delay_steps=args.actuation_delay_steps,
    )
    env_val = SubcarrierAllocationEnv(trace_store=store, metas=val_m)
    env_test = SubcarrierAllocationEnv(trace_store=store, metas=test_m)

    # Optional predictor wrapper
    if args.use_predictor:
        if not _HAS_PRED:
            raise RuntimeError("PredictorWrapper not available/importable.")
        ckpt_path = Path(args.predictor_ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Predictor checkpoint not found: {ckpt_path}")
        # Keep the interface minimal: PredictorWrapper(env, checkpoint=..., device=..., past_k=...)
        env_train = PredictorWrapper(env_train, checkpoint=str(ckpt_path), device=device, past_k=args.past_k)
        env_val = PredictorWrapper(env_val, checkpoint=str(ckpt_path), device=device, past_k=args.past_k)
        env_test = PredictorWrapper(env_test, checkpoint=str(ckpt_path), device=device, past_k=args.past_k)

    # Infer dimensions
    obs0, _ = env_train.reset()
    per_agent_obs0 = tm.build_agent_obs(obs0)
    S, feat = per_agent_obs0.shape
    n_actions = env_train.action_space.nvec[0]
    print(f"Detected S={S}, per-agent feat={feat}, n_actions={n_actions}")

    actor = tm.SharedActor(obs_dim=feat, hidden=args.hidden, n_actions=n_actions).to(device)
    critic = tm.CentralizedCritic(global_obs_dim=S * feat, hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_score = float("inf") if args.metric == "blocked" else -float("inf")
    best_path = Path(args.checkpoint_dir) / "marl_best.pt"

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        rollout = tm.collect_rollout(env_train, actor, device=device, rollout_steps=args.rollout_steps, gamma=args.gamma)
        gae_out = tm.compute_gae(rollout, critic, device=device, gamma=args.gamma, lam=args.lam)

        tm.ppo_update(
            actor, critic, optimizer, rollout, gae_out,
            device=device, clip=args.clip, epochs=args.ppo_epochs,
            batch_size=args.batch_size, ent_coef=args.ent_coef,
            vf_coef=args.vf_coef, max_grad_norm=args.max_grad_norm
        )

        # Train logging
        avg_reward = float(np.mean(rollout["rewards"]))
        total_blocked = [float(np.sum(info.get("blocked", 0.0))) if info.get("blocked") is not None else 0.0 for info in rollout["infos"]]
        total_reconf = [int(info.get("reconfigs_total", 0)) for info in rollout["infos"]]
        avg_blocked = float(np.mean(total_blocked)) if total_blocked else 0.0
        avg_reconf = float(np.mean(total_reconf)) if total_reconf else 0.0

        if epoch % 10 == 0 or epoch == 1:
            print(f"[train ep {epoch}] avg_reward={avg_reward:.3f} avg_blocked={avg_blocked:.3f} avg_reconf={avg_reconf:.3f} elapsed={time.time()-start:.1f}s")

        # Periodic evaluation on val set
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val = evaluate_policy(env_val, actor, device=device, episodes=args.eval_episodes)
            print(f"[VAL ep {epoch}] reward={val.avg_reward:.3f} blocked={val.avg_blocked:.3f} reconf={val.avg_reconf:.3f} ran_sla_viol%={val.pct_steps_any_ran_sla_viol:.2f}")

            score = val.avg_blocked if args.metric == "blocked" else val.avg_reward
            improved = (score < best_score) if args.metric == "blocked" else (score > best_score)
            if improved:
                best_score = score
                torch.save({
                    "actor_state": actor.state_dict(),
                    "critic_state": critic.state_dict(),
                    "args": vars(args),
                    "best_metric": args.metric,
                    "best_score": best_score,
                }, best_path)
                print(f"  Saved BEST checkpoint -> {best_path} (best_{args.metric}={best_score:.6f})")

    # Final test evaluation using best checkpoint
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        actor.load_state_dict(ckpt["actor_state"])
        actor.eval()

    test = evaluate_policy(env_test, actor, device=device, episodes=args.eval_episodes)
    print("=== FINAL TEST ===")
    print(f"reward={test.avg_reward:.3f} blocked={test.avg_blocked:.3f} reconf={test.avg_reconf:.3f} ran_sla_viol%={test.pct_steps_any_ran_sla_viol:.2f}")
    print(f"Best checkpoint: {best_path}")

if __name__ == "__main__":
    main()