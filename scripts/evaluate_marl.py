#!/usr/bin/env python3
"""
Evaluate a trained MARL policy checkpoint on the SubcarrierAllocationEnv.

Outputs:
- Prints aggregate metrics.
- Optionally writes a CSV to results/marl_eval.csv

Run from project root:
  set PYTHONPATH=src
  python scripts/evaluate_marl.py --data_dir data/raw --ckpt models/marl_ckpt_epoch10.pt --episodes 50
  python scripts/evaluate_marl.py --data_dir data/raw --ckpt models/marl_ckpt_epoch10.pt --episodes 50 --noise 0.02 --dropout 0.01
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from sc_marl.data.trace_store import TraceStore
from sc_marl.env.subcarrier_env import SubcarrierAllocationEnv
from sc_marl.algos.train_marl import SharedActor, build_agent_obs  # reuse existing code

try:
    from sc_marl.forecasting.predictor_wrapper import PredictorWrapper
    HAS_PRED = True
except Exception:
    HAS_PRED = False


def choose_action(actor: SharedActor, per_agent_obs: np.ndarray, device: str) -> np.ndarray:
    """
    Deterministic action: argmax over logits per agent.
    per_agent_obs: (S, feat)
    returns action: (S,)
    """
    with torch.no_grad():
        x = torch.from_numpy(per_agent_obs.astype(np.float32)).to(device)
        logits = actor(x)
        acts = torch.argmax(logits, dim=-1).cpu().numpy().astype(np.int64)
    return acts


def eval_policy(env, actor: SharedActor, device: str, episodes: int, sla_ran: float = 0.98):
    rewards = []
    blocked_totals = []
    reconfigs = []
    sla_viol_steps = 0
    total_steps = 0

    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        trunc = False

        while not done and not trunc:
            per_agent = build_agent_obs(obs)  # (S, feat)
            action = choose_action(actor, per_agent, device=device)
            obs, r, done, trunc, info = env.step(action)

            rewards.append(float(r))
            blk = info.get("blocked")
            if blk is not None:
                blocked_totals.append(float(np.sum(blk)))
            reconfigs.append(int(info.get("reconfigs_total", 0)))

            # SLA violation check for RAN
            offered_true = info.get("offered_true")  # (S,C)
            served = info.get("served")              # (S,C)
            if offered_true is not None and served is not None:
                ran_idx = 1
                off = offered_true[:, ran_idx]
                srv = served[:, ran_idx]
                ratio = np.where(off > 1e-6, srv / (off + 1e-6), 1.0)
                if np.any(ratio < sla_ran):
                    sla_viol_steps += 1

            total_steps += 1

    out = {
        "episodes": episodes,
        "steps": total_steps,
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "avg_blocked_total_gbps": float(np.mean(blocked_totals)) if blocked_totals else 0.0,
        "avg_reconfigs_per_step": float(np.mean(reconfigs)) if reconfigs else 0.0,
        "pct_steps_any_ran_sla_viol": float(100.0 * sla_viol_steps / max(1, total_steps)),
    }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--ckpt", required=True, help="path to marl checkpoint .pt")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--use_predictor", action="store_true", help="wrap env with predictor (needs forecaster checkpoint)")
    parser.add_argument("--predictor_ckpt", default="models/forecaster_h8_hid128_best.pt")
    parser.add_argument("--noise", type=float, default=0.0, help="telemetry noise std pct, e.g. 0.02")
    parser.add_argument("--dropout", type=float, default=0.0, help="telemetry dropout probability")
    parser.add_argument("--delay", type=int, default=0, help="actuation delay steps")
    parser.add_argument("--sla_ran", type=float, default=0.98)
    parser.add_argument("--out_csv", default=None, help="optional path to write CSV")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    store = TraceStore(args.data_dir)
    metas = store.list_trace_metas()

    env = SubcarrierAllocationEnv(
        trace_store=store,
        metas=metas,
        telemetry_noise_std_pct=args.noise,
        telemetry_dropout_prob=args.dropout,
        actuation_delay_steps=args.delay,
    )

    if args.use_predictor:
        if not HAS_PRED:
            raise RuntimeError("PredictorWrapper not importable; ensure sc_marl.forecasting.predictor_wrapper exists.")
        if not Path(args.predictor_ckpt).exists():
            raise FileNotFoundError(f"Predictor checkpoint not found: {args.predictor_ckpt}")
        env = PredictorWrapper(env, checkpoint=args.predictor_ckpt, device=device, past_k=8)

    # infer dimensions
    obs0, _ = env.reset()
    per_agent0 = build_agent_obs(obs0)
    S, feat = per_agent0.shape
    n_actions = env.action_space.nvec[0]

    # load marl checkpoint
    ckpt = torch.load(args.ckpt, map_location=device)
    hidden = int(ckpt["args"].get("hidden", 128)) if "args" in ckpt else 128

    actor = SharedActor(obs_dim=feat, hidden=hidden, n_actions=n_actions).to(device)
    actor.load_state_dict(ckpt["actor_state"])
    actor.eval()

    results = eval_policy(env, actor, device=device, episodes=args.episodes, sla_ran=args.sla_ran)

    # enrich output
    results.update(
        {
            "ckpt": args.ckpt,
            "use_predictor": bool(args.use_predictor),
            "noise_std_pct": float(args.noise),
            "dropout_prob": float(args.dropout),
            "delay_steps": int(args.delay),
        }
    )

    print("\n=== MARL Evaluation Summary ===")
    for k, v in results.items():
        print(f"{k}: {v}")

    if args.out_csv:
        os.makedirs(Path(args.out_csv).parent, exist_ok=True)
        pd.DataFrame([results]).to_csv(args.out_csv, index=False)
        print(f"\nWrote: {args.out_csv}")


if __name__ == "__main__":
    main()