"""
train_marl.py

Lightweight parameter-shared multi-agent PPO trainer.

Usage (from project root):
  set PYTHONPATH=src && python -m sc_marl.algos.train_marl --help

Key ideas:
- One shared actor network applied per-agent.
- Centralized critic that sees the concatenated per-agent observations.
- On-policy PPO with GAE.
- Works with SubcarrierAllocationEnv, optionally wrapped with PredictorWrapper.

Notes:
- This is a pedagogical trainer (CPU-friendly). For larger experiments use RLlib / Stable Baselines / CleanRL.
- The actor outputs logits over n_actions (35) for each agent independently.

"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from typing import List, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

import gymnasium as gym

from sc_marl.data.trace_store import TraceStore
from sc_marl.env.subcarrier_env import SubcarrierAllocationEnv

# Optional predictor wrapper
try:
    from sc_marl.forecasting.predictor_wrapper import PredictorWrapper

    _HAS_PRED = True
except Exception:
    _HAS_PRED = False


# --------------------------
# Utilities: build obs -> per-agent vectors
# --------------------------

def build_agent_obs(obs: dict) -> np.ndarray:
    """Convert env observation dict to per-agent observation matrix (S, feat)."""

    offered = obs["offered_obs"]  # (S,C)
    prev_alloc = obs["prev_alloc"]  # (S,C)
    last_reconf = obs["last_reconf"]  # (S,)
    objective = obs["objective"].reshape(-1)  # (5,)
    tfrac = obs["t_frac"].reshape(-1)  # (1,)
    pred = obs.get("pred_offered", np.zeros_like(offered))  # (S,C)

    S, _ = offered.shape
    per_agent = []
    for s in range(S):
        vec = np.concatenate(
            [
                offered[s].reshape(-1),
                pred[s].reshape(-1),
                prev_alloc[s].reshape(-1),
                np.array([last_reconf[s]], dtype=np.float32),
                objective.astype(np.float32),
                tfrac.astype(np.float32),
            ]
        )
        per_agent.append(vec)
    return np.stack(per_agent, axis=0).astype(np.float32)


# --------------------------
# Networks
# --------------------------

def mlp(in_dim: int, hidden_sizes: List[int], out_dim: int, activation=nn.Tanh):
    layers: List[nn.Module] = []
    last = in_dim
    for h in hidden_sizes:
        layers.append(nn.Linear(last, h))
        layers.append(activation())
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class SharedActor(nn.Module):
    def __init__(self, obs_dim: int, hidden: int, n_actions: int):
        super().__init__()
        self.net = mlp(obs_dim, [hidden, hidden], hidden, activation=nn.ReLU)
        self.logits = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits(self.net(x))


class CentralizedCritic(nn.Module):
    def __init__(self, global_obs_dim: int, hidden: int):
        super().__init__()
        self.net = mlp(global_obs_dim, [hidden, hidden], 1, activation=nn.ReLU)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# --------------------------
# Runner / Trainer
# --------------------------

def collect_rollout(env: gym.Env, actor: SharedActor, device: str, rollout_steps: int) -> Dict:
    obs_list: List[np.ndarray] = []
    obs_next_list: List[np.ndarray] = []
    actions_list: List[np.ndarray] = []
    logp_list: List[np.ndarray] = []
    rewards_list: List[float] = []
    dones_list: List[bool] = []
    truncs_list: List[bool] = []
    infos: List[dict] = []

    obs, _info = env.reset()
    per_agent_obs = build_agent_obs(obs)

    for _ in range(rollout_steps):
        with torch.no_grad():
            x = torch.from_numpy(per_agent_obs).to(device)
            logits = actor(x)
            dist = torch.distributions.Categorical(logits=logits)
            acts = dist.sample().cpu().numpy().astype(np.int64)
            logp = dist.log_prob(torch.from_numpy(acts).to(device)).cpu().numpy()

        obs_next, reward, terminated, truncated, info = env.step(acts)

        obs_list.append(per_agent_obs.copy())
        obs_next_list.append(build_agent_obs(obs_next).copy())
        actions_list.append(acts.copy())
        logp_list.append(logp.copy())
        rewards_list.append(float(reward))
        dones_list.append(bool(terminated))
        truncs_list.append(bool(truncated))
        infos.append(info)

        if terminated or truncated:
            obs, _ = env.reset()
            per_agent_obs = build_agent_obs(obs)
        else:
            per_agent_obs = build_agent_obs(obs_next)

    return {
        "obs": np.asarray(obs_list),
        "obs_next": np.asarray(obs_next_list),
        "actions": np.asarray(actions_list),
        "logp": np.asarray(logp_list),
        "rewards": np.asarray(rewards_list),
        "dones": np.asarray(dones_list),
        "truncated": np.asarray(truncs_list),
        "infos": infos,
    }


def compute_gae(rollout: Dict, critic: CentralizedCritic, device: str, gamma: float, lam: float) -> Dict:
    obs = rollout["obs"]
    obs_next = rollout["obs_next"]
    rewards = rollout["rewards"].astype(np.float32)
    dones = rollout["dones"].astype(np.float32)

    T, S, feat = obs.shape
    global_obs = obs.reshape(T, S * feat).astype(np.float32)
    global_obs_next = obs_next.reshape(T, S * feat).astype(np.float32)

    with torch.no_grad():
        v = critic(torch.from_numpy(global_obs).to(device)).cpu().numpy().astype(np.float32)
        v_next = critic(torch.from_numpy(global_obs_next).to(device)).cpu().numpy().astype(np.float32)

    not_done = 1.0 - np.clip(dones, 0.0, 1.0)
    deltas = rewards + gamma * v_next * not_done - v

    advantages = np.zeros_like(deltas, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        gae = deltas[t] + gamma * lam * not_done[t] * gae
        advantages[t] = gae

    returns = advantages + v
    advantages = (advantages - float(np.mean(advantages))) / (float(np.std(advantages)) + 1e-8)

    return {"advantages": advantages, "returns": returns, "values": v}


def ppo_update(
    actor: SharedActor,
    critic: CentralizedCritic,
    optimizer: Adam,
    rollout: Dict,
    gae_out: Dict,
    device: str,
    clip: float,
    epochs: int,
    batch_size: int,
    ent_coef: float,
    vf_coef: float,
    max_grad_norm: float,
):
    obs = rollout["obs"]
    T, S, feat = obs.shape

    obs_actor = obs.reshape(T * S, feat)
    actions = rollout["actions"].reshape(T * S)
    logp_old = rollout["logp"].reshape(T * S)

    advantages = np.repeat(gae_out["advantages"], S)
    returns_time = gae_out["returns"].astype(np.float32)

    dataset_size = obs_actor.shape[0]
    inds = np.arange(dataset_size)

    obs_act_t = torch.from_numpy(obs_actor.astype(np.float32)).to(device)
    actions_t = torch.from_numpy(actions.astype(np.int64)).to(device)
    logp_old_t = torch.from_numpy(logp_old.astype(np.float32)).to(device)
    advantages_t = torch.from_numpy(advantages.astype(np.float32)).to(device)

    global_obs_full = torch.from_numpy(obs.reshape(T, S * feat).astype(np.float32)).to(device)
    returns_time_t = torch.from_numpy(returns_time).to(device)

    for _ in range(epochs):
        np.random.shuffle(inds)
        for start in range(0, dataset_size, batch_size):
            mb_inds = inds[start : start + batch_size]

            mb_obs = obs_act_t[mb_inds]
            mb_actions = actions_t[mb_inds]
            mb_logp_old = logp_old_t[mb_inds]
            mb_adv = advantages_t[mb_inds]

            logits = actor(mb_obs)
            dist = torch.distributions.Categorical(logits=logits)
            mb_logp = dist.log_prob(mb_actions)
            mb_entropy = dist.entropy().mean()

            ratio = torch.exp(mb_logp - mb_logp_old)
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * mb_adv
            policy_loss = -torch.mean(torch.min(surr1, surr2))

            t_inds = torch.from_numpy((mb_inds // S).astype(np.int64)).to(device)
            t_unique = torch.unique(t_inds)
            v_preds_t = critic(global_obs_full[t_unique])
            value_loss = torch.mean((returns_time_t[t_unique] - v_preds_t) ** 2)

            loss = policy_loss + vf_coef * value_loss - ent_coef * mb_entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), max_grad_norm)
            optimizer.step()


# --------------------------
# Evaluation (for early stopping)
# --------------------------

def evaluate_policy(env: gym.Env, actor: SharedActor, device: str, eval_episodes: int) -> Dict[str, float]:
    actor.eval()
    rewards_all: List[float] = []
    blocked_all: List[float] = []
    reconf_all: List[float] = []

    with torch.no_grad():
        for _ in range(eval_episodes):
            obs, _ = env.reset()
            done = False
            trunc = False
            ep_reward = 0.0
            while not (done or trunc):
                per_agent_obs = build_agent_obs(obs)
                x = torch.from_numpy(per_agent_obs).to(device)
                logits = actor(x)
                acts = torch.argmax(logits, dim=-1).cpu().numpy().astype(np.int64)

                obs, r, done, trunc, info = env.step(acts)
                ep_reward += float(r)

                blk = info.get("blocked")
                blocked_all.append(float(np.sum(blk)) if blk is not None else 0.0)
                reconf_all.append(float(info.get("reconfigs_total", 0)))

            rewards_all.append(ep_reward)

    actor.train()
    return {
        "reward": float(np.mean(rewards_all)) if rewards_all else 0.0,
        "blocked": float(np.mean(blocked_all)) if blocked_all else 0.0,
        "reconf": float(np.mean(reconf_all)) if reconf_all else 0.0,
    }


def _auto_find_predictor_ckpt(models_dir: str) -> str | None:
    candidates = [
        os.path.join(models_dir, "forecaster_h8_hid128_best.pt"),
        os.path.join(models_dir, "forecaster_h8_hid128.pt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


# --------------------------
# Main training loop
# --------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--checkpoint_dir", default="models", help="where to save policy checkpoints")

    # PPO
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--rollout_steps", type=int, default=200)
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.01)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--save_every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)

    # Predictor
    parser.add_argument("--use_predictor", action="store_true", help="Wrap env with PredictorWrapper")
    parser.add_argument("--predictor_ckpt", default=None, help="Path to forecaster checkpoint (defaults to *_best.pt if present)")

    # Train/val split & early stopping
    parser.add_argument("--max_traces", type=int, default=60)
    parser.add_argument("--val_frac", type=float, default=0.2)
    parser.add_argument("--val_every", type=int, default=20)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--early_stop", action="store_true")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--stop_metric", choices=["blocked", "reward"], default="blocked")

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    store = TraceStore(args.data_dir)
    metas_all = store.list_trace_metas()
    if args.max_traces is not None and args.max_traces > 0:
        metas_all = metas_all[: args.max_traces]

    rng = np.random.RandomState(args.seed)
    idx = np.arange(len(metas_all))
    rng.shuffle(idx)
    metas_all = [metas_all[i] for i in idx]

    n_val = max(1, int(len(metas_all) * args.val_frac))
    val_metas = metas_all[:n_val]
    train_metas = metas_all[n_val:]
    if len(train_metas) == 0:
        raise RuntimeError("Not enough traces for train split; reduce --val_frac or increase --max_traces.")

    env = SubcarrierAllocationEnv(trace_store=store, metas=train_metas, telemetry_noise_std_pct=0.0)
    val_env = SubcarrierAllocationEnv(trace_store=store, metas=val_metas, telemetry_noise_std_pct=0.0)

    if args.use_predictor:
        if not _HAS_PRED:
            raise RuntimeError("PredictorWrapper not available; train forecaster and ensure sc_marl.forecasting.predictor_wrapper is importable.")

        pred_ckpt = args.predictor_ckpt or _auto_find_predictor_ckpt(args.checkpoint_dir)
        if pred_ckpt is None:
            raise FileNotFoundError(
                "Predictor checkpoint not found. Pass --predictor_ckpt or place models/forecaster_h8_hid128_best.pt"
            )

        print(f"Using predictor checkpoint: {pred_ckpt}")
        env = PredictorWrapper(env, checkpoint=pred_ckpt, device=device, past_k=8)
        val_env = PredictorWrapper(val_env, checkpoint=pred_ckpt, device=device, past_k=8)

    # infer dims
    obs0, _ = env.reset()
    per_agent_obs0 = build_agent_obs(obs0)
    S, feat = per_agent_obs0.shape
    n_actions = env.action_space.nvec[0]
    print(f"Detected S={S}, per-agent feat={feat}, n_actions={n_actions}")
    print(f"Traces: train={len(train_metas)} val={len(val_metas)} (max_traces={len(metas_all)})")

    actor = SharedActor(obs_dim=feat, hidden=args.hidden, n_actions=n_actions).to(device)
    critic = CentralizedCritic(global_obs_dim=(S * feat), hidden=args.hidden).to(device)
    optimizer = Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    best_path = os.path.join(args.checkpoint_dir, "marl_best.pt")
    best_metric = float("inf") if args.stop_metric == "blocked" else -float("inf")
    no_improve = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        rollout = collect_rollout(env, actor, device=device, rollout_steps=args.rollout_steps)
        gae_out = compute_gae(rollout, critic, device=device, gamma=args.gamma, lam=args.lam)

        ppo_update(
            actor,
            critic,
            optimizer,
            rollout,
            gae_out,
            device=device,
            clip=args.clip,
            epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            max_grad_norm=args.max_grad_norm,
        )

        rewards = rollout["rewards"]
        avg_reward = float(np.mean(rewards))

        total_blocked = []
        total_reconfigs = []
        for info in rollout["infos"]:
            blk = info.get("blocked")
            total_blocked.append(float(np.sum(blk)) if blk is not None else 0.0)
            total_reconfigs.append(int(info.get("reconfigs_total", 0)))

        avg_blocked = float(np.mean(total_blocked)) if total_blocked else 0.0
        avg_reconf = float(np.mean(total_reconfigs)) if total_reconfigs else 0.0

        elapsed = time.time() - start_time
        print(
            f"[train ep {epoch}] avg_reward={avg_reward:.3f} avg_blocked={avg_blocked:.3f} "
            f"avg_reconf={avg_reconf:.3f} elapsed={elapsed:.1f}s"
        )

        if epoch % args.val_every == 0:
            val_stats = evaluate_policy(val_env, actor, device=device, eval_episodes=args.eval_episodes)
            print(
                f"[VAL ep {epoch}] reward={val_stats['reward']:.3f} blocked={val_stats['blocked']:.3f} reconf={val_stats['reconf']:.3f}"
            )

            current = val_stats[args.stop_metric]
            improved = False
            if args.stop_metric == "blocked":
                improved = current < best_metric - args.min_delta
            else:
                improved = current > best_metric + args.min_delta

            if improved:
                best_metric = current
                no_improve = 0
                ckpt = {
                    "actor_state": actor.state_dict(),
                    "critic_state": critic.state_dict(),
                    "args": vars(args),
                    "val_stats": val_stats,
                    "best_metric": best_metric,
                    "stop_metric": args.stop_metric,
                }
                tmp_path = best_path + ".tmp"
                torch.save(ckpt, tmp_path)
                shutil.move(tmp_path, best_path)
                if args.stop_metric == "blocked":
                    print(f"  Saved BEST checkpoint -> {best_path} (best_blocked={best_metric:.6f})")
                else:
                    print(f"  Saved BEST checkpoint -> {best_path} (best_reward={best_metric:.6f})")
            else:
                no_improve += 1
                print(f"  No improvement in {args.stop_metric} for {no_improve}/{args.patience} val checks")

            if args.early_stop and no_improve >= args.patience:
                print(f"Early stopping: best_{args.stop_metric}={best_metric:.3f}")
                break

        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt = {"actor_state": actor.state_dict(), "critic_state": critic.state_dict(), "args": vars(args)}
            fname = os.path.join(args.checkpoint_dir, f"marl_ckpt_epoch{epoch}.pt")
            torch.save(ckpt, fname)
            print("Saved checkpoint:", fname)

    print(f"Done. Best checkpoint (if any): {best_path}")


if __name__ == "__main__":
    main()
