# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
Evaluate a trained MARL checkpoint WITH the RAN SLA guardrail wrapper.

This does not modify your existing evaluate_marl.py.

Run (from project root):
  set PYTHONPATH=src
  python scripts/evaluate_marl_guardrail.py --data_dir data/raw --ckpt models/marl_ckpt_epoch10.pt --episodes 50 --use_predictor
  python scripts/evaluate_marl_guardrail.py --data_dir data/raw --ckpt models/marl_ckpt_epoch10.pt --episodes 50 --use_predictor --noise 0.02 --dropout 0.01
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch

from sc_marl.data.trace_store import TraceStore
from sc_marl.env.subcarrier_env import SubcarrierAllocationEnv
from sc_marl.algos.train_marl import SharedActor, build_agent_obs

try:
    from sc_marl.forecasting.predictor_wrapper import PredictorWrapper
    HAS_PRED = True
except Exception:
    HAS_PRED = False

from sc_marl.safety.ran_guardrail import RANSlaGuardrailWrapper


def choose_action(actor: SharedActor, per_agent_obs: np.ndarray, device: str) -> np.ndarray:
    """Deterministic policy: argmax logits per agent."""
    with torch.no_grad():
        x = torch.from_numpy(per_agent_obs.astype(np.float32)).to(device)
        logits = actor(x)
        return torch.argmax(logits, dim=-1).cpu().numpy().astype(np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--ckpt", required=True, help="path to marl checkpoint .pt")
    parser.add_argument("--episodes", type=int, default=50)

    parser.add_argument("--use_predictor", action="store_true")
    parser.add_argument("--predictor_ckpt", default="models/forecaster_h8_hid128_best.pt")

    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--delay", type=int, default=0)

    parser.add_argument("--sla_ran", type=float, default=0.98, help="SLA threshold for RAN ratio served/offered")
    parser.add_argument("--guard_use_prediction", action="store_true", help="Use pred_offered if available (recommended)")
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
            raise RuntimeError("PredictorWrapper not importable.")
        if not Path(args.predictor_ckpt).exists():
            raise FileNotFoundError(f"Predictor checkpoint not found: {args.predictor_ckpt}")
        env = PredictorWrapper(env, checkpoint=args.predictor_ckpt, device=device, past_k=8)

    env = RANSlaGuardrailWrapper(env, sla_target_ran=args.sla_ran, use_prediction=args.guard_use_prediction)

    # Infer dims
    obs0, _ = env.reset()
    env.observe(obs0)  # important for guardrail
    per_agent0 = build_agent_obs(obs0)
    S, feat = per_agent0.shape
    n_actions = env.action_space.nvec[0]

    # Load policy
    ckpt = torch.load(args.ckpt, map_location=device)
    hidden = int(ckpt["args"].get("hidden", 128)) if "args" in ckpt else 128
    actor = SharedActor(obs_dim=feat, hidden=hidden, n_actions=n_actions).to(device)
    actor.load_state_dict(ckpt["actor_state"])
    actor.eval()

    # Metrics
    total_steps = 0
    rewards = []
    blocked_totals = []
    reconfigs = []
    sla_viol_steps = 0

    guard_steps_any = 0
    guard_spoke_interventions = 0

    for ep in range(args.episodes):
        obs, info = env.reset()
        env.observe(obs)
        done = False
        trunc = False

        while not done and not trunc:
            per_agent = build_agent_obs(obs)
            action = choose_action(actor, per_agent, device=device)

            obs, r, done, trunc, info = env.step(action)
            env.observe(obs)

            rewards.append(float(r))
            blk = info.get("blocked")
            if blk is not None:
                blocked_totals.append(float(np.sum(blk)))
            reconfigs.append(int(info.get("reconfigs_total", 0)))

            # SLA violation check using true offered/served from info (if present)
            offered_true = info.get("offered_true")
            served = info.get("served")
            if offered_true is not None and served is not None:
                ran_idx = 1
                off = offered_true[:, ran_idx]
                srv = served[:, ran_idx]
                ratio = np.where(off > 1e-6, srv / (off + 1e-6), 1.0)
                if np.any(ratio < args.sla_ran):
                    sla_viol_steps += 1

            # Guardrail stats
            guard_steps_any = int(info.get("guardrail_steps_with_any_intervention", guard_steps_any))
            guard_spoke_interventions = int(info.get("guardrail_total_spoke_interventions", guard_spoke_interventions))

            total_steps += 1

    avg_reward = float(np.mean(rewards)) if rewards else 0.0
    avg_blocked = float(np.mean(blocked_totals)) if blocked_totals else 0.0
    avg_reconf = float(np.mean(reconfigs)) if reconfigs else 0.0
    pct_sla_viol = float(100.0 * sla_viol_steps / max(1, total_steps))

    pct_guard_steps = float(100.0 * guard_steps_any / max(1, total_steps))

    print("\n=== MARL + Guardrail Evaluation Summary ===")
    print(f"episodes: {args.episodes}")
    print(f"steps: {total_steps}")
    print(f"avg_reward: {avg_reward}")
    print(f"avg_blocked_total_gbps: {avg_blocked}")
    print(f"avg_reconfigs_per_step: {avg_reconf}")
    print(f"pct_steps_any_ran_sla_viol: {pct_sla_viol}")
    print(f"use_predictor: {bool(args.use_predictor)}")
    print(f"guard_use_prediction: {bool(args.guard_use_prediction)}")
    print(f"guard_steps_with_any_intervention_pct: {pct_guard_steps}")
    print(f"guard_total_spoke_interventions: {guard_spoke_interventions}")
    print(f"noise_std_pct: {args.noise}")
    print(f"dropout_prob: {args.dropout}")
    print(f"delay_steps: {args.delay}")
    print(f"ckpt: {args.ckpt}")


if __name__ == "__main__":
    main()