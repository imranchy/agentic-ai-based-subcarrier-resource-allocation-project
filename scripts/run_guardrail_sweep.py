#!/usr/bin/env python3
"""
run_guardrail_sweep.py

Generate a cross-configuration guardrail sweep CSV for the trained MARL policy.

This expands the sweep from:
    scenario x sla_target_ran

to:
    scenario x sla_target_ran x ran_capacity_factor x pon_capacity_factor x la_spacing x predictor_enabled

Run from project root:
    set PYTHONPATH=src
    python scripts/run_guardrail_sweep.py ^
      --data_dir data/raw ^
      --ckpt models/marl_best.pt ^
      --predictor_ckpt models/forecaster_h8_hid128_best.pt ^
      --episodes 50 ^
      --out results/guardrail_sweep.csv

Notes:
- If your SubcarrierAllocationEnv does not yet accept ran_capacity_factor / pon_capacity_factor / la_spacing,
  this script will warn and continue. You should then update:
      src/sc_marl/env/subcarrier_env.py
- The policy is evaluated deterministically (argmax actions).
"""

from __future__ import annotations

import argparse
import inspect
import os
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import torch

from sc_marl.data.trace_store import TraceStore
from sc_marl.env.subcarrier_env import SubcarrierAllocationEnv

# Reuse model definitions and observation builder from trainer
from sc_marl.algos.train_marl import SharedActor, build_agent_obs

# Optional predictor wrapper
try:
    from sc_marl.forecasting.predictor_wrapper import PredictorWrapper
    _HAS_PRED = True
except Exception:
    _HAS_PRED = False

# Optional guardrail wrapper
try:
    from sc_marl.safety.ran_guardrail import RANSlaGuardrailWrapper
    _HAS_GUARD = True
except Exception:
    _HAS_GUARD = False


# -----------------------------
# Sweep parameter grids
# -----------------------------
SLA_TARGETS = [0.95, 0.97]
RAN_FACTORS = [0.8, 0.9]
PON_FACTORS = [0.8, 0.9]
LA_SPACING_VALUES = [1, 2]
PREDICTOR_MODES = [True]

SCENARIOS = {
    "clean": {"noise": 0.00, "dropout": 0.00, "delay": 0},
    "mild":  {"noise": 0.02, "dropout": 0.01, "delay": 0},
    "harsh": {"noise": 0.05, "dropout": 0.03, "delay": 1},
}


# -----------------------------
# Helpers
# -----------------------------
def _accepted_kwargs(cls_or_fn, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return only kwargs accepted by the target signature.
    """
    sig = inspect.signature(cls_or_fn)
    accepted = {}
    for k, v in kwargs.items():
        if k in sig.parameters:
            accepted[k] = v
    return accepted


def _unsupported_kwargs(cls_or_fn, kwargs: Dict[str, Any]) -> List[str]:
    sig = inspect.signature(cls_or_fn)
    return [k for k in kwargs if k not in sig.parameters]


def build_env(
    store: TraceStore,
    metas: List[Any],
    scenario_cfg: Dict[str, Any],
    sla_target_ran: float,
    ran_capacity_factor: float,
    pon_capacity_factor: float,
    la_spacing: int,
    use_predictor: bool,
    predictor_ckpt: Optional[str],
    device: str,
):
    """
    Build environment with optional predictor and optional guardrail.
    Uses signature filtering so the script can still run even if the env/wrapper
    does not yet support all new knobs.
    """
    base_env_kwargs = {
        "trace_store": store,
        "metas": metas,
        "telemetry_noise_std_pct": scenario_cfg["noise"],
        "telemetry_dropout_prob": scenario_cfg["dropout"],
        "actuation_delay_steps": scenario_cfg["delay"],
        # New cross-layer knobs
        "ran_capacity_factor": ran_capacity_factor,
        "pon_capacity_factor": pon_capacity_factor,
        "la_spacing": la_spacing,
    }

    unsupported_env = _unsupported_kwargs(SubcarrierAllocationEnv, base_env_kwargs)
    if unsupported_env:
        print(f"[warn] SubcarrierAllocationEnv does not accept: {unsupported_env}. "
              f"Update src/sc_marl/env/subcarrier_env.py if you want these to affect simulation.")

    env = SubcarrierAllocationEnv(**_accepted_kwargs(SubcarrierAllocationEnv, base_env_kwargs))

    if use_predictor:
        if not _HAS_PRED:
            raise RuntimeError("PredictorWrapper not available but predictor_enabled=True in sweep.")
        if predictor_ckpt is None or not os.path.exists(predictor_ckpt):
            raise FileNotFoundError(f"Predictor checkpoint not found: {predictor_ckpt}")

        pred_kwargs = {
            "env": env,
            "checkpoint": predictor_ckpt,
            "device": device,
            "past_k": 8,
        }
        env = PredictorWrapper(**_accepted_kwargs(PredictorWrapper, pred_kwargs))

    if _HAS_GUARD:
        guard_kwargs = {
            "env": env,
            "sla_target_ran": sla_target_ran,
        }
        # Only wrap if wrapper actually accepts these args
        env = RANSlaGuardrailWrapper(**_accepted_kwargs(RANSlaGuardrailWrapper, guard_kwargs))
    else:
        # If no guardrail wrapper exists, still continue; the SLA value will only be logged
        pass

    return env


def load_actor(ckpt_path: str, env, device: str) -> SharedActor:
    """
    Load trained actor from marl_best.pt or marl_ckpt_epoch*.pt
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Policy checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)

    obs0, _ = env.reset()
    pa0 = build_agent_obs(obs0)
    _, feat = pa0.shape
    n_actions = env.action_space.nvec[0]

    # Hidden size defaults to 128, but if saved args exist, use them
    hidden = 128
    if isinstance(ckpt, dict):
        args = ckpt.get("args", {})
        hidden = int(args.get("hidden", hidden))

    actor = SharedActor(obs_dim=feat, hidden=hidden, n_actions=n_actions).to(device)

    if isinstance(ckpt, dict) and "actor_state" in ckpt:
        actor.load_state_dict(ckpt["actor_state"])
    else:
        raise ValueError("Checkpoint does not contain 'actor_state'. Use a trainer checkpoint (marl_best.pt or marl_ckpt_epoch*.pt).")

    actor.eval()
    return actor


def evaluate_policy(env, actor: SharedActor, device: str, episodes: int) -> Dict[str, float]:
    """
    Deterministic evaluation (argmax policy).
    Returns aggregate metrics.
    """
    rewards_all = []
    blocked_all = []
    reconf_all = []
    sla_viol_steps = 0
    sla_viol_total = 0
    guard_steps = 0
    guard_total = 0

    with torch.no_grad():
        for _ in range(episodes):
            obs, info = env.reset()
            done = False
            truncated = False
            ep_reward = 0.0

            while not (done or truncated):
                pa = build_agent_obs(obs)
                x = torch.from_numpy(pa).to(device)
                logits = actor(x)
                acts = torch.argmax(logits, dim=-1).cpu().numpy().astype(np.int64)

                obs, reward, done, truncated, info = env.step(acts)
                ep_reward += float(reward)

                blk = info.get("blocked")
                if blk is not None:
                    try:
                        blocked_all.append(float(np.sum(blk)))
                    except Exception:
                        blocked_all.append(float(blk))

                reconf_all.append(float(info.get("reconfigs_total", 0)))

                # SLA violation keys (best effort)
                for k in ("ran_sla_viol", "ran_sla_violation", "sla_viol", "sla_violation"):
                    if k in info:
                        sla_viol_total += 1
                        if bool(info[k]):
                            sla_viol_steps += 1
                        break

                # Guardrail intervention keys (best effort)
                for k in ("guard_intervened", "guard_intervention", "any_guard_intervention", "guard_override"):
                    if k in info:
                        guard_total += 1
                        if bool(info[k]):
                            guard_steps += 1
                        break

            rewards_all.append(ep_reward)

    out = {
        "avg_reward": float(np.mean(rewards_all)) if rewards_all else 0.0,
        "avg_blocked_total_gbps": float(np.mean(blocked_all)) if blocked_all else 0.0,
        "pct_steps_any_ran_sla_viol": 100.0 * sla_viol_steps / max(1, sla_viol_total) if sla_viol_total > 0 else 0.0,
        "avg_reconfigs_per_step": float(np.mean(reconf_all)) if reconf_all else 0.0,
        "guard_steps_with_any_intervention_pct": 100.0 * guard_steps / max(1, guard_total) if guard_total > 0 else 0.0,
    }
    return out


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--ckpt", required=True, help="Path to trained MARL checkpoint, e.g. models/marl_best.pt")
    ap.add_argument("--predictor_ckpt", default=None, help="Path to trained forecaster checkpoint")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default="results/guardrail_sweep.csv")
    ap.add_argument("--max_traces", type=int, default=-1, help="Use only first N traces, -1 for all")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    store = TraceStore(args.data_dir)
    metas = store.list_trace_metas()
    if args.max_traces is not None and args.max_traces > 0:
        metas = metas[: args.max_traces]

    rows = []
    actor = None

    for scenario_name, scenario_cfg in SCENARIOS.items():
        for sla_target in SLA_TARGETS:
            for ran_factor in RAN_FACTORS:
                for pon_factor in PON_FACTORS:
                    for la_spacing in LA_SPACING_VALUES:
                        for use_predictor in PREDICTOR_MODES:

                            if use_predictor and not args.predictor_ckpt:
                                # Skip predictor-enabled configs if no checkpoint supplied
                                continue

                            env = build_env(
                                store=store,
                                metas=metas,
                                scenario_cfg=scenario_cfg,
                                sla_target_ran=sla_target,
                                ran_capacity_factor=ran_factor,
                                pon_capacity_factor=pon_factor,
                                la_spacing=la_spacing,
                                use_predictor=use_predictor,
                                predictor_ckpt=args.predictor_ckpt,
                                device=device,
                            )

                            # Build actor once using the first env instance
                            if actor is None:
                                actor = load_actor(args.ckpt, env, device)

                            stats = evaluate_policy(env=env, actor=actor, device=device, episodes=args.episodes)

                            row = {
                                "scenario": scenario_name,
                                "sla_target_ran": sla_target,
                                "ran_capacity_factor": ran_factor,
                                "pon_capacity_factor": pon_factor,
                                "la_spacing": la_spacing,
                                "predictor_enabled": use_predictor,
                                **stats,
                            }
                            rows.append(row)

                            print(
                                f"[{scenario_name}] "
                                f"sla={sla_target:.2f} ran={ran_factor:.2f} pon={pon_factor:.2f} "
                                f"la={la_spacing} pred={use_predictor} "
                                f"blocked={stats['avg_blocked_total_gbps']:.2f} "
                                f"sla_viol%={stats['pct_steps_any_ran_sla_viol']:.2f} "
                                f"guard%={stats['guard_steps_with_any_intervention_pct']:.2f}"
                            )

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nSaved sweep results to: {args.out}")
    print(f"Rows written: {len(df)}")


if __name__ == "__main__":
    main()