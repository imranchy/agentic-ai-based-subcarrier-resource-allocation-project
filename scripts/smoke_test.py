#!/usr/bin/env python3
"""
Smoke test for:
- src/sc_marl/data/trace_store.py
- src/sc_marl/env/subcarrier_env.py

What it checks:
1) TraceStore can find traces and load one trace into (T,S,C) tensors.
2) Basic dataset sanity:
   - alloc sums per spoke <= 4
   - served ~= min(offered, 25 * alloc_count) (dataset consistency check)
3) Environment can reset and step for a few steps:
   - random actions
   - prints rewards, blocking, reconfigs

Run (from repo root):
  python scripts/smoke_test.py --data_dir data/raw --steps 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _add_src_to_path() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    sys.path.insert(0, str(src_dir))
    return repo_root


def _pick_meta(metas, trace_id: str | None):
    if trace_id is None:
        return metas[0]
    for m in metas:
        if m.trace_id == trace_id:
            return m
    raise SystemExit(
        f"ERROR: trace_id='{trace_id}' not found.\n"
        f"Available examples:\n  - " + "\n  - ".join([x.trace_id for x in metas[:10]])
        + ("\n  ..." if len(metas) > 10 else "")
    )


def main():
    repo_root = _add_src_to_path()

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Path to extracted CSV traces")
    parser.add_argument("--trace_id", type=str, default=None, help="Optional: exact trace_id to load (e.g., base_100_la_sp_alpha_0)")
    parser.add_argument("--steps", type=int, default=10, help="How many env steps to run")
    parser.add_argument("--noise", type=float, default=0.02, help="Telemetry noise std pct (e.g., 0.02 = 2%)")
    parser.add_argument("--dropout", type=float, default=0.01, help="Telemetry dropout probability")
    parser.add_argument("--delay", type=int, default=0, help="Actuation delay steps in env")
    parser.add_argument("--seed", type=int, default=123, help="RNG seed")
    args = parser.parse_args()

    data_dir = (repo_root / args.data_dir).resolve()
    if not data_dir.exists():
        raise SystemExit(f"ERROR: data_dir does not exist: {data_dir}\nDid you unzip raw.zip into data/?")

    # Imports after sys.path modification
    from sc_marl.data.trace_store import TraceStore, SPOKES, TRAFFIC_CLASSES
    try:
        from sc_marl.env.subcarrier_env import SubcarrierAllocationEnv
    except Exception as e:
        raise SystemExit(
            "ERROR importing environment. Make sure gymnasium is installed:\n"
            "  pip install gymnasium\n\n"
            f"Original error: {e}"
        )

    print("\n=== 1) TraceStore index ===")
    store = TraceStore(data_dir)
    metas = store.list_trace_metas()
    print(f"Found {len(metas)} trace CSVs under: {data_dir}")
    print("First 5 trace_ids:")
    for m in metas[:5]:
        print("  -", m.trace_id, "| file:", m.path.name)

    meta = _pick_meta(metas, args.trace_id)
    print("\nUsing trace:", meta.trace_id, "| file:", meta.path.name)

    print("\n=== 2) Load one trace and validate tensors ===")
    trace = store.load_trace(meta)
    print("Shapes:")
    print("  offered:", trace.offered.shape)
    print("  served :", trace.served.shape)
    print("  alloc  :", trace.alloc_count.shape)
    print("T,S,C =", trace.offered.shape, "| spokes:", SPOKES, "| classes:", TRAFFIC_CLASSES)

    # Check alloc sums per spoke <= 4 at each timestep
    alloc_sum = trace.alloc_count.sum(axis=2)  # (T,S)
    viol = np.argwhere(alloc_sum > 4)
    if viol.size == 0:
        print("OK: alloc_count sums per spoke <= 4 everywhere.")
    else:
        print("WARNING: Found alloc_sum > 4 at indices (t,spoke):", viol[:10], "(showing first 10)")

    # Dataset consistency check: served ~= min(offered, 25 * alloc_count)
    # (This is a sanity check based on what we observed in the provided dataset.)
    implied_served = np.minimum(trace.offered, 25.0 * trace.alloc_count.astype(np.float32))
    diff = np.abs(implied_served - trace.served)
    mismatch = diff > 1e-3
    mismatch_count = int(mismatch.sum())
    total = int(np.prod(trace.served.shape))
    print(f"Served consistency: mismatches={mismatch_count}/{total} "
          f"({100.0*mismatch_count/max(total,1):.3f}%) using served=min(offered,25*alloc).")
    if mismatch_count > 0:
        # show a few mismatches
        idxs = np.argwhere(mismatch)[:5]
        print("First mismatches (t,s,c):")
        for t, s, c in idxs:
            print(f"  (t={t}, spoke={SPOKES[s]}, class={TRAFFIC_CLASSES[c]}) "
                  f"off={trace.offered[t,s,c]:.3f} alloc={trace.alloc_count[t,s,c]} "
                  f"served={trace.served[t,s,c]:.3f} implied={implied_served[t,s,c]:.3f}")

    print("\n=== 3) Environment smoke test ===")
    env = SubcarrierAllocationEnv(
        trace_store=store,
        metas=[meta],  # restrict env to this trace for deterministic testing
        telemetry_noise_std_pct=args.noise,
        telemetry_dropout_prob=args.dropout,
        telemetry_seed=args.seed,
        actuation_delay_steps=args.delay,
    )

    obs, info = env.reset(seed=args.seed, options={"meta": meta})
    print("env.reset() info:", info)
    print("obs keys:", list(obs.keys()))
    print("offered_obs sample (t=0) A1:", obs["offered_obs"][0], " (classes:", TRAFFIC_CLASSES, ")")

    rng = np.random.default_rng(args.seed)
    rewards = []
    reconfigs = []
    blocked_sum = []

    for k in range(args.steps):
        action = env.action_space.sample()
        obs, r, done, trunc, step_info = env.step(action)

        rewards.append(float(r))
        reconfigs.append(int(step_info["reconfigs_total"]))
        blocked_sum.append(float(np.sum(step_info["blocked"])))

        print(f"step {k:02d} | reward={r:10.3f} | reconfigs={step_info['reconfigs_total']:2d} "
              f"| blocked_total_gbps={np.sum(step_info['blocked']):8.3f} | done={done}")

        if done or trunc:
            print("Episode finished early.")
            break

    print("\n--- Summary ---")
    print(f"steps_run: {len(rewards)}")
    print(f"avg_reward: {np.mean(rewards):.3f}")
    print(f"avg_reconfigs: {np.mean(reconfigs):.3f}")
    print(f"avg_blocked_total_gbps: {np.mean(blocked_sum):.3f}")

    print("\nOK: smoke test completed.\n")


if __name__ == "__main__":
    main()