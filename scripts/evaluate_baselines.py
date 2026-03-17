#!/usr/bin/env python3
"""
Evaluate baseline KPIs directly from the dataset traces (no RL).

Outputs:
  - results/baselines_summary.csv  (one row per trace)
  - prints top/bottom summaries.

Usage (from project root):
  set PYTHONPATH=src
  python scripts/evaluate_baselines.py --data_dir data/raw --out_dir results --sla_ran 0.98
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd

# Ensure src is importable when running from project root
# (Users should run: set PYTHONPATH=src && python ...)
from sc_marl.data.trace_store import TraceStore, TraceMeta

def compute_trace_kpis(trace, sla_ran: float = 0.98):
    """
    Given a TrafficTrace object (from TraceStore.load_trace), compute KPIs.

    Returns a dict with aggregated metrics.
    """
    offered = trace.offered  # (T, S, C)
    served = trace.served    # (T, S, C)
    alloc = trace.alloc_count.astype(np.int64)  # (T, S, C)
    T, S, C = offered.shape

    # blocked per timestep (total across spokes/classes)
    blocked = np.maximum(offered - served, 0.0)  # (T,S,C)
    blocked_total = blocked.sum(axis=(1, 2))  # (T,)

    # reconfigs per timestep: compute change in per-spoke allocations from t-1 to t
    # We use alloc_count to estimate reconfigs: sum absolute difference in counts across classes.
    # Note: alloc_count gives per-class counts, but not which SC changed; this is an approximation.
    alloc_sum = alloc  # (T,S,C)
    # compute L1 diff across classes per spoke
    reconfigs = np.zeros((T,), dtype=np.float32)
    for t in range(1, T):
        # per-spoke change counts (L1 over classes) / 2 is a simple proxy for number of SC moved
        # Example: counts changed from [2,1,1] -> [1,2,1] gives L1=2 so ~1 swap; use 0.5 * L1
        per_spoke_l1 = np.sum(np.abs(alloc_sum[t] - alloc_sum[t - 1]), axis=1)  # (S,)
        reconfigs[t] = float(np.sum(per_spoke_l1)) * 0.5  # heuristic
    # first timestep has undefined reconfig (set 0)
    reconfigs[0] = 0.0

    # SLA violations for RAN: if offered>0, served/offered < sla_ran => violation
    ran_idx = 1  # TRAFFIC_CLASSES ordering is enterprise, ran, pon
    offered_ran = offered[:, :, ran_idx]  # (T,S)
    served_ran = served[:, :, ran_idx]    # (T,S)
    # served ratio per cell
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(offered_ran > 1e-9, served_ran / offered_ran, 1.0)  # if offered==0, ratio=1
    sla_viol = (ratio < sla_ran)  # boolean (T,S)
    sla_viol_any = sla_viol.any(axis=1)  # per timestep whether any spoke violated

    # derive aggregates
    kpis = {
        "trace_id": trace.meta.trace_id,
        "file": trace.meta.path.name,
        "T": int(T),
        "avg_offered_total_gbps": float(np.mean(offered.sum(axis=(1, 2)))),
        "avg_served_total_gbps": float(np.mean(served.sum(axis=(1, 2)))),
        "avg_blocked_total_gbps": float(np.mean(blocked_total)),
        "pct_timesteps_any_sla_viol": float(100.0 * np.mean(sla_viol_any)),
        "avg_reconfigs_per_step": float(np.mean(reconfigs)),
        "median_reconfigs_per_step": float(np.median(reconfigs)),
        "max_reconfigs_per_step": float(np.max(reconfigs)),
    }
    return kpis

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Path to trace CSVs (unzipped)")
    parser.add_argument("--out_dir", type=str, default="results", help="Where to write summary CSV")
    parser.add_argument("--sla_ran", type=float, default=0.98, help="SLA target for RAN served ratio")
    parser.add_argument("--limit", type=int, default=None, help="Optional: limit number of traces to evaluate")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise SystemExit(f"data_dir does not exist: {data_dir}. Unzip raw.zip into data/")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    store = TraceStore(str(data_dir))
    metas = store.list_trace_metas()
    if args.limit:
        metas = metas[: args.limit]

    rows = []
    print(f"Evaluating {len(metas)} traces from {data_dir} ...")
    for i, meta in enumerate(metas, start=1):
        try:
            trace = store.load_trace(meta)
            k = compute_trace_kpis(trace, sla_ran=args.sla_ran)
            rows.append(k)
            if i % 20 == 0 or i == len(metas):
                print(f"  processed {i}/{len(metas)}: {meta.trace_id} avg_blocked={k['avg_blocked_total_gbps']:.2f} avg_reconf={k['avg_reconfigs_per_step']:.2f}")
        except Exception as e:
            print(f"  ERROR loading {meta.path.name}: {e}")

    df = pd.DataFrame(rows)
    out_csv = out_dir / "baselines_summary.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nWrote summary to: {out_csv}")
    # Print top/bottom rows by avg_blocked_total_gbps
    df_sorted = df.sort_values("avg_blocked_total_gbps", ascending=False)
    print("\nTop 5 traces by avg_blocked_total_gbps:")
    print(df_sorted.head(5)[["trace_id", "file", "avg_blocked_total_gbps", "avg_reconfigs_per_step", "pct_timesteps_any_sla_viol"]].to_string(index=False))

    print("\nBottom 5 traces by avg_blocked_total_gbps:")
    print(df_sorted.tail(5)[["trace_id", "file", "avg_blocked_total_gbps", "avg_reconfigs_per_step", "pct_timesteps_any_sla_viol"]].to_string(index=False))

    print("\nDone.")

if __name__ == '__main__':
    main()