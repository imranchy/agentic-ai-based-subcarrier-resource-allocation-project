"""
trace_store.py

Loads the provided subcarrier allocation trace CSVs into consistent tensor form.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Optional

import numpy as np
import pandas as pd

# Canonical ordering for tensor axes
SPOKES: tuple[str, ...] = ("A1", "A2", "A3", "A4")
TRAFFIC_CLASSES: tuple[str, ...] = ("enterprise", "ran", "pon")

# Dataset filename patterns we expect
_TRACE_RE = re.compile(
    r"^spoke_SC_allocation_base_(?P<base>\d+)_(?P<kind>.+)\.csv$"
)


@dataclass(frozen=True)
class TraceMeta:
    """Metadata inferred from a trace filename."""
    path: Path
    base_load_gbps: int
    policy: str                  # "min_blocking" | "priority_trf" | "la_sp"
    alpha: Optional[int] = None  # only set for la_sp_alpha_k

    @property
    def trace_id(self) -> str:
        a = "" if self.alpha is None else f"_alpha_{self.alpha}"
        return f"base_{self.base_load_gbps}_{self.policy}{a}"


@dataclass
class TrafficTrace:
    """
    A fully-loaded trace in tensor form.

    Shapes:
      - offered: (T, S, C)
      - served:  (T, S, C)
      - alloc_count: (T, S, C)  number of SC allocated at each step to each class
      - timesteps: (T,)
    """
    meta: TraceMeta
    timesteps: np.ndarray
    offered: np.ndarray
    served: np.ndarray
    alloc_count: np.ndarray

    def assert_shapes(self) -> None:
        T = self.timesteps.shape[0]
        if self.offered.shape != (T, len(SPOKES), len(TRAFFIC_CLASSES)):
            raise ValueError(f"offered has shape {self.offered.shape}, expected {(T, len(SPOKES), len(TRAFFIC_CLASSES))}")
        if self.served.shape != (T, len(SPOKES), len(TRAFFIC_CLASSES)):
            raise ValueError(f"served has shape {self.served.shape}, expected {(T, len(SPOKES), len(TRAFFIC_CLASSES))}")
        if self.alloc_count.shape != (T, len(SPOKES), len(TRAFFIC_CLASSES)):
            raise ValueError(f"alloc_count has shape {self.alloc_count.shape}, expected {(T, len(SPOKES), len(TRAFFIC_CLASSES))}")


def _parse_sc_ids(value: object) -> list[int]:
    """
    Parses the sc_ids_allocated column values.
    Expected strings: "[]", "[1, 4]", "[13]" etc.

    Returns a list of ints (possibly empty).
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return [int(x) for x in value]
    if isinstance(value, str):
        s = value.strip()
        if s == "":
            return []
        try:
            parsed = ast.literal_eval(s)  # safe eval for lists/ints
        except Exception:
            # If something unexpected occurs, fail closed:
            # returning empty is safer than crashing downstream training.
            return []
        if isinstance(parsed, list):
            return [int(x) for x in parsed]
        return []
    return []


def parse_trace_meta(path: Path) -> Optional[TraceMeta]:
    """
    Extract TraceMeta from filename.
    Returns None if file does not match expected trace naming.
    """
    m = _TRACE_RE.match(path.name)
    if not m:
        return None

    base = int(m.group("base"))
    kind = m.group("kind")

    # Identify policies
    if kind == "min_blocking":
        return TraceMeta(path=path, base_load_gbps=base, policy="min_blocking", alpha=None)
    if kind == "priority_trf":
        return TraceMeta(path=path, base_load_gbps=base, policy="priority_trf", alpha=None)

    # la_sp_alpha_k
    la = re.match(r"la_sp_alpha_(\d+)$", kind)
    if la:
        alpha = int(la.group(1))
        return TraceMeta(path=path, base_load_gbps=base, policy="la_sp", alpha=alpha)

    # Unknown variant (still a trace, but not one we recognize yet)
    # Return as policy=kind; alpha unknown.
    return TraceMeta(path=path, base_load_gbps=base, policy=kind, alpha=None)


class TraceStore:
    """
    Indexes and loads trace CSVs from a directory (e.g. data/raw/).
    """

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir).expanduser().resolve()
        if not self.root_dir.exists():
            raise FileNotFoundError(f"TraceStore root_dir does not exist: {self.root_dir}")

    def list_trace_metas(self) -> list[TraceMeta]:
        metas: list[TraceMeta] = []
        for p in sorted(self.root_dir.glob("spoke_SC_allocation_base_*_*.csv")):
            meta = parse_trace_meta(p)
            if meta is not None:
                metas.append(meta)
        if not metas:
            raise FileNotFoundError(
                f"No trace CSVs found under {self.root_dir}. "
                f"Expected files like spoke_SC_allocation_base_100_min_blocking.csv"
            )
        return metas

    def load_trace(self, meta: TraceMeta) -> TrafficTrace:
        df = pd.read_csv(meta.path)

        required = {"time_stamp", "spoke", "traffic_class", "offered_load_gbps", "served_load_gbps", "sc_ids_allocated"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{meta.path.name} missing required columns: {sorted(missing)}")

        # Canonicalize categorical ordering
        df = df.copy()
        df["spoke"] = df["spoke"].astype(str)
        df["traffic_class"] = df["traffic_class"].astype(str)

        # Parse SC IDs into alloc counts
        sc_lists = df["sc_ids_allocated"].apply(_parse_sc_ids)
        df["alloc_count"] = sc_lists.apply(len).astype(int)

        # Build pivot tables into (T, S*C), then reshape to (T, S, C)
        timesteps = np.sort(df["time_stamp"].unique()).astype(int)
        col_index = pd.MultiIndex.from_product([SPOKES, TRAFFIC_CLASSES], names=["spoke", "traffic_class"])

        def pivot_to_tensor(value_col: str) -> np.ndarray:
            piv = df.pivot_table(
                index="time_stamp",
                columns=["spoke", "traffic_class"],
                values=value_col,
                aggfunc="first",
            )
            # Ensure consistent ordering and fill missing with 0.0
            piv = piv.reindex(index=timesteps, columns=col_index).fillna(0.0)
            arr = piv.to_numpy(dtype=np.float32)
            return arr.reshape(len(timesteps), len(SPOKES), len(TRAFFIC_CLASSES))

        offered = pivot_to_tensor("offered_load_gbps")
        served = pivot_to_tensor("served_load_gbps")
        alloc_count = pivot_to_tensor("alloc_count").astype(np.int64)

        trace = TrafficTrace(
            meta=meta,
            timesteps=timesteps,
            offered=offered,
            served=served,
            alloc_count=alloc_count,
        )
        trace.assert_shapes()
        return trace


def corrupt_telemetry(
    offered: np.ndarray,
    *,
    noise_std_pct: float = 0.0,
    dropout_prob: float = 0.0,
    seed: Optional[int] = None,
    fill: Literal["ffill", "zero"] = "ffill",
) -> np.ndarray:
    """
    Corrupt offered-load telemetry to emulate real-world measurement imperfections.

    Parameters
    ----------
    offered:
        Array shaped (T, S, C), non-negative.
    noise_std_pct:
        Multiplicative Gaussian noise std in percent (e.g., 0.02 -> 2% std).
        Applied as offered * (1 + N(0, noise_std_pct)).
    dropout_prob:
        Probability any sample is missing (set to NaN) before fill.
    seed:
        RNG seed for reproducibility.
    fill:
        - "ffill": forward-fill along time, then remaining NaNs -> 0
        - "zero": missing becomes 0 directly

    Returns
    -------
    corrupted_offered:
        Same shape as offered, dtype float32.
    """
    x = offered.astype(np.float32).copy()
    rng = np.random.default_rng(seed)

    if noise_std_pct > 0.0:
        noise = rng.normal(loc=0.0, scale=noise_std_pct, size=x.shape).astype(np.float32)
        x = x * (1.0 + noise)

    if dropout_prob > 0.0:
        mask = rng.random(size=x.shape) < dropout_prob
        x[mask] = np.nan

        if fill == "ffill":
            # forward fill over time axis (axis=0)
            # For NaNs at t=0, they remain NaN; we later convert remaining NaNs to 0.
            for t in range(1, x.shape[0]):
                nan_here = np.isnan(x[t])
                x[t][nan_here] = x[t - 1][nan_here]
            x = np.nan_to_num(x, nan=0.0)
        elif fill == "zero":
            x = np.nan_to_num(x, nan=0.0)
        else:
            raise ValueError(f"Unknown fill method: {fill}")

    # Clamp to non-negative (telemetry loads can't be negative)
    x = np.maximum(x, 0.0).astype(np.float32)
    return x