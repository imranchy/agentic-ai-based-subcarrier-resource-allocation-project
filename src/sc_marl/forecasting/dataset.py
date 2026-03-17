# src/sc_marl/forecasting/dataset.py
from __future__ import annotations
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from sc_marl.data.trace_store import TraceStore, TraceMeta


class ForecastDataset(Dataset):
    """
    Sliding-window dataset for one or more traces.

    Each sample:
      - input: past_window of offered load (past_k timesteps) shaped (S, C, K)
      - target: next H timesteps offered load (H=1 by default) shaped (S, C)

    We'll flatten S*C into features for the LSTM: features = S*C
    """

    def __init__(
        self,
        store: TraceStore,
        metas: Optional[List[TraceMeta]] = None,
        past_k: int = 8,
        horizon: int = 1,
        normalize: bool = True,
    ):
        self.store = store
        self.metas = metas if metas is not None else store.list_trace_metas()
        self.past_k = int(past_k)
        self.horizon = int(horizon)
        self.normalize = bool(normalize)

        # Build list of (meta, start_idx) pairs for sliding windows
        self.samples: List[Tuple[TraceMeta, int]] = []
        for m in self.metas:
            trace = self.store.load_trace(m)
            T = trace.offered.shape[0]
            # we need past_k timesteps + horizon
            for t0 in range(self.past_k, T - self.horizon + 1):
                self.samples.append((m, t0))

        # Precompute normalization stats across all traces if requested
        if self.normalize:
            vals = []
            for m in self.metas:
                tr = self.store.load_trace(m)
                vals.append(tr.offered.reshape(-1))
            allv = np.concatenate(vals, axis=0)
            self.mean = float(np.mean(allv))
            self.std = float(max(1e-6, np.std(allv)))
        else:
            self.mean = 0.0
            self.std = 1.0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        meta, t0 = self.samples[idx]
        trace = self.store.load_trace(meta)
        # Get past_k inputs: t0 - past_k .. t0-1 (inclusive), shape (K, S, C)
        x = trace.offered[t0 - self.past_k : t0]  # (K, S, C)
        # target: t0 .. t0 + horizon -1 -> we predict only next step by default
        y = trace.offered[t0 : t0 + self.horizon]  # (H, S, C)

        # Flatten spatial dims into features: (K, features)
        K, S, C = x.shape
        feats = (S * C)
        x = x.reshape(K, feats).astype("float32")
        # for horizon==1, return (S, C) target flattened to (features,)
        if self.horizon == 1:
            y = y[0].reshape(feats).astype("float32")
        else:
            y = y.reshape(self.horizon, feats).astype("float32")

        # Normalize
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std

        # Convert to torch tensors
        x_t = torch.from_numpy(x)  # (K, feats)
        y_t = torch.from_numpy(y)  # (feats,) or (H, feats)
        return x_t, y_t