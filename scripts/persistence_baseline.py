#!/usr/bin/env python3
# scripts/persistence_baseline.py
import argparse, math
import numpy as np
from sc_marl.data.trace_store import TraceStore
from sc_marl.forecasting.train_forecaster import split_metas, TraceSlidingDataset
from torch.utils.data import DataLoader

def persistence_metrics(store, metas, past_k=8, normalize=True):
    ds = TraceSlidingDataset(store, metas, past_k=past_k, normalize=normalize, noise=0.0, dropout=0.0)
    total = 0
    se = 0.0
    ae = 0.0
    for i in range(len(ds)):
        X,y = ds[i]
        # predict = last timestep of X
        pred = X[-1]
        if normalize and ds.mean is not None:
            mean = ds.mean; std = ds.std
            pred_un = pred * std + mean
            y_un = y * std + mean
        else:
            pred_un = pred; y_un = y
        diff = pred_un - y_un
        se += (diff**2).sum()
        ae += np.abs(diff).sum()
        total += diff.size
    rmse = math.sqrt(se/total)
    mae = ae/total
    return rmse, mae

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--past_k", type=int, default=8)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--test_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    store = TraceStore(args.data_dir)
    metas = store.list_trace_metas()
    train_m, val_m, test_m = split_metas(metas, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed)
    rmse, mae = persistence_metrics(store, test_m, past_k=args.past_k, normalize=True)
    print(f"Persistence baseline on test -> RMSE: {rmse:.6f}  MAE: {mae:.6f}")