#!/usr/bin/env python3
# scripts/prediction_sensitivity.py
import argparse, math
import numpy as np
import torch
from sc_marl.data.trace_store import TraceStore
from sc_marl.forecasting.train_forecaster import split_metas, TraceSlidingDataset, LSTMForecaster
from torch.utils.data import DataLoader

def load_model(ckpt_path, input_dim, out_dim, hidden=128, num_layers=1):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = LSTMForecaster(input_dim=input_dim, hidden=hidden, num_layers=num_layers, out_dim=out_dim)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model

def compute_sensitivity(store, metas, ckpt, past_k=8, sc_capacity=25.0, normalize=True):
    ds = TraceSlidingDataset(store, metas, past_k=past_k, normalize=normalize, noise=0.0, dropout=0.0)
    # build a small dataloader
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    # prepare model
    sample_X, sample_y = ds[0]
    in_dim = sample_X.shape[-1]
    out_dim = sample_y.shape[-1]
    model = load_model(ckpt, input_dim=in_dim, out_dim=out_dim)
    total = 0
    flips = 0
    with torch.no_grad():
        for Xb, yb in loader:
            pred = model(Xb).numpy()
            # unnormalize if needed
            if normalize and ds.mean is not None:
                mean = ds.mean; std = ds.std
                pred_un = pred * std + mean
                y_un = yb.numpy() * std + mean
            else:
                pred_un = pred; y_un = yb.numpy()
            # reshape to (B, S, C)
            S = len(("A1","A2","A3","A4"))
            C = len(("enterprise","ran","pon"))
            B = pred_un.shape[0]
            pred_mat = pred_un.reshape(B, S, C)
            true_mat = y_un.reshape(B, S, C)
            # For each spoke/class compute assigned SC count if we used rounding: n = ceil(offered / sc_capacity)
            pred_counts = np.ceil(pred_mat / sc_capacity).astype(int)
            true_counts = np.ceil(true_mat / sc_capacity).astype(int)
            # clip counts to max 4
            pred_counts = np.clip(pred_counts, 0, 4)
            true_counts = np.clip(true_counts, 0, 4)
            # count positions where pred_counts != true_counts
            flips += int((pred_counts != true_counts).sum())
            total += pred_counts.size
    return flips, total, flips/total

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--past_k", type=int, default=8)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--test_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sc_capacity", type=float, default=25.0)
    args = ap.parse_args()

    store = TraceStore(args.data_dir)
    metas = store.list_trace_metas()
    train_m, val_m, test_m = split_metas(metas, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed)
    flips, total, frac = compute_sensitivity(store, test_m, args.ckpt, past_k=args.past_k, sc_capacity=args.sc_capacity)
    print(f"Prediction would flip SC allocation in {flips}/{total} positions -> {frac*100:.3f}%")