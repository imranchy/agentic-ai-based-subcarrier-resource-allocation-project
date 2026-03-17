#!/usr/bin/env python3
"""sc_marl.forecasting.train_forecaster

Train a SmallLSTM forecaster with train/val/test trace-level splits.

- Saves BEST checkpoint as: models/forecaster_h{past_k}_hid{hidden}_best.pt
- Checkpoint format is compatible with PredictorWrapper.

Example (Windows cmd):
  set PYTHONPATH=src
  python -m sc_marl.forecasting.train_forecaster --data_dir data/raw --past_k 8 --hidden 128 --epochs 50 --batch 128 --val_frac 0.15 --test_frac 0.15 --patience 5 --save_dir models

"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sc_marl.data.trace_store import TraceStore, TraceMeta, corrupt_telemetry
from sc_marl.forecasting.model import SmallLSTM


class TraceSlidingDataset(Dataset):
    """Sliding-window dataset built from a list of TraceMeta.

    Each sample:
      X: (past_k, F) where F=S*C flattened offered
      y: (F,) next-step offered

    Normalization:
      If normalize=True, we compute per-feature mean/std over ALL offered in the provided metas
      and normalize both X and y.
    """

    def __init__(
        self,
        store: TraceStore,
        metas: List[TraceMeta],
        past_k: int = 8,
        normalize: bool = True,
        noise: float = 0.0,
        dropout: float = 0.0,
        seed: Optional[int] = None,
    ):
        self.store = store
        self.metas = metas
        self.past_k = int(past_k)
        self.normalize = bool(normalize)
        self.noise = float(noise)
        self.dropout = float(dropout)
        self.rng = np.random.default_rng(seed)

        self.samples: List[Tuple[int, int]] = []  # (trace_idx, t)
        self.traces = []

        for m in self.metas:
            tr = self.store.load_trace(m)
            self.traces.append(tr)
            T = tr.timesteps.shape[0]
            for t in range(self.past_k, T):
                self.samples.append((len(self.traces) - 1, t))

        if self.normalize and len(self.traces) > 0:
            all_off = np.concatenate([tr.offered.reshape(tr.offered.shape[0], -1) for tr in self.traces], axis=0)
            self.mean = all_off.mean(axis=0).astype(np.float32)
            self.std = (all_off.std(axis=0) + 1e-6).astype(np.float32)
        else:
            self.mean = None
            self.std = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        trace_idx, t = self.samples[idx]
        tr = self.traces[trace_idx]

        X = tr.offered[t - self.past_k : t]  # (K,S,C)
        y = tr.offered[t]  # (S,C)

        if (self.noise > 0.0) or (self.dropout > 0.0):
            X = corrupt_telemetry(X, noise_std_pct=self.noise, dropout_prob=self.dropout, seed=None)

        Xf = X.reshape(self.past_k, -1).astype(np.float32)  # (K,F)
        yf = y.reshape(-1).astype(np.float32)  # (F,)

        if self.normalize and self.mean is not None and self.std is not None:
            Xf = (Xf - self.mean) / self.std
            yf = (yf - self.mean) / self.std

        return Xf, yf


def split_metas(
    metas: List[TraceMeta],
    val_frac: float,
    test_frac: float,
    seed: int = 0,
) -> Tuple[List[TraceMeta], List[TraceMeta], List[TraceMeta]]:
    n = len(metas)
    idxs = list(range(n))
    random.Random(seed).shuffle(idxs)

    n_test = int(math.ceil(n * test_frac))
    n_val = int(math.ceil(n * val_frac))

    test_idx = idxs[:n_test]
    val_idx = idxs[n_test : n_test + n_val]
    train_idx = idxs[n_test + n_val :]

    return [metas[i] for i in train_idx], [metas[i] for i in val_idx], [metas[i] for i in test_idx]


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    normalize: bool,
    mean: Optional[np.ndarray],
    std: Optional[np.ndarray],
) -> Tuple[float, float]:
    model.eval()
    total = 0
    mse = 0.0
    mae = 0.0

    with torch.no_grad():
        for Xb, yb in dataloader:
            Xb = Xb.to(device)
            yb = yb.to(device)
            pred = model(Xb)

            if normalize and mean is not None and std is not None:
                mean_t = torch.from_numpy(mean).to(device)
                std_t = torch.from_numpy(std).to(device)
                pred_un = pred * std_t + mean_t
                y_un = yb * std_t + mean_t
            else:
                pred_un = pred
                y_un = yb

            diff = pred_un - y_un
            mse += torch.sum(diff ** 2).item()
            mae += torch.sum(torch.abs(diff)).item()
            total += diff.numel()

    rmse = math.sqrt(mse / max(1, total))
    mae_avg = mae / max(1, total)
    return rmse, mae_avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--past_k", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--num_layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--test_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--save_dir", default="models")

    # Normalize is ON by default (recommended).
    ap.add_argument("--no_normalize", action="store_true", help="Disable mean/std normalization")

    # Optional training-time telemetry augmentation
    ap.add_argument("--noise", type=float, default=0.0, help="Training-time telemetry noise std pct")
    ap.add_argument("--dropout_prob", type=float, default=0.0, help="Training-time telemetry dropout probability")

    # Evaluate only
    ap.add_argument("--evaluate_only", action="store_true")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--noise_std_pct", type=float, default=0.0, help="Test-time telemetry noise std pct")
    ap.add_argument("--dropout_test_prob", type=float, default=0.0, help="Test-time telemetry dropout probability")

    args = ap.parse_args()

    normalize = not bool(args.no_normalize)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = TraceStore(args.data_dir)
    metas = store.list_trace_metas()

    if len(metas) < 3:
        raise SystemExit("Need at least 3 traces to split train/val/test - add more traces to data/raw")

    train_m, val_m, test_m = split_metas(metas, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed)
    print(f"Traces: total={len(metas)} train={len(train_m)} val={len(val_m)} test={len(test_m)}")

    train_ds = TraceSlidingDataset(
        store,
        train_m,
        past_k=args.past_k,
        normalize=normalize,
        noise=args.noise,
        dropout=args.dropout_prob,
        seed=args.seed,
    )
    val_ds = TraceSlidingDataset(store, val_m, past_k=args.past_k, normalize=normalize, noise=0.0, dropout=0.0, seed=args.seed + 1)
    test_ds = TraceSlidingDataset(store, test_m, past_k=args.past_k, normalize=normalize, noise=0.0, dropout=0.0, seed=args.seed + 2)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False)

    feat_dim = train_ds[0][0].shape[-1]

    model = SmallLSTM(input_size=feat_dim, hidden_size=args.hidden, num_layers=args.num_layers, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / f"forecaster_h{args.past_k}_hid{args.hidden}_best.pt"

    # Evaluate-only path
    if args.evaluate_only:
        if args.ckpt is None:
            raise SystemExit("evaluate_only requires --ckpt")
        ckpt = torch.load(args.ckpt, map_location=device)
        state = ckpt.get("model_state_dict", ckpt.get("model_state", ckpt))
        model.load_state_dict(state)

        mean = ckpt.get("mean", None)
        std = ckpt.get("std", None)
        if isinstance(mean, torch.Tensor):
            mean = mean.cpu().numpy()
        if isinstance(std, torch.Tensor):
            std = std.cpu().numpy()

        # optional test-time noise
        if args.noise_std_pct > 0.0 or args.dropout_test_prob > 0.0:
            test_ds_noise = TraceSlidingDataset(store, test_m, past_k=args.past_k, normalize=normalize, noise=args.noise_std_pct, dropout=args.dropout_test_prob)
            test_loader = DataLoader(test_ds_noise, batch_size=args.batch, shuffle=False)

        rmse, mae = evaluate_model(model, test_loader, device, normalize, mean, std)
        print(f"Test RMSE={rmse:.6f}  Test MAE={mae:.6f}")
        return

    # Training loop with early stopping on val RMSE
    best_val = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_samples = 0

        for Xb, yb in train_loader:
            Xb = Xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()
            pred = model(Xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            total_loss += float(loss.item()) * Xb.shape[0]
            n_samples += Xb.shape[0]

        train_loss = total_loss / max(1, n_samples)

        mean = train_ds.mean if normalize else None
        std = train_ds.std if normalize else None
        val_rmse, val_mae = evaluate_model(model, val_loader, device, normalize, mean, std)

        print(f"[Epoch {epoch}/{args.epochs}] train_loss={train_loss:.6f} val_rmse={val_rmse:.6f} val_mae={val_mae:.6f}")

        if val_rmse < best_val - 1e-9:
            best_val = val_rmse
            epochs_no_improve = 0

            ckpt = {
                "model_state_dict": model.state_dict(),
                "mean": mean,
                "std": std,
                "hidden_size": int(args.hidden),
                "num_layers": int(args.num_layers),
                "dropout": float(args.dropout),
                "past_k": int(args.past_k),
                "input_size": int(feat_dim),
                "normalize": bool(normalize),
                "args": vars(args),
            }
            torch.save(ckpt, best_path)
            print(f"  Saved best model -> {best_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"No improvement for {args.patience} epochs, early stopping.")
                break

    # Evaluate best checkpoint on test
    ckpt = torch.load(best_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)

    mean = ckpt.get("mean", None)
    std = ckpt.get("std", None)
    if isinstance(mean, torch.Tensor):
        mean = mean.cpu().numpy()
    if isinstance(std, torch.Tensor):
        std = std.cpu().numpy()

    print("Evaluating best model on clean test set...")
    rmse_clean, mae_clean = evaluate_model(model, test_loader, device, normalize, mean, std)
    print(f"Test (clean) RMSE={rmse_clean:.6f} MAE={mae_clean:.6f}")

    if args.noise_std_pct > 0.0 or args.dropout_test_prob > 0.0:
        print(f"Evaluating best model on noisy test set (noise={args.noise_std_pct}, dropout={args.dropout_test_prob})...")
        test_ds_noise = TraceSlidingDataset(store, test_m, past_k=args.past_k, normalize=normalize, noise=args.noise_std_pct, dropout=args.dropout_test_prob)
        test_loader_noise = DataLoader(test_ds_noise, batch_size=args.batch, shuffle=False)
        rmse_noise, mae_noise = evaluate_model(model, test_loader_noise, device, normalize, mean, std)
        print(f"Test (noisy) RMSE={rmse_noise:.6f} MAE={mae_noise:.6f}")

    print("Done. Best model saved to:", best_path)


if __name__ == "__main__":
    main()
