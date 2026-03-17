# src/sc_marl/forecasting/predictor_wrapper.py
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Deque, Optional

import numpy as np
import torch
import gymnasium as gym

from sc_marl.forecasting.model import SmallLSTM

# Constants matching dataset shapes
S = 4
C = 3
FEATS = S * C


def _extract_state_dict(ckpt: object) -> dict:
    """Extract a PyTorch state_dict from common checkpoint formats."""
    if not isinstance(ckpt, dict):
        raise ValueError("Unexpected predictor checkpoint format (expected dict).")

    for key in ("model_state_dict", "state_dict", "model_state", "model"):
        if key in ckpt and isinstance(ckpt[key], dict):
            return ckpt[key]

    # Sometimes the checkpoint itself is already the state_dict
    # (saved via torch.save(model.state_dict(), path))
    if all(isinstance(k, str) for k in ckpt.keys()) and any(k.endswith("weight") or k.endswith("bias") for k in ckpt.keys()):
        return ckpt  # type: ignore[return-value]

    raise KeyError(
        "Could not find model weights in checkpoint. Expected one of keys: model_state_dict, state_dict, model_state, model." \
        f" Available keys: {list(ckpt.keys())[:50]}"
    )


class PredictorWrapper(gym.Wrapper):
    """Gym wrapper that runs a pretrained SmallLSTM forecaster.

    Adds 'pred_offered' to observation dict: shape (S, C), denormalized Gbps.

    Notes:
    - The forecaster checkpoint should be produced by sc_marl.forecasting.train_forecaster.
    - If checkpoint has normalize=True and mean/std arrays, those are used automatically.
    """

    def __init__(
        self,
        env: gym.Env,
        checkpoint: str,
        device: str = "cpu",
        past_k: int = 8,
        normalize: Optional[bool] = None,
    ):
        super().__init__(env)

        self.device = device
        self.past_k = int(past_k)

        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Predictor checkpoint not found: {ckpt_path}")

        ckpt = torch.load(str(ckpt_path), map_location=self.device)

        # Config from checkpoint
        hid = int(ckpt.get("hidden_size", 128)) if isinstance(ckpt, dict) else 128
        num_layers = int(ckpt.get("num_layers", 1)) if isinstance(ckpt, dict) else 1
        dropout = float(ckpt.get("dropout", 0.0)) if isinstance(ckpt, dict) else 0.0

        ckpt_normalize = bool(ckpt.get("normalize", True)) if isinstance(ckpt, dict) else True
        self.normalize = ckpt_normalize if normalize is None else bool(normalize)

        mean = ckpt.get("mean", None) if isinstance(ckpt, dict) else None
        std = ckpt.get("std", None) if isinstance(ckpt, dict) else None

        # mean/std may be numpy arrays or torch tensors
        if isinstance(mean, torch.Tensor):
            mean = mean.detach().cpu().numpy()
        if isinstance(std, torch.Tensor):
            std = std.detach().cpu().numpy()

        self.mean = mean.astype(np.float32) if isinstance(mean, np.ndarray) else None
        self.std = std.astype(np.float32) if isinstance(std, np.ndarray) else None

        # Build model and load weights
        self.model = SmallLSTM(input_size=FEATS, hidden_size=hid, num_layers=num_layers, dropout=dropout)
        state = _extract_state_dict(ckpt)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        # History buffer of offered_obs frames (each (S,C))
        self._hist: Deque[np.ndarray] = deque(maxlen=self.past_k)

        # Extend observation space if it's a Dict
        obs_space = self.env.observation_space.spaces.copy() if isinstance(self.env.observation_space, gym.spaces.Dict) else None
        if obs_space is not None:
            from gymnasium import spaces

            upper = np.full((S, C), 1e6, dtype=np.float32)
            obs_space["pred_offered"] = spaces.Box(low=0.0, high=upper, shape=(S, C), dtype=np.float32)
            self.observation_space = spaces.Dict(obs_space)

    def _run_predictor(self) -> np.ndarray:
        if len(self._hist) < self.past_k:
            return np.zeros((S, C), dtype=np.float32)

        k = self.past_k
        arr = np.stack(list(self._hist), axis=0).reshape(k, FEATS).astype(np.float32)

        if self.normalize and (self.mean is not None) and (self.std is not None):
            arr_n = (arr - self.mean) / self.std
        else:
            arr_n = arr

        xb = torch.from_numpy(arr_n[None, ...]).to(self.device)
        with torch.no_grad():
            out = self.model(xb)
        pred = out.detach().cpu().numpy()[0].astype(np.float32)

        if self.normalize and (self.mean is not None) and (self.std is not None):
            pred = pred * self.std + self.mean

        pred = pred.reshape(S, C)
        return np.maximum(pred, 0.0).astype(np.float32)

    # ---- Gym wrappers ----
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        offered_obs = obs.get("offered_obs")
        self._hist.clear()
        if offered_obs is None:
            for _ in range(self.past_k):
                self._hist.append(np.zeros((S, C), dtype=np.float32))
        else:
            for _ in range(self.past_k):
                self._hist.append(offered_obs.astype(np.float32))

        obs = dict(obs)
        obs["pred_offered"] = self._run_predictor()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        offered_obs = obs.get("offered_obs")
        if offered_obs is not None:
            self._hist.append(offered_obs.astype(np.float32))

        obs = dict(obs)
        obs["pred_offered"] = self._run_predictor()
        return obs, reward, terminated, truncated, info
