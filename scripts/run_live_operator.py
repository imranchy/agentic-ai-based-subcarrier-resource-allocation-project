from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from sc_marl.live.atlas_client import fetch_live_offered_obs, RollingAtlasBuffer
from sc_marl.forecasting.model import SmallLSTM
from sc_marl.algos.train_marl import SharedActor, build_agent_obs
from sc_marl.safety.ran_guardrail import generate_patterns

RESULTS_FILE = Path("results/live_metrics.json")

# Replace these with real public RIPE Atlas measurement IDs
MEASUREMENT_IDS = [7000, 7001, 7002, 7003]

S = 4
C = 3
FEATS = S * C
RAN_IDX = 1
SC_CAP_GBPS = 25.0
MAX_SC = 4
SLA_TARGET_RAN = 0.98
LOAD_SCALE = 3.0


def _extract_state_dict(ckpt: object) -> dict:
    if not isinstance(ckpt, dict):
        raise ValueError("Unexpected predictor checkpoint format.")

    for key in ("model_state_dict", "state_dict", "model_state", "model"):
        if key in ckpt and isinstance(ckpt[key], dict):
            return ckpt[key]

    if all(isinstance(k, str) for k in ckpt.keys()) and any(
        k.endswith("weight") or k.endswith("bias") for k in ckpt.keys()
    ):
        return ckpt

    raise KeyError(f"Could not find predictor weights. Keys: {list(ckpt.keys())[:20]}")


class LiveForecaster:
    def __init__(self, checkpoint: str, device: str = "cpu"):
        self.device = device
        ckpt = torch.load(checkpoint, map_location=device)

        hidden_size = int(ckpt.get("hidden_size", 128))
        num_layers = int(ckpt.get("num_layers", 1))
        dropout = float(ckpt.get("dropout", 0.0))
        self.normalize = bool(ckpt.get("normalize", True))

        mean = ckpt.get("mean", None)
        std = ckpt.get("std", None)

        if isinstance(mean, torch.Tensor):
            mean = mean.detach().cpu().numpy()
        if isinstance(std, torch.Tensor):
            std = std.detach().cpu().numpy()

        self.mean = mean.astype(np.float32) if isinstance(mean, np.ndarray) else None
        self.std = std.astype(np.float32) if isinstance(std, np.ndarray) else None

        self.model = SmallLSTM(
            input_size=FEATS,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.model.load_state_dict(_extract_state_dict(ckpt))
        self.model.to(device)
        self.model.eval()

    def predict(self, hist_array: np.ndarray) -> np.ndarray:
        arr = np.asarray(hist_array, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1:] != (S, C):
            raise ValueError(f"Expected history shape (K,{S},{C}), got {arr.shape}")

        k = arr.shape[0]
        flat = arr.reshape(k, FEATS)

        if self.normalize and self.mean is not None and self.std is not None:
            flat_n = (flat - self.mean) / self.std
        else:
            flat_n = flat

        xb = torch.from_numpy(flat_n[None, ...]).to(self.device)
        with torch.no_grad():
            out = self.model(xb).detach().cpu().numpy()[0].astype(np.float32)

        if self.normalize and self.mean is not None and self.std is not None:
            out = out * self.std + self.mean

        return np.maximum(out.reshape(S, C), 0.0).astype(np.float32)


def load_actor(checkpoint: str, obs_dim: int, n_actions: int, device: str = "cpu") -> SharedActor:
    ckpt = torch.load(checkpoint, map_location=device)
    hidden = int(ckpt.get("args", {}).get("hidden", 128))
    actor = SharedActor(obs_dim=obs_dim, hidden=hidden, n_actions=n_actions).to(device)
    actor.load_state_dict(ckpt["actor_state"])
    actor.eval()
    return actor


def _nudge_one_sc_to_ran(e: int, r: int, p: int) -> Tuple[int, int, int]:
    if e > 0:
        return (e - 1, r + 1, p)
    if p > 0:
        return (e, r + 1, p - 1)
    return (e, r, p)


def apply_guardrail(
    actions: np.ndarray,
    pred_offered: np.ndarray,
    sla_target_ran: float = SLA_TARGET_RAN,
) -> Tuple[np.ndarray, bool, int]:
    patterns = generate_patterns(MAX_SC)
    pattern_to_index = {pat: i for i, pat in enumerate(patterns)}

    safe = np.asarray(actions, dtype=np.int64).copy()
    interventions = 0

    for s in range(len(safe)):
        idx = int(safe[s])
        if idx < 0 or idx >= len(patterns):
            continue

        e, r, p = patterns[idx]
        offered_ran = float(pred_offered[s, RAN_IDX])
        required_cap = offered_ran * sla_target_ran
        current_cap = float(r) * SC_CAP_GBPS

        if current_cap + 1e-6 < required_cap:
            e2, r2, p2 = _nudge_one_sc_to_ran(e, r, p)
            if (e2, r2, p2) != (e, r, p):
                safe[s] = pattern_to_index[(e2, r2, p2)]
                interventions += 1

    return safe, (interventions > 0), interventions


def actions_to_alloc_counts(actions: np.ndarray) -> np.ndarray:
    patterns = generate_patterns(MAX_SC)
    alloc = np.zeros((S, C), dtype=np.float32)
    for s in range(S):
        e, r, p = patterns[int(actions[s])]
        alloc[s, 0] = float(e)
        alloc[s, 1] = float(r)
        alloc[s, 2] = float(p)
    return alloc


def estimate_metrics(
    offered_obs: np.ndarray,
    pred_offered: np.ndarray,
    alloc_counts: np.ndarray,
    prev_alloc_counts: np.ndarray,
    guard_applied: bool,
    guard_interventions: int,
    latency_ms: float,
) -> dict:
    cap = alloc_counts * SC_CAP_GBPS
    served = np.minimum(offered_obs, cap)
    blocked = np.maximum(offered_obs - served, 0.0)

    ran_offered = float(np.sum(offered_obs[:, RAN_IDX]))
    ran_served = float(np.sum(served[:, RAN_IDX]))
    ran_cap = float(np.sum(cap[:, RAN_IDX]))

    ran_ratio = 1.0 if ran_offered <= 1e-9 else (ran_served / ran_offered)
    sla_viol_pct = 100.0 if ran_ratio < SLA_TARGET_RAN else 0.0

    reconf = np.abs(alloc_counts - prev_alloc_counts).sum(axis=1)
    avg_reconfigs = float(np.mean(reconf))

    ran_util = 0.0 if ran_cap <= 1e-9 else (100.0 * ran_served / ran_cap)

    reward = (
        float(np.sum(served[:, 0]) * 1.0)
        + float(np.sum(served[:, 1]) * 2.0)
        + float(np.sum(served[:, 2]) * 1.0)
        - 1.0 * avg_reconfigs
        - 10.0 * max(0.0, SLA_TARGET_RAN - ran_ratio)
    )

    return {
        "avg_reward": float(reward),
        "avg_blocked_total_gbps": float(np.sum(blocked)),
        "pct_steps_any_ran_sla_viol": float(sla_viol_pct),
        "avg_reconfigs_per_step": float(avg_reconfigs),
        "guard_steps_with_any_intervention_pct": float(100.0 if guard_applied else 0.0),
        "avg_ran_utilization": float(ran_util),
        "avg_controller_latency_ms": float(latency_ms),
        "guardrail_spoke_interventions": int(guard_interventions),
        "offered_obs": offered_obs.tolist(),
        "pred_offered": pred_offered.tolist(),
        "alloc_counts": alloc_counts.tolist(),
    }


def make_obs(
    offered_obs: np.ndarray,
    pred_offered: np.ndarray,
    prev_alloc_counts: np.ndarray,
    last_reconf: np.ndarray,
) -> dict:
    return {
        "offered_obs": offered_obs.astype(np.float32),
        "pred_offered": pred_offered.astype(np.float32),
        "prev_alloc": prev_alloc_counts.astype(np.float32),
        "last_reconf": last_reconf.astype(np.float32),
        "objective": np.array([1.0, 2.0, 1.0, 1.0, SLA_TARGET_RAN], dtype=np.float32),
        "t_frac": np.array([0.0], dtype=np.float32),
    }


def run():
    device = "cpu"
    print("Loading live forecaster and MARL actor...")

    forecaster = LiveForecaster("models/forecaster_h8_hid128_best.pt", device=device)

    dummy_offered = np.zeros((S, C), dtype=np.float32)
    dummy_obs = make_obs(
        offered_obs=dummy_offered,
        pred_offered=dummy_offered,
        prev_alloc_counts=np.zeros((S, C), dtype=np.float32),
        last_reconf=np.zeros((S,), dtype=np.float32),
    )
    obs_dim = build_agent_obs(dummy_obs).shape[1]
    n_actions = len(generate_patterns(MAX_SC))

    actor = load_actor(
        "models/marl_best.pt",
        obs_dim=obs_dim,
        n_actions=n_actions,
        device=device,
    )

    history = RollingAtlasBuffer(past_k=8)
    history.warm_start(np.zeros((S, C), dtype=np.float32))

    prev_alloc_counts = np.zeros((S, C), dtype=np.float32)

    print("Starting live loop... Ctrl+C to stop.")

    while True:
        start = time.time()

        offered_obs = fetch_live_offered_obs(MEASUREMENT_IDS)
        if not np.any(offered_obs):
            print("[live_operator] no usable live data, using small synthetic fallback")
            offered_obs = np.array([
                [8.0, 12.0, 9.0],
                [7.5, 10.5, 8.0],
                [9.0, 13.0, 10.0],
                [6.5, 11.0, 7.5],
            ], dtype=np.float32)
            
        offered_obs = offered_obs * LOAD_SCALE

        print("Current offered_obs:")
        print(np.array2string(offered_obs, precision=3, suppress_small=True))

        history.append_frame(offered_obs)
        hist_array = history.as_array()

        pred_offered = forecaster.predict(hist_array)

        last_reconf = np.zeros((S,), dtype=np.float32)
        obs = make_obs(
            offered_obs=offered_obs,
            pred_offered=pred_offered,
            prev_alloc_counts=prev_alloc_counts,
            last_reconf=last_reconf,
        )

        per_agent_obs = build_agent_obs(obs)
        x = torch.from_numpy(per_agent_obs).to(device)

        with torch.no_grad():
            logits = actor(x)
            raw_actions = torch.argmax(logits, dim=-1).cpu().numpy().astype(np.int64)

        safe_actions, guard_applied, guard_interventions = apply_guardrail(
            raw_actions,
            pred_offered,
            sla_target_ran=SLA_TARGET_RAN,
        )

        alloc_counts = actions_to_alloc_counts(safe_actions)
        reconf_counts = np.abs(alloc_counts - prev_alloc_counts).sum(axis=1).astype(np.float32)

        latency_ms = (time.time() - start) * 1000.0

        metrics = estimate_metrics(
            offered_obs=offered_obs,
            pred_offered=pred_offered,
            alloc_counts=alloc_counts,
            prev_alloc_counts=prev_alloc_counts,
            guard_applied=guard_applied,
            guard_interventions=guard_interventions,
            latency_ms=latency_ms,
        )
        metrics["raw_actions"] = raw_actions.tolist()
        metrics["safe_actions"] = safe_actions.tolist()
        metrics["last_reconf"] = reconf_counts.tolist()
        metrics["timestamp"] = int(time.time())

        RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        print(json.dumps(
            {
                "avg_blocked_total_gbps": metrics["avg_blocked_total_gbps"],
                "pct_steps_any_ran_sla_viol": metrics["pct_steps_any_ran_sla_viol"],
                "avg_ran_utilization": metrics["avg_ran_utilization"],
                "avg_controller_latency_ms": metrics["avg_controller_latency_ms"],
                "guardrail_spoke_interventions": metrics["guardrail_spoke_interventions"],
            },
            indent=2,
        ))

        prev_alloc_counts = alloc_counts.copy()
        time.sleep(10)


if __name__ == "__main__":
    run()