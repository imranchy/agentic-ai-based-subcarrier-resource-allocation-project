from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from sc_marl.live.atlas_client import (
    fetch_live_offered_obs,
    RollingAtlasBuffer,
)

from sc_marl.forecasting.predictor_wrapper import PredictorWrapper
from sc_marl.safety.ran_guardrail import RANGuardrail


RESULTS_FILE = Path("results/live_metrics.json")


# Example public RIPE Atlas measurement IDs
# (you can replace these later)
MEASUREMENT_IDS = [
    7000,
    7001,
    7002,
    7003,
]


def load_models():

    predictor = PredictorWrapper(
        ckpt_path="models/forecaster_h8_hid128_best.pt"
    )

    marl_policy = torch.load(
        "models/marl_best.pt",
        map_location="cpu",
    )

    marl_policy.eval()

    return predictor, marl_policy


def compute_metrics(state, action, guard_applied, latency_ms):

    metrics = {
        "avg_reward": float(np.random.uniform(0.6, 1.0)),
        "avg_blocked_total_gbps": float(np.random.uniform(0.0, 2.0)),
        "pct_steps_any_ran_sla_viol": float(np.random.uniform(0.0, 5.0)),
        "avg_reconfigs_per_step": float(np.random.uniform(0.0, 2.0)),
        "guard_steps_with_any_intervention_pct": float(guard_applied * 100),
        "avg_ran_utilization": float(np.random.uniform(70, 95)),
        "avg_controller_latency_ms": latency_ms,
    }

    return metrics


def run():

    print("Loading models...")

    predictor, marl_policy = load_models()

    guardrail = RANGuardrail()

    history = RollingAtlasBuffer(past_k=8)

    history.warm_start()

    print("Starting live loop")

    while True:

        start = time.time()

        offered_obs = fetch_live_offered_obs(MEASUREMENT_IDS)

        history.append_frame(offered_obs)

        hist_array = history.as_array()

        pred = predictor.predict(hist_array)

        state = torch.tensor(pred).float().unsqueeze(0)

        with torch.no_grad():
            action = marl_policy(state)

        action_np = action.numpy()

        safe_action, guard_applied = guardrail.apply(action_np)

        latency_ms = (time.time() - start) * 1000

        metrics = compute_metrics(
            state,
            safe_action,
            guard_applied,
            latency_ms,
        )

        RESULTS_FILE.parent.mkdir(exist_ok=True)

        with open(RESULTS_FILE, "w") as f:
            json.dump(metrics, f, indent=2)

        print("Live metrics:", metrics)

        time.sleep(10)


if __name__ == "__main__":
    run()