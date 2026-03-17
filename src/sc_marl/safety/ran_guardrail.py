from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Deque
from collections import deque

import numpy as np
import gymnasium as gym

# Must match dataset ordering
RAN_IDX = 1  # enterprise=0, ran=1, pon=2
SC_CAP_GBPS = 25.0
MAX_SC = 4


def generate_patterns(max_sc: int = 4):
    """
    Generate all (e, r, p) such that e+r+p <= max_sc.
    Must match the action enumeration used across the project.
    """
    pats = []
    for e in range(max_sc + 1):
        for r in range(max_sc + 1 - e):
            for p in range(max_sc + 1 - e - r):
                pats.append((e, r, p))
    return pats


@dataclass
class GuardrailStats:
    steps: int = 0
    spoke_interventions: int = 0
    steps_with_any_intervention: int = 0


def _nudge_one_sc_to_ran(e: int, r: int, p: int) -> Tuple[int, int, int]:
    """Move 1 SC from enterprise or pon to ran if possible."""
    if e > 0:
        return (e - 1, r + 1, p)
    if p > 0:
        return (e, r + 1, p - 1)
    return (e, r, p)


class RANSlaGuardrailWrapper(gym.Wrapper):
    """
    Safety wrapper that nudges action toward allocating more SC to RAN
    if the next-step demand implies RAN SLA violation.

    IMPORTANT:
    - This wrapper relies on the latest observation via observe(obs).
    - Call env.observe(obs) after reset and after each step.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        sla_target_ran: float = 0.98,
        use_prediction: bool = True,
        max_sc: int = 4,
    ):
        super().__init__(env)
        self.sla_target_ran = float(sla_target_ran)
        self.use_prediction = bool(use_prediction)
        self.max_sc = int(max_sc)

        # Build patterns locally (do NOT depend on env exposing patterns)
        self.patterns = generate_patterns(self.max_sc)
        self.n_actions = len(self.patterns)
        self.pattern_to_index = {pat: i for i, pat in enumerate(self.patterns)}

        self.stats = GuardrailStats()
        self._last_obs = None

        # Sanity check: action_space should match patterns length
        # Most likely MultiDiscrete([35,35,35,35]) or similar.
        try:
            n = int(self.action_space.nvec[0])
            if n != self.n_actions:
                # Not fatal, but warn in a friendly way
                print(f"[Guardrail] WARNING: env action size {n} != generated patterns {self.n_actions}. Guardrail may mis-map actions.")
        except Exception:
            pass

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.stats = GuardrailStats()
        self._last_obs = obs
        return obs, info

    def observe(self, obs: dict) -> None:
        self._last_obs = obs

    def step(self, action):
        a = np.asarray(action, dtype=np.int64).copy()

        # If we don't have the last obs, we can't apply guardrail reliably
        if self._last_obs is None:
            return self.env.step(a)

        # Demand source
        if self.use_prediction and ("pred_offered" in self._last_obs):
            demand = self._last_obs["pred_offered"].astype(np.float32)  # (S,C)
        else:
            demand = self._last_obs["offered_obs"].astype(np.float32)   # (S,C)

        S = a.shape[0]
        interventions_this_step = 0

        for s in range(S):
            idx = int(a[s])
            if idx < 0 or idx >= self.n_actions:
                continue

            e, r, p = self.patterns[idx]

            offered_ran = float(demand[s, RAN_IDX])
            required_cap = offered_ran * self.sla_target_ran
            current_cap = float(r) * SC_CAP_GBPS

            if current_cap + 1e-6 < required_cap:
                e2, r2, p2 = _nudge_one_sc_to_ran(e, r, p)
                if (e2, r2, p2) != (e, r, p):
                    a[s] = self.pattern_to_index[(e2, r2, p2)]
                    interventions_this_step += 1

        # stats
        self.stats.steps += 1
        if interventions_this_step > 0:
            self.stats.steps_with_any_intervention += 1
            self.stats.spoke_interventions += interventions_this_step

        obs, reward, terminated, truncated, info = self.env.step(a)

        # Update last obs for next step
        self._last_obs = obs

        info = dict(info)
        info["guardrail_spoke_interventions"] = interventions_this_step
        info["guardrail_steps_with_any_intervention"] = self.stats.steps_with_any_intervention
        info["guardrail_total_spoke_interventions"] = self.stats.spoke_interventions

        return obs, reward, terminated, truncated, info