"""
subcarrier_env.py

A streaming, trace-driven environment for subcarrier allocation.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception as e:
    raise ImportError(
        "gymnasium is required for sc_marl.env.subcarrier_env.\n"
        "Install it with: python -m pip install gymnasium\n"
        f"Original import error: {e}"
    ) from e

from sc_marl.data.trace_store import (
    SPOKES,
    TRAFFIC_CLASSES,
    TraceMeta,
    TraceStore,
    corrupt_telemetry,
)

# Label encoding for SC assignment
LBL_NONE = 0
LBL_ENT = 1
LBL_RAN = 2
LBL_PON = 3

_CLASS_TO_LBL = {
    "enterprise": LBL_ENT,
    "ran": LBL_RAN,
    "pon": LBL_PON,
}

_LBL_TO_CLASS = {
    LBL_NONE: "none",
    LBL_ENT: "enterprise",
    LBL_RAN: "ran",
    LBL_PON: "pon",
}


@dataclass
class RewardConfig:
    """
    Reward configuration, which the LLM orchestrator can modify.

    weights: importance weights for served traffic per class.
    lambda_reconf: penalty per subcarrier label change (per step).
    lambda_sla: penalty scaling for SLA shortfall.
    sla_min_ratio: minimum served ratio target per class (only applied if offered>0).
    """
    weights: Dict[str, float]
    lambda_reconf: float = 1.0
    lambda_sla: float = 10.0
    sla_min_ratio: Dict[str, float] = None

    def __post_init__(self):
        if self.sla_min_ratio is None:
            # Typical: protect RAN slice by default
            self.sla_min_ratio = {"ran": 0.98}

        # Ensure all expected classes exist in weights (default weight=1.0)
        for c in TRAFFIC_CLASSES:
            self.weights.setdefault(c, 1.0)

    def as_vector(self) -> np.ndarray:
        """
        Objective vector included in the observation to enable preference-conditioned policies.
        Order: [w_ent, w_ran, w_pon, lambda_reconf, sla_ran]
        """
        w_ent = float(self.weights.get("enterprise", 1.0))
        w_ran = float(self.weights.get("ran", 1.0))
        w_pon = float(self.weights.get("pon", 1.0))
        sla_ran = float(self.sla_min_ratio.get("ran", 0.0))
        return np.array([w_ent, w_ran, w_pon, float(self.lambda_reconf), sla_ran], dtype=np.float32)


def enumerate_allocations(max_sc: int = 4) -> List[Tuple[int, int, int]]:
    """
    All (ent, ran, pon) nonnegative integer allocations with sum <= max_sc.
    Count for max_sc=4 is 35 patterns.
    """
    patterns: List[Tuple[int, int, int]] = []
    for e in range(max_sc + 1):
        for r in range(max_sc + 1 - e):
            for p in range(max_sc + 1 - e - r):
                patterns.append((e, r, p))
    return patterns


def _best_assignment_min_changes(
    prev: np.ndarray,
    desired_counts: Tuple[int, int, int],
) -> Tuple[np.ndarray, int]:
    """
    Find an assignment (length 4 labels) that matches desired counts
    and has minimum Hamming distance from prev.

    prev: shape (4,), labels in {0,1,2,3}
    desired_counts: (ent, ran, pon) counts, sum <= 4

    Returns: (new_assignment, changes)
    """
    e, r, p = desired_counts
    u = 4 - (e + r + p)  # unused
    if u < 0:
        raise ValueError("desired_counts sum exceeds 4")

    best_changes = 10**9
    best = None

    desired_hist = {
        LBL_NONE: u,
        LBL_ENT: e,
        LBL_RAN: r,
        LBL_PON: p,
    }

    labels = [LBL_NONE, LBL_ENT, LBL_RAN, LBL_PON]
    for a0 in labels:
        for a1 in labels:
            for a2 in labels:
                for a3 in labels:
                    cand = np.array([a0, a1, a2, a3], dtype=np.int8)

                    if (
                        int(np.sum(cand == LBL_NONE)) != desired_hist[LBL_NONE]
                        or int(np.sum(cand == LBL_ENT)) != desired_hist[LBL_ENT]
                        or int(np.sum(cand == LBL_RAN)) != desired_hist[LBL_RAN]
                        or int(np.sum(cand == LBL_PON)) != desired_hist[LBL_PON]
                    ):
                        continue

                    changes = int(np.sum(cand != prev))
                    if changes < best_changes:
                        best_changes = changes
                        best = cand
                        if best_changes == 0:
                            return best, 0

    if best is None:
        best = prev.copy()
        best_changes = 0

    return best, best_changes


class SubcarrierAllocationEnv(gym.Env):
    """
    Joint-action Gymnasium environment.

    Action:
      MultiDiscrete([N, N, N, N]) where N=35 (allocation patterns)
      action[i] is the pattern index for spoke i.

    Observation (Dict):
      - offered_obs: (S, C) noisy/missing telemetry (float32)
      - prev_alloc:  (S, C) previous alloc counts (float32)
      - last_reconf: (S,) last-step reconfig counts (float32)
      - objective:   (5,) objective vector (float32)
      - t_frac:      (1,) normalized time progress in episode (float32)

    Reward:
      Global shared reward (single scalar) by default.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        trace_store: TraceStore,
        metas: Optional[List[TraceMeta]] = None,
        *,
        reward_cfg: Optional[RewardConfig] = None,
        telemetry_noise_std_pct: float = 0.0,
        telemetry_dropout_prob: float = 0.0,
        telemetry_seed: Optional[int] = None,
        actuation_delay_steps: int = 0,
        max_sc_per_spoke: int = 4,
        per_sc_capacity_gbps: float = 25.0,
        ran_capacity_factor: float = 1.0,
        pon_capacity_factor: float = 1.0,
        la_spacing: int = 1,
    ):
        super().__init__()
        self.store = trace_store
        self.metas = metas if metas is not None else self.store.list_trace_metas()

        self.reward_cfg = reward_cfg or RewardConfig(weights={"enterprise": 1.0, "ran": 2.0, "pon": 1.0})
        self.telemetry_noise_std_pct = float(telemetry_noise_std_pct)
        self.telemetry_dropout_prob = float(telemetry_dropout_prob)
        self.telemetry_seed = telemetry_seed

        self.actuation_delay_steps = int(actuation_delay_steps)
        if self.actuation_delay_steps < 0:
            raise ValueError("actuation_delay_steps must be >= 0")

        self.max_sc = int(max_sc_per_spoke)
        self.sc_capacity = float(per_sc_capacity_gbps)

        # New cross-layer sweep knobs
        self.ran_capacity_factor = float(ran_capacity_factor)
        self.pon_capacity_factor = float(pon_capacity_factor)
        self.la_spacing = int(la_spacing)

        if self.ran_capacity_factor <= 0:
            raise ValueError("ran_capacity_factor must be > 0")
        if self.pon_capacity_factor <= 0:
            raise ValueError("pon_capacity_factor must be > 0")
        if self.la_spacing < 1:
            raise ValueError("la_spacing must be >= 1")

        self.patterns = enumerate_allocations(self.max_sc)
        self.n_actions = len(self.patterns)

        self.action_space = spaces.MultiDiscrete([self.n_actions] * len(SPOKES))

        offered_high = np.full((len(SPOKES), len(TRAFFIC_CLASSES)), 1e6, dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "offered_obs": spaces.Box(low=0.0, high=offered_high, shape=offered_high.shape, dtype=np.float32),
                "prev_alloc": spaces.Box(low=0.0, high=float(self.max_sc), shape=offered_high.shape, dtype=np.float32),
                "last_reconf": spaces.Box(low=0.0, high=float(self.max_sc), shape=(len(SPOKES),), dtype=np.float32),
                "objective": spaces.Box(low=0.0, high=1e6, shape=(5,), dtype=np.float32),
                "t_frac": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
            }
        )

        self._rng = np.random.default_rng(self.telemetry_seed)
        self._trace = None
        self._t = 0
        self._offered_true = None
        self._offered_obs = None
        self._prev_alloc_counts = np.zeros((len(SPOKES), len(TRAFFIC_CLASSES)), dtype=np.int64)
        self._last_reconf = np.zeros((len(SPOKES),), dtype=np.int64)

        self._assign = np.zeros((len(SPOKES), self.max_sc), dtype=np.int8)

        self._pending_actions: List[np.ndarray] = []

    # ---- Public helpers ----

    def set_intent(self, reward_cfg: RewardConfig) -> None:
        self.reward_cfg = reward_cfg

    # ---- Gym API ----

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if options is None:
            options = {}
        meta: Optional[TraceMeta] = options.get("meta", None)
        if meta is None:
            meta = self.metas[int(self._rng.integers(0, len(self.metas)))]

        self._trace = self.store.load_trace(meta)
        self._offered_true = self._trace.offered
        T = self._offered_true.shape[0]

        self._offered_obs = corrupt_telemetry(
            self._offered_true,
            noise_std_pct=self.telemetry_noise_std_pct,
            dropout_prob=self.telemetry_dropout_prob,
            seed=int(self._rng.integers(0, 2**31 - 1)),
            fill="ffill",
        )

        self._t = 0
        self._prev_alloc_counts[:] = 0
        self._last_reconf[:] = 0
        self._assign[:] = 0
        self._pending_actions = []

        for _ in range(self.actuation_delay_steps):
            self._pending_actions.append(np.zeros((len(SPOKES), 3), dtype=np.int64))

        obs = self._build_obs(T)
        info = {"trace_id": self._trace.meta.trace_id}
        return obs, info

    def step(self, action):
        if self._trace is None:
            raise RuntimeError("Call reset() before step().")

        T = self._offered_true.shape[0]
        if self._t >= T:
            raise RuntimeError("Episode is done. Call reset().")

        desired_counts = self._decode_action(action)

        if self.actuation_delay_steps > 0:
            self._pending_actions.append(desired_counts)
            desired_counts_effective = self._pending_actions.pop(0)
        else:
            desired_counts_effective = desired_counts

        total_reconfigs = 0
        reconf_per_spoke = np.zeros((len(SPOKES),), dtype=np.int64)
        new_alloc_counts = np.zeros_like(self._prev_alloc_counts)

        for si in range(len(SPOKES)):
            prev_assign = self._assign[si]
            e, r, p = map(int, desired_counts_effective[si].tolist())
            new_assign, changes = _best_assignment_min_changes(prev_assign, (e, r, p))
            self._assign[si] = new_assign

            # Add spacing penalty as extra "reconfiguration-like" operational cost
            spacing_penalty = self._compute_spacing_penalty(new_assign)

            reconf_per_spoke[si] = changes + spacing_penalty
            total_reconfigs += int(changes + spacing_penalty)

            new_alloc_counts[si, 0] = int(np.sum(new_assign == LBL_ENT))
            new_alloc_counts[si, 1] = int(np.sum(new_assign == LBL_RAN))
            new_alloc_counts[si, 2] = int(np.sum(new_assign == LBL_PON))

        offered_t = self._offered_true[self._t]

        # Effective capacities
        ran_cap_t = self.sc_capacity * self.ran_capacity_factor * new_alloc_counts.astype(np.float32)
        pon_cap_t = self.sc_capacity * self.pon_capacity_factor * new_alloc_counts.astype(np.float32)

        # Cross-layer constraint: served traffic limited by both RAN-side and PON-side capacities
        cap_t = np.minimum(ran_cap_t, pon_cap_t)

        served_t = np.minimum(offered_t, cap_t)
        blocked_t = np.maximum(offered_t - served_t, 0.0)

        reward = self._compute_reward(offered_t, served_t, blocked_t, total_reconfigs)

        self._last_reconf[:] = reconf_per_spoke
        self._prev_alloc_counts[:, :] = new_alloc_counts

        self._t += 1
        terminated = self._t >= T
        truncated = False

        obs = self._build_obs(T) if not terminated else self._terminal_obs()
        info = {
            "t": self._t,
            "trace_id": self._trace.meta.trace_id,
            "offered_true": offered_t.astype(np.float32),
            "served": served_t.astype(np.float32),
            "blocked": blocked_t.astype(np.float32),
            "reconfigs_total": int(total_reconfigs),
            "reconfigs_per_spoke": reconf_per_spoke.astype(np.int64),
            "alloc_counts": new_alloc_counts.astype(np.int64),
            "ran_capacity_factor": float(self.ran_capacity_factor),
            "pon_capacity_factor": float(self.pon_capacity_factor),
            "la_spacing": int(self.la_spacing),
        }
        return obs, float(reward), terminated, truncated, info

    # ---- Internals ----

    def _decode_action(self, action) -> np.ndarray:
        a = np.asarray(action, dtype=np.int64).reshape((len(SPOKES),))
        if np.any(a < 0) or np.any(a >= self.n_actions):
            raise ValueError(f"Action out of bounds: {a}")

        counts = np.zeros((len(SPOKES), 3), dtype=np.int64)
        for si in range(len(SPOKES)):
            e, r, p = self.patterns[int(a[si])]
            counts[si, 0] = e
            counts[si, 1] = r
            counts[si, 2] = p
        return counts

    def _compute_spacing_penalty(self, assign: np.ndarray) -> int:
        """
        Penalize assignments where equal labels are packed too tightly,
        approximating a local-allocation spacing constraint.

        Lower spacing values -> less penalty
        Higher spacing requirements -> more restrictive placement

        Returns an integer penalty added to reconfiguration cost.
        """
        penalty = 0
        for lbl in (LBL_ENT, LBL_RAN, LBL_PON):
            idx = np.where(assign == lbl)[0]
            if len(idx) <= 1:
                continue
            gaps = np.diff(idx)
            shortfalls = np.maximum(self.la_spacing - gaps, 0)
            penalty += int(np.sum(shortfalls))
        return penalty

    def _compute_reward(
        self,
        offered: np.ndarray,
        served: np.ndarray,
        blocked: np.ndarray,
        total_reconfigs: int,
    ) -> float:
        w = np.array(
            [
                float(self.reward_cfg.weights.get("enterprise", 1.0)),
                float(self.reward_cfg.weights.get("ran", 1.0)),
                float(self.reward_cfg.weights.get("pon", 1.0)),
            ],
            dtype=np.float32,
        )

        utility = float(np.sum(served * w[None, :]))

        sla_pen = 0.0
        for c_idx, c_name in enumerate(TRAFFIC_CLASSES):
            if c_name not in self.reward_cfg.sla_min_ratio:
                continue
            target = float(self.reward_cfg.sla_min_ratio[c_name])
            off = offered[:, c_idx]
            srv = served[:, c_idx]
            ratio = np.where(off > 1e-6, srv / (off + 1e-6), 1.0)
            shortfall = np.maximum(target - ratio, 0.0)
            sla_pen += float(np.sum(shortfall * off))

        reconf_pen = float(self.reward_cfg.lambda_reconf) * float(total_reconfigs)
        sla_pen = float(self.reward_cfg.lambda_sla) * float(sla_pen)

        return utility - reconf_pen - sla_pen

    def _build_obs(self, T: int) -> Dict[str, np.ndarray]:
        offered_obs_t = self._offered_obs[self._t]
        obs = {
            "offered_obs": offered_obs_t.astype(np.float32),
            "prev_alloc": self._prev_alloc_counts.astype(np.float32),
            "last_reconf": self._last_reconf.astype(np.float32),
            "objective": self.reward_cfg.as_vector(),
            "t_frac": np.array([self._t / max(T - 1, 1)], dtype=np.float32),
        }
        return obs

    def _terminal_obs(self) -> Dict[str, np.ndarray]:
        return {
            "offered_obs": np.zeros((len(SPOKES), len(TRAFFIC_CLASSES)), dtype=np.float32),
            "prev_alloc": self._prev_alloc_counts.astype(np.float32),
            "last_reconf": self._last_reconf.astype(np.float32),
            "objective": self.reward_cfg.as_vector(),
            "t_frac": np.array([1.0], dtype=np.float32),
        }