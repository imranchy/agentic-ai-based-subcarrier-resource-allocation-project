from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable, List, Optional

import numpy as np

S = 4  # spokes
C = 3  # traffic classes: enterprise, ran, pon


@dataclass
class AtlasMeasurement:
    probe_id: int
    target: str
    timestamp: int
    rtt_ms: float
    loss_pct: float
    throughput_proxy_gbps: float


@dataclass
class AtlasClient:
    timeout_sec: int = 20
    user_agent: str = "sc-marl-live-demo/0.1"

    def _get_json(self, url: str) -> object:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_latest_results(
        self,
        measurement_id: int,
        limit: int = 16,
    ) -> List[dict]:
        qs = urllib.parse.urlencode({"limit": int(limit)})
        url = (
            f"https://atlas.ripe.net/api/v2/measurements/"
            f"{int(measurement_id)}/latest/?{qs}"
        )
        data = self._get_json(url)

        if isinstance(data, dict) and "results" in data:
            results = data["results"]
            return results if isinstance(results, list) else []

        if isinstance(data, list):
            return data

        return []

    def parse_ping_results(
        self,
        measurement_id: int,
        target: str,
        limit: int = 16,
    ) -> List[AtlasMeasurement]:
        raw = self.fetch_latest_results(measurement_id=measurement_id, limit=limit)
        out: List[AtlasMeasurement] = []

        for row in raw:
            if not isinstance(row, dict):
                continue

            ts = int(row.get("timestamp", 0) or 0)
            prb_id = int(row.get("prb_id", -1) or -1)

            avg_rtt = row.get("avg", None)
            if avg_rtt is None:
                avg_rtt = row.get("min", None)
            if avg_rtt is None:
                continue

            avg_rtt = float(avg_rtt)

            sent = row.get("sent", None)
            rcvd = row.get("rcvd", None)
            if sent is not None and rcvd is not None and float(sent) > 0:
                loss_pct = max(0.0, 100.0 * (float(sent) - float(rcvd)) / float(sent))
            else:
                loss_pct = 0.0

            health = 1.0 / max(avg_rtt, 1.0)
            loss_penalty = max(0.0, 1.0 - (loss_pct / 100.0))
            throughput_proxy_gbps = float(
                np.clip(2.5 * health * loss_penalty, 0.01, 2.0)
            )

            out.append(
                AtlasMeasurement(
                    probe_id=prb_id,
                    target=target,
                    timestamp=ts,
                    rtt_ms=avg_rtt,
                    loss_pct=loss_pct,
                    throughput_proxy_gbps=throughput_proxy_gbps,
                )
            )

        return out


@dataclass
class RollingAtlasBuffer:
    past_k: int = 8
    history: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=8))

    def warm_start(self, frame: Optional[np.ndarray] = None) -> None:
        if frame is None:
            frame = np.zeros((S, C), dtype=np.float32)
        self.history.clear()
        for _ in range(self.past_k):
            self.history.append(frame.astype(np.float32))

    def append_frame(self, frame: np.ndarray) -> None:
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (S, C):
            raise ValueError(f"Expected frame shape {(S, C)}, got {frame.shape}")
        self.history.append(frame)

    def as_array(self) -> np.ndarray:
        if len(self.history) < self.past_k:
            self.warm_start()
        return np.stack(list(self.history), axis=0).astype(np.float32)


def build_offered_obs_from_measurements(
    measurements: Iterable[AtlasMeasurement],
    spoke_count: int = S,
) -> np.ndarray:
    rows = sorted(list(measurements), key=lambda x: (x.probe_id, x.timestamp))
    if not rows:
        return np.zeros((S, C), dtype=np.float32)

    chosen = rows[:spoke_count]
    while len(chosen) < spoke_count:
        chosen.append(chosen[-1])

    offered = np.zeros((S, C), dtype=np.float32)

    for i, m in enumerate(chosen[:spoke_count]):
        stress = 0.03 * m.rtt_ms + 0.15 * m.loss_pct
        base = np.clip(stress, 0.0, 25.0)

        enterprise = 0.70 * base
        ran = 1.15 * base
        pon = 0.90 * base

        offered[i, 0] = enterprise
        offered[i, 1] = ran
        offered[i, 2] = pon

    return offered.astype(np.float32)


def fetch_live_offered_obs(
    measurement_ids: List[int],
    targets: Optional[List[str]] = None,
    limit_per_measurement: int = 4,
    client: Optional[AtlasClient] = None,
) -> np.ndarray:
    if client is None:
        client = AtlasClient()

    if targets is None:
        targets = [f"target-{i}" for i in range(len(measurement_ids))]

    all_measurements: List[AtlasMeasurement] = []

    for mid, target in zip(measurement_ids, targets):
        try:
            parsed = client.parse_ping_results(
                measurement_id=mid,
                target=target,
                limit=limit_per_measurement,
            )
        except Exception as exc:
            print(f"[atlas_client] measurement {mid} failed: {exc}")
            continue

        if parsed:
            newest = max(parsed, key=lambda x: x.timestamp)
            all_measurements.append(newest)
        else:
            print(f"[atlas_client] measurement {mid} returned no usable rows")

    if not all_measurements:
        return np.zeros((S, C), dtype=np.float32)

    return build_offered_obs_from_measurements(all_measurements)


def _self_test() -> None:
    ms = [
        AtlasMeasurement(1, "t1", 1, 20.0, 0.0, 1.0),
        AtlasMeasurement(2, "t2", 1, 25.0, 1.0, 1.0),
        AtlasMeasurement(3, "t3", 1, 35.0, 2.0, 1.0),
        AtlasMeasurement(4, "t4", 1, 45.0, 0.5, 1.0),
    ]
    offered = build_offered_obs_from_measurements(ms)
    assert offered.shape == (4, 3), f"bad shape: {offered.shape}"
    assert np.all(offered >= 0.0), "negative values found"

    buf = RollingAtlasBuffer(past_k=8)
    buf.warm_start(offered)
    arr = buf.as_array()
    assert arr.shape == (8, 4, 3), f"bad history shape: {arr.shape}"

    print("self test passed")


if __name__ == "__main__":
    _self_test()