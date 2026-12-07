"""
SignalX — Traffic Density Estimator (M2 — Density Estimation)
=============================================================
Estimates per-approach and per-lane traffic density from vehicle counts
obtained via YOLO detection and ByteTrack multi-object tracking.

Density methodology & calibration note
--------------------------------------
  Without camera homography calibration (pixel-to-metre mapping), `density_veh_per_100m`
  is computed as an engineering approximation over the configured ROI length:
      density_veh_per_100m = smoothed_count / (approach_length_m / 100.0)
  Raw vehicle counts alone are NOT presented as calibrated physical traffic density.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class DensityCategory(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    VERY_HIGH = "VERY_HIGH"


@dataclass
class ApproachDensityResult:
    """Density estimate for a single intersection approach."""
    approach: str
    vehicle_count: int
    queue_approx: int
    density_veh_per_100m: float
    density_category: DensityCategory
    lane_count: int
    vehicles_per_lane: float
    frame_index: int
    timestamp_ms: float
    lane_counts: Dict[str, int] = field(default_factory=dict)
    mean_confidence: float = 1.0
    methodology: str = "uncalibrated_roi_length_approximation"


class DensityEstimator:
    """Converts per-approach and per-lane vehicle counts into density estimates."""

    DEFAULT_THRESHOLDS = {
        "low": 4,       # 0-4 vehicles -> LOW
        "medium": 8,    # 5-8 vehicles -> MEDIUM
        "high": 14,     # 9-14 vehicles -> HIGH; >14 -> VERY_HIGH
    }

    def __init__(
        self,
        approach_length_m: float = 50.0,
        lanes_per_approach: int = 2,
        thresholds: Optional[Dict[str, int]] = None,
        stationary_fraction: float = 0.6,
        history_window: int = 5,
    ):
        self.approach_length_m = max(1.0, float(approach_length_m))
        self.lanes_per_approach = max(1, int(lanes_per_approach))
        self.thresholds = thresholds or dict(self.DEFAULT_THRESHOLDS)
        self.stationary_fraction = min(1.0, max(0.0, float(stationary_fraction)))
        self._history_window = max(1, int(history_window))

        self._history: Dict[str, List[int]] = {
            "North": [], "South": [], "East": [], "West": []
        }

    def estimate(
        self,
        counts: Dict[str, int],
        frame_index: int = 0,
        timestamp_ms: float = 0.0,
        lane_counts_by_approach: Optional[Dict[str, Dict[str, int]]] = None,
        confidences_by_approach: Optional[Dict[str, float]] = None,
    ) -> Dict[str, ApproachDensityResult]:
        """Estimate density for all approaches in `counts`."""
        results: Dict[str, ApproachDensityResult] = {}
        lane_map = lane_counts_by_approach or {}
        conf_map = confidences_by_approach or {}

        for approach, raw_count in counts.items():
            safe_count = max(0, int(raw_count))
            hist = self._history.setdefault(approach, [])
            hist.append(safe_count)
            if len(hist) > self._history_window:
                hist.pop(0)

            smooth_count = int(round(sum(hist) / len(hist)))
            density_vpm = smooth_count / (self.approach_length_m / 100.0)
            category = self._classify(smooth_count)
            queue_est = int(round(smooth_count * self.stationary_fraction))
            app_lanes = lane_map.get(approach, {})
            lane_n = max(len(app_lanes), self.lanes_per_approach)

            results[approach] = ApproachDensityResult(
                approach=approach,
                vehicle_count=smooth_count,
                queue_approx=queue_est,
                density_veh_per_100m=round(density_vpm, 2),
                density_category=category,
                lane_count=lane_n,
                vehicles_per_lane=round(smooth_count / lane_n, 2),
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                lane_counts=dict(app_lanes),
                mean_confidence=round(float(conf_map.get(approach, 1.0)), 3),
            )

        return results

    def _classify(self, count: int) -> DensityCategory:
        if count <= self.thresholds["low"]:
            return DensityCategory.LOW
        elif count <= self.thresholds["medium"]:
            return DensityCategory.MEDIUM
        elif count <= self.thresholds["high"]:
            return DensityCategory.HIGH
        else:
            return DensityCategory.VERY_HIGH

    def reset_history(self) -> None:
        self._history = {k: [] for k in self._history}

    def get_config(self) -> dict:
        return {
            "approach_length_m": self.approach_length_m,
            "lanes_per_approach": self.lanes_per_approach,
            "thresholds": self.thresholds,
            "stationary_fraction": self.stationary_fraction,
            "history_window": self._history_window,
            "methodology": "ROI count smoothed over window, divided by configured ROI length (uncalibrated proxy)",
        }


def sumo_queue_to_density(
    queue_lengths: Dict[str, int],
    estimator: Optional[DensityEstimator] = None,
    frame_index: int = 0,
    timestamp_ms: float = 0.0,
) -> Dict[str, ApproachDensityResult]:
    """Convert SUMO TraCI queue lengths to density estimates."""
    est = estimator or DensityEstimator()
    return est.estimate(queue_lengths, frame_index=frame_index, timestamp_ms=timestamp_ms)
