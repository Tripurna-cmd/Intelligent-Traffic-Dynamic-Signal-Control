"""
SignalX — Configurable Detection Noise Model (M2.5 / Bridge)
============================================================
Models realistic perception imperfections before feeding detection outputs
to downstream density estimators or traffic signal controllers:
  - Missed detections (false negatives / dropout probability)
  - False detections (false positive spurious detections)
  - Counting errors (Gaussian jitter + optional systematic bias)
  - Preset severity profiles: 'none', 'low', 'medium', 'high'

Defensive guarantees:
  Invalid detection data (None, NaN, Inf, negative values, non-numeric types)
  is safely sanitized and clamped so it cannot crash the processing pipeline.
"""

from __future__ import annotations

import logging
import math
import random
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

NOISE_PRESETS: Dict[str, Dict[str, float]] = {
    "none": {
        "sigma": 0.0,
        "bias": 0.0,
        "missed_detection_prob": 0.0,
        "false_detection_rate": 0.0,
    },
    "low": {
        "sigma": 0.5,
        "bias": 0.0,
        "missed_detection_prob": 0.05,
        "false_detection_rate": 0.1,
    },
    "medium": {
        "sigma": 1.2,
        "bias": -0.2,
        "missed_detection_prob": 0.12,
        "false_detection_rate": 0.3,
    },
    "high": {
        "sigma": 2.5,
        "bias": -0.5,
        "missed_detection_prob": 0.25,
        "false_detection_rate": 0.7,
    },
}


class DetectionNoiseModel:
    """
    Configurable detection-noise simulator for M2 and M1/M2 integration.
    """

    def __init__(
        self,
        sigma: float = 1.0,
        bias: float = 0.0,
        missed_detection_prob: float = 0.0,
        false_detection_rate: float = 0.0,
        clip_min: int = 0,
        clip_max: int = 50,
        seed: Optional[int] = None,
        level: str = "custom",
    ):
        self.level = level
        self.sigma = max(0.0, float(sigma))
        self.bias = float(bias)
        self.missed_detection_prob = min(1.0, max(0.0, float(missed_detection_prob)))
        self.false_detection_rate = max(0.0, float(false_detection_rate))
        self.clip_min = int(clip_min)
        self.clip_max = int(clip_max)
        self._rng = random.Random(seed)

    @classmethod
    def from_level(
        cls,
        level: str = "none",
        seed: Optional[int] = None,
        clip_min: int = 0,
        clip_max: int = 50,
    ) -> "DetectionNoiseModel":
        """Create a DetectionNoiseModel from a named preset ('none', 'low', 'medium', 'high')."""
        key = (level or "none").lower().strip()
        if key not in NOISE_PRESETS:
            raise ValueError(f"Unknown noise level '{level}'. Choose from: {list(NOISE_PRESETS.keys())}")
        cfg = NOISE_PRESETS[key]
        return cls(
            sigma=cfg["sigma"],
            bias=cfg["bias"],
            missed_detection_prob=cfg["missed_detection_prob"],
            false_detection_rate=cfg["false_detection_rate"],
            clip_min=clip_min,
            clip_max=clip_max,
            seed=seed,
            level=key,
        )

    @staticmethod
    def sanitize_count(value: Any, fallback: int = 0) -> int:
        """Safely coerce an untrusted count to a non-negative integer."""
        if value is None or isinstance(value, bool):
            return fallback
        try:
            num = float(value)
        except (TypeError, ValueError):
            return fallback
        if math.isnan(num) or math.isinf(num):
            return fallback
        return max(0, int(round(num)))

    def _sample_poisson(self, lam: float) -> int:
        """Knuth Poisson sampler for false-positive detection counts."""
        if lam <= 0.0:
            return 0
        limit = math.exp(-lam)
        k = 0
        p = 1.0
        while p > limit and k < 20:
            k += 1
            p *= self._rng.random()
        return max(0, k - 1)

    def apply(self, count: Any) -> int:
        """
        Apply missed detections, false detections, and Gaussian counting noise
        to a raw vehicle count.
        """
        clean = self.sanitize_count(count, fallback=0)

        if (
            self.sigma <= 0.0
            and self.bias == 0.0
            and self.missed_detection_prob <= 0.0
            and self.false_detection_rate <= 0.0
        ):
            return int(max(self.clip_min, min(self.clip_max, clean)))

        # 1. Missed detections (Bernoulli dropout per true vehicle)
        kept = 0
        if self.missed_detection_prob > 0.0:
            for _ in range(clean):
                if self._rng.random() >= self.missed_detection_prob:
                    kept += 1
        else:
            kept = clean

        # 2. False detections (Poisson additions)
        false_pos = self._sample_poisson(self.false_detection_rate)

        # 3. Gaussian counting error + bias
        gauss_err = self._rng.gauss(self.bias, self.sigma) if (self.sigma > 0.0 or self.bias != 0.0) else 0.0
        noisy = kept + false_pos + gauss_err
        return int(max(self.clip_min, min(self.clip_max, round(noisy))))

    def apply_all(self, counts: Dict[str, Any]) -> Dict[str, int]:
        """Apply noise across all approach counts safely."""
        if not isinstance(counts, dict):
            logger.warning("[NoiseModel] Invalid counts container; returning empty dict.")
            return {}
        return {str(approach): self.apply(c) for approach, c in counts.items()}

    def apply_to_detections(
        self,
        detections: List[Any],
        frame_width: int = 1280,
        frame_height: int = 720,
    ) -> List[Any]:
        """
        Apply missed-detection dropout and false-detection bounding-box injection
        to a list of Detection objects (without crashing on malformed entries).
        """
        from backend.app.services.detection.vehicle_detector import Detection

        if not isinstance(detections, list):
            return []

        filtered: List[Any] = []
        for det in detections:
            try:
                if det is None or not hasattr(det, "bbox_xyxy"):
                    continue
                x1, y1, x2, y2 = det.bbox_xyxy
                if any(math.isnan(v) or math.isinf(v) for v in (x1, y1, x2, y2)):
                    continue
                if x2 <= x1 or y2 <= y1:
                    continue
                if self.missed_detection_prob > 0.0 and self._rng.random() < self.missed_detection_prob:
                    continue
                filtered.append(det)
            except Exception:
                continue

        # Inject false detections if configured
        num_fp = self._sample_poisson(self.false_detection_rate)
        for _ in range(num_fp):
            w = self._rng.uniform(40.0, 90.0)
            h = self._rng.uniform(30.0, 70.0)
            x1 = self._rng.uniform(0.0, max(1.0, frame_width - w))
            y1 = self._rng.uniform(0.0, max(1.0, frame_height - h))
            x2 = x1 + w
            y2 = y1 + h
            filtered.append(Detection(
                class_id=2,
                class_name="car",
                confidence=round(self._rng.uniform(0.35, 0.65), 3),
                bbox_xyxy=(round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)),
                center=(round((x1 + x2) / 2.0, 1), round((y1 + y2) / 2.0, 1)),
                area_px=round(w * h, 1),
            ))
        return filtered

    def is_active(self) -> bool:
        return (
            self.sigma > 0.0
            or self.bias != 0.0
            or self.missed_detection_prob > 0.0
            or self.false_detection_rate > 0.0
        )

    def get_config(self) -> dict:
        return {
            "level": self.level,
            "sigma": self.sigma,
            "bias": self.bias,
            "missed_detection_prob": self.missed_detection_prob,
            "false_detection_rate": self.false_detection_rate,
            "clip_min": self.clip_min,
            "clip_max": self.clip_max,
        }
