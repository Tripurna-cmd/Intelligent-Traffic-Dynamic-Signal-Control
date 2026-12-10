"""
SignalX — Density API Routes (Traffic Density & Integration)
==================================================
Endpoints
---------
  GET  /api/density/current   — Current per-approach traffic density snapshot
  POST /api/density/estimate  — Estimate traffic density from approach counts
"""

from __future__ import annotations

from typing import Dict

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.app.api.routes.bridge import get_shared_bridge
from backend.app.services.density.density_estimator import DensityEstimator

router = APIRouter()
_estimator = DensityEstimator()


class DensityCountsRequest(BaseModel):
    counts: Dict[str, int] = Field(
        default={"North": 0, "South": 0, "East": 0, "West": 0},
        description="Per-approach vehicle counts",
    )
    frame_index: int = Field(default=0, ge=0)
    timestamp_ms: float = Field(default=0.0, ge=0.0)


@router.get("/current")
def get_current_density():
    """Return the latest per-approach density state from the shared bridge/detection pipeline."""
    bridge = get_shared_bridge()
    state = bridge.get_latest_structured_state()
    if state is not None:
        return {
            "available": True,
            "source_mode": state.mode,
            "timestamp_s": state.timestamp_s,
            "frame_number": state.frame_number,
            "total_count": state.total_count,
            "noise_applied": state.noise_applied,
            "per_approach": {
                k: v.model_dump() for k, v in state.per_approach.items()
            },
        }

    # Return clean zeroed structure when no frames/steps have been processed yet
    empty = _estimator.estimate({"North": 0, "South": 0, "East": 0, "West": 0})
    return {
        "available": False,
        "source_mode": "idle",
        "timestamp_s": 0.0,
        "frame_number": 0,
        "total_count": 0,
        "noise_applied": False,
        "per_approach": {
            app: {
                "approach": app,
                "sumo_edge": bridge.approach_map.get(app, "unknown"),
                "vehicle_count": dr.vehicle_count,
                "raw_count": 0,
                "noisy_count": 0,
                "lane_counts": {},
                "cumulative_count": 0,
                "density_veh_per_100m": dr.density_veh_per_100m,
                "density_category": dr.density_category.value,
                "queue_approx": dr.queue_approx,
                "vehicles_per_lane": dr.vehicles_per_lane,
                "mean_confidence": 1.0,
            }
            for app, dr in empty.items()
        },
    }


@router.post("/estimate")
def estimate_density(body: DensityCountsRequest):
    """Estimate per-approach density and categories from provided vehicle counts."""
    res = _estimator.estimate(
        body.counts,
        frame_index=body.frame_index,
        timestamp_ms=body.timestamp_ms,
    )
    return {
        "frame_index": body.frame_index,
        "timestamp_ms": body.timestamp_ms,
        "methodology": "ROI count smoothed over window, divided by configured ROI length (uncalibrated proxy)",
        "per_approach": {
            app: {
                "approach": dr.approach,
                "vehicle_count": dr.vehicle_count,
                "queue_approx": dr.queue_approx,
                "density_veh_per_100m": dr.density_veh_per_100m,
                "density_category": dr.density_category.value,
                "lane_count": dr.lane_count,
                "vehicles_per_lane": dr.vehicles_per_lane,
            }
            for app, dr in res.items()
        },
    }
