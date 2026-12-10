"""
SignalX — Bridge API Routes (Detection <-> Simulation Integration)
====================================================
Provides RESTful endpoints for the detection-to-simulation bridge.

Endpoints
---------
  GET  /api/bridge/status           — Bridge configuration and status
  POST /api/bridge/process          — Process manual vehicle counts through the bridge
  POST /api/bridge/simulation_step  — Read SUMO TraCI queue and run bridge
  GET  /api/bridge/latest           — Latest bridge cycle result
  GET  /api/bridge/observation      — Controller-ready demand observation
  POST /api/bridge/save_logs        — Persist bridge logs to CSV/JSON
  POST /api/bridge/configure_noise  — Configure detection noise model
  GET  /api/bridge/approach_map     — Return approach-to-SUMO-edge mapping
"""

from __future__ import annotations

from typing import Dict, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.services.bridge.detection_bridge import (
    DetectionNoiseModel,
    DetectionSimulationBridge,
)
from backend.app.services.density.density_estimator import DensityEstimator

router = APIRouter()

_noise_model = DetectionNoiseModel(sigma=1.0, level="custom")
_density_estimator = DensityEstimator()
_bridge = DetectionSimulationBridge(
    noise_model=_noise_model,
    density_estimator=_density_estimator,
    mode="simulation",
)


def get_shared_bridge() -> DetectionSimulationBridge:
    """Return the shared DetectionSimulationBridge instance."""
    return _bridge


class ManualCountsInput(BaseModel):
    counts: Dict[str, int] = Field(
        default={"North": 3, "South": 2, "East": 4, "West": 1},
        description="Per-approach vehicle counts (before noise injection)",
    )
    sim_time_s: float = Field(0.0, ge=0.0)
    frame_index: int = Field(0, ge=0)


class SimStepInput(BaseModel):
    sim_time_s: float = Field(0.0, ge=0.0)
    frame_index: int = Field(0, ge=0)
    tl_id: str = Field("C", min_length=1)


class NoiseConfig(BaseModel):
    level: Optional[Literal["none", "low", "medium", "high", "custom"]] = "custom"
    sigma: float = Field(1.0, ge=0.0)
    bias: float = Field(0.0)
    missed_detection_prob: float = Field(0.0, ge=0.0, le=1.0)
    false_detection_rate: float = Field(0.0, ge=0.0, le=10.0)


class IntegratedRunRequest(BaseModel):
    scenario: Literal["off_peak", "peak", "asymmetric"] = "asymmetric"
    max_steps: int = Field(default=120, ge=10, le=1800)
    seed: Optional[int] = Field(default=42, ge=0)


@router.get("/status")
def bridge_status():
    return _bridge.get_status()


@router.post("/process")
def process_manual_counts(body: ManualCountsInput):
    try:
        result = _bridge.process_manual_counts(
            counts=body.counts,
            frame_index=body.frame_index,
            sim_time_s=body.sim_time_s,
        )
        return {
            "mode": result.mode,
            "frame_index": result.frame_index,
            "sim_time_s": result.sim_time_s,
            "total_count": result.total_count,
            "per_approach": result.per_approach,
            "noise_applied": _bridge.noise_model.is_active(),
            "controller_observation": _bridge.to_controller_observation(result),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Bridge error: {exc}")


@router.post("/simulation_step")
def bridge_simulation_step(body: SimStepInput):
    try:
        result = _bridge.process_simulation_step(
            sim_time_s=body.sim_time_s,
            frame_index=body.frame_index,
            tl_id=body.tl_id,
        )
        return {
            "mode": result.mode,
            "frame_index": result.frame_index,
            "sim_time_s": result.sim_time_s,
            "total_count": result.total_count,
            "per_approach": result.per_approach,
            "controller_observation": _bridge.to_controller_observation(result),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Bridge step error: {exc}")


@router.get("/latest")
def get_latest_cycle():
    result = _bridge.get_latest_cycle()
    if result is None:
        return {"message": "No cycles processed yet. Call /api/bridge/process first."}
    return {
        "mode": result.mode,
        "frame_index": result.frame_index,
        "sim_time_s": result.sim_time_s,
        "total_count": result.total_count,
        "per_approach": result.per_approach,
    }


@router.get("/observation")
def get_controller_observation():
    return _bridge.to_controller_observation()


@router.post("/save_logs")
def save_bridge_logs(prefix: str = "bridge_run"):
    saved = _bridge.save_logs(prefix=prefix)
    if not saved:
        return {"message": "No logs to save. Run some bridge cycles first."}
    return {"saved": saved, "entries": len(_bridge._frame_logs)}


@router.post("/configure_noise")
def configure_noise(config: NoiseConfig):
    global _noise_model
    if config.level and config.level != "custom":
        _noise_model = DetectionNoiseModel.from_level(config.level)
    else:
        _noise_model = DetectionNoiseModel(
            sigma=config.sigma,
            bias=config.bias,
            missed_detection_prob=config.missed_detection_prob,
            false_detection_rate=config.false_detection_rate,
            level="custom",
        )
    _bridge.noise_model = _noise_model
    return {
        "message": "Noise model updated.",
        **_noise_model.get_config(),
    }


@router.get("/approach_map")
def get_approach_map():
    return {
        "approach_to_edge": _bridge.approach_map,
        "description": "Maps North/South/East/West approaches to SUMO inbound edges NC/SC/EC/WC.",
    }


@router.post("/run_integrated")
def run_integrated_bridge(body: IntegratedRunRequest):
    """Run a closed-loop SUMO simulation driven by bridge StructuredTrafficState."""
    try:
        return _bridge.run_sumo_with_bridge(
            scenario=body.scenario,
            max_steps=body.max_steps,
            seed=body.seed,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Integrated run error: {exc}")
