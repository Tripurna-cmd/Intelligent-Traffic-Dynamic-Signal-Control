"""
SignalX — Structured Traffic State & API Schemas
=================================================
Defines the canonical interface between M2 (Detection / Tracking / Density)
and M1 (SUMO / TraCI Signal Controllers), plus API request/response schemas.
"""

from __future__ import annotations

from typing import Dict, Literal, Optional
from pydantic import BaseModel, Field


class ApproachTrafficState(BaseModel):
    """Structured per-approach traffic observation produced by M2."""
    approach: Literal["North", "South", "East", "West"]
    sumo_edge: str = Field(..., description="Mapped SUMO inbound edge ID (NC/SC/EC/WC)")
    vehicle_count: int = Field(ge=0, description="Active vehicle count in approach ROI")
    raw_count: int = Field(ge=0, description="Unperturbed count before noise injection")
    noisy_count: int = Field(ge=0, description="Count after detection noise model")
    lane_counts: Dict[str, int] = Field(default_factory=dict, description="Per-lane counts")
    cumulative_count: int = Field(default=0, ge=0, description="Unique tracked vehicles counted")
    density_veh_per_100m: float = Field(ge=0.0, description="Estimated density (veh / 100m ROI)")
    density_category: Literal["LOW", "MEDIUM", "HIGH", "VERY_HIGH"]
    queue_approx: int = Field(ge=0, description="Estimated queued/stationary vehicles")
    vehicles_per_lane: float = Field(ge=0.0)
    mean_confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class StructuredTrafficState(BaseModel):
    """Canonical M2 -> M1 structured traffic state snapshot."""
    timestamp_s: float = Field(ge=0.0)
    timestamp_ms: float = Field(ge=0.0)
    frame_number: int = Field(ge=0)
    mode: Literal["video", "simulation", "manual"]
    total_count: int = Field(ge=0)
    noise_applied: bool = False
    noise_level: str = "none"
    per_approach: Dict[str, ApproachTrafficState]


class SimulationStartRequest(BaseModel):
    """Request schema for POST /api/simulation/start."""
    scenario: Literal["off_peak", "peak", "asymmetric", "emergency_priority", "oversaturated"] = "off_peak"
    controller: Literal["fixed_time", "actuated", "max_pressure", "adaptive", "dqn"] = "fixed_time"
    max_steps: int = Field(default=600, ge=10, le=3600)
    log_every: int = Field(default=10, ge=1, le=100)
    gui: bool = False
    seed: Optional[int] = Field(default=None, ge=0)


class VideoDetectionRequest(BaseModel):
    """Request schema for POST /api/detection/video."""
    video_path: str = Field(..., min_length=1, description="Path to MP4/AVI file or webcam index ('0')")
    conf_threshold: float = Field(default=0.4, ge=0.05, le=0.99)
    sample_every_n: int = Field(default=1, ge=1, le=30)
    max_frames: int = Field(default=300, ge=1, le=10000)
    use_bytetrack: bool = True
    noise_level: Literal["none", "low", "medium", "high"] = "none"
    save_annotated_video: bool = False
    output_video_path: Optional[str] = None
    save_logs: bool = True
