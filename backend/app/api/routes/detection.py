"""
SignalX — Vehicle Detection API Routes (M2)
===========================================
Endpoints
---------
  GET  /api/detection/status         — Detector status and dependency check
  POST /api/detection/video          — Process MP4/AVI/webcam video through M2 pipeline
  GET  /api/detection/results        — Latest detection & tracking results
  POST /api/detection/from_queue     — Generate synthetic detection from SUMO queue data
  GET  /api/detection/week2_progress — M2 implementation status checklist
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.app.api.routes.bridge import get_shared_bridge
from backend.app.schemas.traffic_state import VideoDetectionRequest
from backend.app.services.density.density_estimator import DensityEstimator
from backend.app.services.detection.noise_model import DetectionNoiseModel
from backend.app.services.detection.vehicle_detector import (
    CV2_AVAILABLE,
    VehicleDetector,
    YOLO_AVAILABLE,
)
from backend.app.services.detection.video_processor import VideoProcessor

router = APIRouter()

_detector = VehicleDetector(model_name="yolov8n", conf_threshold=0.4, device="cpu")
_latest_detection_result: Optional[Dict[str, Any]] = None


class QueueInput(BaseModel):
    """Request body for /from_queue endpoint."""
    queue: Dict[str, int] = {
        "North": 3, "South": 2, "East": 4, "West": 1
    }


@router.get("/status")
def detection_status():
    """Return detector configuration, weight loading, and dependency status."""
    status = _detector.get_status()
    status["has_latest_results"] = _latest_detection_result is not None
    return status


@router.post("/video")
def process_video_endpoint(body: VideoDetectionRequest):
    """Process an MP4/AVI video or webcam stream through YOLO + ByteTrack + Density."""
    global _latest_detection_result
    _detector.conf_threshold = body.conf_threshold
    noise = DetectionNoiseModel.from_level(body.noise_level)
    processor = VideoProcessor(
        detector=_detector,
        density_estimator=DensityEstimator(),
        noise_model=noise,
    )
    try:
        states, summary = processor.process(
            source=body.video_path,
            sample_every_n=body.sample_every_n,
            max_frames=body.max_frames,
            use_bytetrack=body.use_bytetrack,
            save_annotated_video=body.save_annotated_video,
            output_video_path=body.output_video_path,
            save_logs=body.save_logs,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video processing failed: {exc}")

    # Sync latest structured state into shared bridge for /api/density/current
    bridge = get_shared_bridge()
    if states:
        bridge.ingest_structured_state(states[-1])

    payload = {
        "summary": asdict(summary),
        "recent_frames": [s.model_dump() for s in states[-10:]],
    }
    _latest_detection_result = payload
    return payload


@router.get("/results")
def get_detection_results():
    """Return the most recent video/detection pipeline results."""
    if _latest_detection_result is None:
        return {
            "available": False,
            "message": "No detection results recorded yet. POST /api/detection/video first.",
        }
    return {
        "available": True,
        **_latest_detection_result,
    }


@router.post("/from_queue")
def detect_from_queue(body: QueueInput):
    """Generate synthetic vehicle detection from SUMO queue counts."""
    result = _detector.simulate_detection_from_queue(body.queue)
    return {
        "mode": "simulation_bridge",
        "input_queue": body.queue,
        "detection_output": {
            approach: {
                "vehicle_count": d.vehicle_count,
                "noisy_count": d.noisy_count,
                "density_veh_per_100m": d.density_veh_per_100m,
            }
            for approach, d in result.items()
        },
        "note": "Noisy counts simulate YOLO detection error on camera footage.",
    }


@router.get("/week2_progress")
def week2_progress():
    """Return M2 implementation progress checklist."""
    return {
        "module": "M2 — Vehicle Detection and Density Estimation",
        "timeline": "Weeks 2–5",
        "deliverable": "Detector + ByteTrack tracker + density estimator + evaluator + noise model",
        "status": {
            "yolo_model_loading":       {"done": _detector._model is not None, "note": "YOLOv8n local weights"},
            "single_frame_detection":   {"done": True, "note": "detect_frame() implemented"},
            "vehicle_class_filtering":  {"done": True, "note": "COCO IDs: car=2, moto=3, bus=5, truck=7"},
            "lane_and_roi_counting":    {"done": True, "note": "Per-approach & per-lane ROI counting"},
            "bytetrack_tracking":       {"done": True, "note": "Two-stage Kalman+Hungarian ByteTracker & Ultralytics ByteTrack"},
            "occlusion_handling":       {"done": True, "note": "Low-conf Stage 2 recovery + Kalman coasting"},
            "density_estimation":       {"done": True, "note": "LOW/MEDIUM/HIGH/VERY_HIGH + vehicles/100m + queue approx"},
            "noise_modelling":          {"done": True, "note": "Missed, false, Gaussian errors + presets"},
            "video_batch_processing":   {"done": CV2_AVAILABLE, "note": "MP4, AVI, webcam via VideoProcessor"},
            "map_and_mae_evaluation":   {"done": True, "note": "Precision, Recall, mAP50, mAP50-95, Counting MAE"},
        },
        "dependencies": {
            "ultralytics": YOLO_AVAILABLE,
            "opencv": CV2_AVAILABLE,
            "numpy": True,
        },
    }
