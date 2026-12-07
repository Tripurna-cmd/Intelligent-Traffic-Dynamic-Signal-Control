"""
SignalX — Video Processing Pipeline (M2.6)
===========================================
End-to-end traffic video processing for MP4, AVI, and webcam inputs:
  Video Frame -> YOLO Detection -> ByteTrack Tracking -> Lane & Approach Counting
  -> Density Estimation -> Noise Modelling -> StructuredTrafficState
  -> Annotated Video Visualization & CSV/JSON Logging
"""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

from backend.app.schemas.traffic_state import (
    ApproachTrafficState,
    StructuredTrafficState,
)
from backend.app.services.density.density_estimator import DensityEstimator
from backend.app.services.detection.noise_model import DetectionNoiseModel
from backend.app.services.detection.vehicle_detector import (
    CV2_AVAILABLE,
    VehicleDetector,
)
from backend.app.services.tracking.vehicle_tracker import ByteTracker

logger = logging.getLogger(__name__)

if CV2_AVAILABLE:
    import cv2

APPROACHES = ["North", "South", "East", "West"]
DEFAULT_APPROACH_TO_EDGE = {
    "North": "NC",
    "South": "SC",
    "East": "EC",
    "West": "WC",
}


@dataclass
class VideoProcessingSummary:
    """Aggregate summary returned after processing a video or stream."""
    source: str
    frames_read: int
    frames_processed: int
    fps: float
    resolution: str
    model_loaded: bool
    use_bytetrack: bool
    noise_level: str
    cumulative_approach_counts: Dict[str, int]
    cumulative_lane_counts: Dict[str, int]
    total_unique_tracked: int
    latest_state: Optional[dict]
    output_video_path: Optional[str] = None
    csv_log_path: Optional[str] = None
    json_log_path: Optional[str] = None
    wall_time_s: float = 0.0


class VideoProcessor:
    """Processes MP4, AVI, or webcam streams through the complete M2 pipeline."""

    def __init__(
        self,
        detector: Optional[VehicleDetector] = None,
        tracker: Optional[ByteTracker] = None,
        density_estimator: Optional[DensityEstimator] = None,
        noise_model: Optional[DetectionNoiseModel] = None,
        approach_map: Optional[Dict[str, str]] = None,
        output_dir: Optional[Path] = None,
    ):
        self.detector = detector or VehicleDetector(model_name="yolov8n", conf_threshold=0.4)
        counting_lines = {
            app: roi.counting_line
            for app, roi in self.detector.rois.items()
            if roi.counting_line is not None
        }
        self.tracker = tracker or ByteTracker(counting_lines=counting_lines)
        self.density_estimator = density_estimator or DensityEstimator()
        self.noise_model = noise_model or DetectionNoiseModel.from_level("none")
        self.approach_map = approach_map or dict(DEFAULT_APPROACH_TO_EDGE)

        project_root = Path(__file__).resolve().parents[4]
        self.output_dir = Path(output_dir) if output_dir else (project_root / "data" / "results")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _parse_source(source: Union[str, int]) -> Union[str, int]:
        if isinstance(source, int):
            return source
        s = str(source).strip()
        if s.isdigit():
            return int(s)
        return s

    @staticmethod
    def _draw_annotations(
        frame,
        tracks,
        detector: VehicleDetector,
        state: StructuredTrafficState,
    ):
        """Draw ROIs, counting lines, bounding boxes, track IDs, and HUD overlay."""
        vis = frame.copy()
        colors = {
            "North": (255, 180, 0),
            "South": (0, 200, 255),
            "East": (0, 255, 120),
            "West": (200, 120, 255),
        }

        # Approach ROIs and counting lines
        for app, roi in detector.rois.items():
            col = colors.get(app, (200, 200, 200))
            cv2.rectangle(vis, (roi.x1, roi.y1), (roi.x2, roi.y2), col, 2)
            if roi.counting_line is not None:
                p1, p2 = roi.counting_line
                cv2.line(vis, p1, p2, (0, 255, 255), 2)
            app_state = state.per_approach.get(app)
            label = (
                f"{app}: {app_state.vehicle_count} ({app_state.density_category})"
                if app_state else app
            )
            cv2.putText(
                vis, label, (roi.x1 + 6, max(20, roi.y1 + 22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2,
            )

        # Tracked bounding boxes
        for trk in tracks:
            x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox_xyxy]
            box_col = (0, 165, 255) if trk.occluded else (50, 220, 50)
            cv2.rectangle(vis, (x1, y1), (x2, y2), box_col, 2)
            tag = f"ID:{trk.track_id} {trk.class_name} {trk.confidence:.2f}"
            if trk.occluded:
                tag += " [OCC]"
            cv2.putText(
                vis, tag, (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_col, 1,
            )

        # HUD banner
        hud = f"Frame {state.frame_number} | Total={state.total_count} | Tracked={len(tracks)}"
        cv2.rectangle(vis, (0, 0), (540, 28), (20, 20, 20), -1)
        cv2.putText(vis, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return vis

    def process(
        self,
        source: Union[str, int],
        sample_every_n: int = 1,
        max_frames: int = 300,
        use_bytetrack: bool = True,
        save_annotated_video: bool = False,
        output_video_path: Optional[str | Path] = None,
        save_logs: bool = True,
        log_prefix: str = "video_detection",
    ) -> tuple[List[StructuredTrafficState], VideoProcessingSummary]:
        """
        Process a video file (.mp4/.avi) or webcam stream (`0`).

        Raises
        ------
        RuntimeError
            If OpenCV is unavailable.
        FileNotFoundError
            If a file path source does not exist or cannot be opened.
        """
        if not CV2_AVAILABLE:
            raise RuntimeError("opencv-python is required for video processing.")

        parsed_source = self._parse_source(source)
        if isinstance(parsed_source, str):
            src_path = Path(parsed_source)
            if not src_path.exists():
                raise FileNotFoundError(f"Video file not found: {parsed_source}")

        cap = cv2.VideoCapture(parsed_source)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video source: {parsed_source}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

        writer = None
        final_video_path: Optional[Path] = None
        if save_annotated_video:
            ts = int(time.time())
            final_video_path = (
                Path(output_video_path)
                if output_video_path
                else (self.output_dir / f"{log_prefix}_{ts}.mp4")
            )
            final_video_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(final_video_path), fourcc, fps, (width, height))

        wall_start = time.perf_counter()
        self.tracker.reset()
        self.density_estimator.reset_history()

        states: List[StructuredTrafficState] = []
        frame_idx = 0
        processed = 0

        try:
            while processed < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % max(1, sample_every_n) != 0:
                    frame_idx += 1
                    continue

                ts_ms = (frame_idx / fps) * 1000.0
                ts_s = frame_idx / fps

                if use_bytetrack and self.detector._model is not None:
                    frame_res = self.detector.detect_and_track_frame(frame, frame_idx, ts_ms)
                else:
                    frame_res = self.detector.detect_frame(frame, frame_idx, ts_ms)

                # Apply optional detection-level noise
                dets = self.noise_model.apply_to_detections(
                    frame_res.raw_detections, frame_width=width, frame_height=height
                )

                # Update ByteTracker (either via external Ultralytics IDs or local Kalman+Hungarian ByteTracker)
                if dets and all(d.track_id is not None for d in dets):
                    ext = [
                        (int(d.track_id), d.class_id, d.class_name, d.confidence, d.bbox_xyxy, d.approach, d.lane_id)
                        for d in dets
                    ]
                    tracks = self.tracker.update_from_external_tracks(ext, frame_idx)
                else:
                    det_tuples = [(d.class_id, d.class_name, d.confidence, d.bbox_xyxy) for d in dets]
                    meta = [(d.approach, d.lane_id) for d in dets]
                    tracks = self.tracker.update(det_tuples, frame_idx, det_metadata=meta)

                # Aggregate raw counts, lane counts, and confidences
                raw_counts: Dict[str, int] = {}
                lane_counts_by_app: Dict[str, Dict[str, int]] = {}
                conf_by_app: Dict[str, float] = {}

                for app in APPROACHES:
                    app_res = frame_res.per_approach.get(app)
                    if self.detector._model is not None:
                        # Count from noise-filtered detections inside ROI
                        roi = self.detector.rois.get(app)
                        app_dets = [
                            d for d in dets
                            if (d.approach == app) or (roi is not None and roi.contains(*d.center))
                        ]
                        raw_counts[app] = len(app_dets)
                        lane_map: Dict[str, int] = {}
                        for lid, lroi in self.detector.lane_rois.items():
                            if lroi.approach == app:
                                lane_map[lid] = sum(1 for d in app_dets if lroi.contains(*d.center))
                        lane_counts_by_app[app] = lane_map
                        conf_by_app[app] = (
                            sum(d.confidence for d in app_dets) / len(app_dets) if app_dets else 1.0
                        )
                    else:
                        raw_counts[app] = app_res.vehicle_count if app_res else 0
                        lane_counts_by_app[app] = app_res.lane_counts if app_res else {}
                        conf_by_app[app] = app_res.mean_confidence if app_res else 0.0

                noisy_counts = (
                    self.noise_model.apply_all(raw_counts)
                    if (self.detector._model is None and self.noise_model.is_active())
                    else dict(raw_counts)
                )

                density_map = self.density_estimator.estimate(
                    noisy_counts,
                    frame_index=frame_idx,
                    timestamp_ms=ts_ms,
                    lane_counts_by_approach=lane_counts_by_app,
                    confidences_by_approach=conf_by_app,
                )

                cum_app = self.tracker.get_cumulative_approach_counts()
                per_app_state: Dict[str, ApproachTrafficState] = {}
                for app in APPROACHES:
                    dr = density_map[app]
                    per_app_state[app] = ApproachTrafficState(
                        approach=app,  # type: ignore[arg-type]
                        sumo_edge=self.approach_map.get(app, "unknown"),
                        vehicle_count=dr.vehicle_count,
                        raw_count=raw_counts.get(app, 0),
                        noisy_count=noisy_counts.get(app, 0),
                        lane_counts=dr.lane_counts,
                        cumulative_count=cum_app.get(app, 0),
                        density_veh_per_100m=dr.density_veh_per_100m,
                        density_category=dr.density_category.value,  # type: ignore[arg-type]
                        queue_approx=dr.queue_approx,
                        vehicles_per_lane=dr.vehicles_per_lane,
                        mean_confidence=dr.mean_confidence,
                    )

                state = StructuredTrafficState(
                    timestamp_s=round(ts_s, 3),
                    timestamp_ms=round(ts_ms, 2),
                    frame_number=frame_idx,
                    mode="video",
                    total_count=sum(s.vehicle_count for s in per_app_state.values()),
                    noise_applied=self.noise_model.is_active(),
                    noise_level=self.noise_model.level,
                    per_approach=per_app_state,
                )
                states.append(state)

                if writer is not None:
                    vis = self._draw_annotations(frame, tracks, self.detector, state)
                    writer.write(vis)

                processed += 1
                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        csv_path_str: Optional[str] = None
        json_path_str: Optional[str] = None
        if save_logs and states:
            csv_path, json_path = self._save_logs(states, prefix=log_prefix)
            csv_path_str = str(csv_path)
            json_path_str = str(json_path)

        summary = VideoProcessingSummary(
            source=str(parsed_source),
            frames_read=frame_idx,
            frames_processed=processed,
            fps=round(fps, 2),
            resolution=f"{width}x{height}",
            model_loaded=self.detector._model is not None,
            use_bytetrack=use_bytetrack,
            noise_level=self.noise_model.level,
            cumulative_approach_counts=self.tracker.get_cumulative_approach_counts(),
            cumulative_lane_counts=self.tracker.get_cumulative_lane_counts(),
            total_unique_tracked=self.tracker.total_counted,
            latest_state=states[-1].model_dump() if states else None,
            output_video_path=str(final_video_path) if final_video_path else None,
            csv_log_path=csv_path_str,
            json_log_path=json_path_str,
            wall_time_s=round(time.perf_counter() - wall_start, 2),
        )
        return states, summary

    def _save_logs(
        self,
        states: List[StructuredTrafficState],
        prefix: str,
    ) -> tuple[Path, Path]:
        ts = int(time.time())
        csv_path = self.output_dir / f"{prefix}_{ts}.csv"
        json_path = self.output_dir / f"{prefix}_{ts}.json"

        fieldnames = [
            "frame_number", "timestamp_s", "approach", "sumo_edge",
            "vehicle_count", "raw_count", "noisy_count", "cumulative_count",
            "density_veh_per_100m", "density_category", "queue_approx",
            "vehicles_per_lane", "mean_confidence", "lane_counts_json",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for st in states:
                for app, info in st.per_approach.items():
                    writer.writerow({
                        "frame_number": st.frame_number,
                        "timestamp_s": st.timestamp_s,
                        "approach": app,
                        "sumo_edge": info.sumo_edge,
                        "vehicle_count": info.vehicle_count,
                        "raw_count": info.raw_count,
                        "noisy_count": info.noisy_count,
                        "cumulative_count": info.cumulative_count,
                        "density_veh_per_100m": info.density_veh_per_100m,
                        "density_category": info.density_category,
                        "queue_approx": info.queue_approx,
                        "vehicles_per_lane": info.vehicles_per_lane,
                        "mean_confidence": info.mean_confidence,
                        "lane_counts_json": json.dumps(info.lane_counts),
                    })

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "frames_processed": len(states),
                    "records": [s.model_dump() for s in states],
                },
                f,
                indent=2,
            )
        return csv_path, json_path
