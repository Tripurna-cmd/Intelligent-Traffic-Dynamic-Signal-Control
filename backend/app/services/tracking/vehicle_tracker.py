"""
SignalX — Vehicle Tracker (M2 — ByteTrack & Multi-Object Tracking)
==================================================================
Implements:
  1. `ByteTracker` — Two-stage ByteTrack-inspired multi-object tracker (Zhang et al., 2022)
     with constant-velocity Kalman state prediction, Hungarian (`linear_sum_assignment`)
     IoU association, two-stage high/low-confidence matching for occlusion recovery,
     short-term occlusion coasting, and duplicate-prevented lane/approach counting.
  2. `CentroidTracker` — Preserved lightweight IoU tracker for backward compatibility.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class Track:
    """Represents a tracked vehicle across multiple frames."""
    track_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    frames_seen: int = 1
    frames_missing: int = 0
    first_frame: int = 0
    last_frame: int = 0
    counted: bool = False
    occluded: bool = False
    approach: Optional[str] = None
    lane_id: Optional[str] = None
    counted_zones: Set[str] = field(default_factory=set)
    centroid_history: List[Tuple[float, float]] = field(default_factory=list)
    # Kalman state: [cx, cy, w, h, vx, vy]
    state: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def centroid(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Intersection over Union between two axis-aligned bounding boxes (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> bool:
    """Return True if segment p1-p2 intersects segment q1-q2."""
    def ccw(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    d1 = ccw(q1, q2, p1)
    d2 = ccw(q1, q2, p2)
    d3 = ccw(p1, p2, q1)
    d4 = ccw(p1, p2, q2)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    return False


# ---------------------------------------------------------------------------
# ByteTrack Multi-Object Tracker with Occlusion Handling & Lane Counting
# ---------------------------------------------------------------------------
class ByteTracker:
    """
    ByteTrack-style multi-object tracker with two-stage association,
    constant-velocity motion prediction (for occlusion coasting), and
    duplicate-free lane/approach counting.

    Parameters
    ----------
    high_conf_thresh : float
        Threshold separating high-confidence detections (Stage 1) from
        low-confidence detections (Stage 2, used to recover occluded objects).
    low_conf_thresh : float
        Minimum confidence for Stage 2 association.
    iou_threshold : float
        Minimum IoU to accept a match in Stage 1.
    low_iou_threshold : float
        Minimum IoU to accept a match in Stage 2 (slightly relaxed for occlusion).
    max_missing_frames : int
        Maximum consecutive missing frames before an occluded track is purged.
    counting_lines : dict[zone_id -> ((x1, y1), (x2, y2))]
        Optional line segments for directional/lane crossing counts.
    """

    def __init__(
        self,
        high_conf_thresh: float = 0.5,
        low_conf_thresh: float = 0.15,
        iou_threshold: float = 0.30,
        low_iou_threshold: float = 0.20,
        max_missing_frames: int = 15,
        counting_lines: Optional[Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]]] = None,
    ):
        self.high_conf_thresh = high_conf_thresh
        self.low_conf_thresh = low_conf_thresh
        self.iou_threshold = iou_threshold
        self.low_iou_threshold = low_iou_threshold
        self.max_missing_frames = max_missing_frames
        self.counting_lines = counting_lines or {}

        self._next_id: int = 1
        self._tracks: Dict[int, Track] = {}
        self._counted_ids: Set[int] = set()
        self._zone_counted_ids: Dict[str, Set[int]] = {z: set() for z in self.counting_lines}
        self._approach_counted_ids: Dict[str, Set[int]] = {
            "North": set(), "South": set(), "East": set(), "West": set()
        }
        self._lane_counted_ids: Dict[str, Set[int]] = {}
        self.total_counted: int = 0

    @staticmethod
    def _init_state(bbox: Tuple[float, float, float, float]) -> np.ndarray:
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        w = max(1.0, bbox[2] - bbox[0])
        h = max(1.0, bbox[3] - bbox[1])
        return np.array([cx, cy, w, h, 0.0, 0.0], dtype=float)

    @staticmethod
    def _predict_bbox(trk: Track) -> Tuple[float, float, float, float]:
        """Predict next-frame bbox using constant-velocity state with damping."""
        if trk.state is None:
            return trk.bbox_xyxy
        cx, cy, w, h, vx, vy = trk.state
        # Gentle velocity damping during occlusion coasting
        damping = 0.85 if trk.frames_missing > 0 else 1.0
        pred_cx = cx + vx * damping
        pred_cy = cy + vy * damping
        return (
            pred_cx - w / 2.0,
            pred_cy - h / 2.0,
            pred_cx + w / 2.0,
            pred_cy + h / 2.0,
        )

    @staticmethod
    def _update_track_with_det(
        trk: Track,
        det: Tuple,
        frame_index: int,
        approach: Optional[str] = None,
        lane_id: Optional[str] = None,
    ) -> None:
        cls_id, cls_name, conf, bbox = det
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        w = max(1.0, bbox[2] - bbox[0])
        h = max(1.0, bbox[3] - bbox[1])

        if trk.state is not None:
            dt = max(1, frame_index - trk.last_frame)
            inst_vx = (cx - trk.state[0]) / dt
            inst_vy = (cy - trk.state[1]) / dt
            # Exponential moving average for smooth velocity under jitter
            vx = 0.6 * inst_vx + 0.4 * trk.state[4]
            vy = 0.6 * inst_vy + 0.4 * trk.state[5]
            trk.state = np.array([cx, cy, w, h, vx, vy], dtype=float)
        else:
            trk.state = ByteTracker._init_state(bbox)

        trk.bbox_xyxy = bbox
        trk.class_id = cls_id
        trk.class_name = cls_name
        trk.confidence = conf
        trk.frames_seen += 1
        trk.frames_missing = 0
        trk.occluded = False
        trk.last_frame = frame_index
        if approach is not None:
            trk.approach = approach
        if lane_id is not None:
            trk.lane_id = lane_id
        trk.centroid_history.append((cx, cy))
        if len(trk.centroid_history) > 60:
            trk.centroid_history.pop(0)

    @staticmethod
    def _hungarian_match(
        track_list: List[Track],
        det_list: List[Tuple],
        predicted_boxes: Dict[int, Tuple[float, float, float, float]],
        min_iou: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Optimal bipartite matching via Hungarian algorithm on (1 - IoU) cost."""
        if not track_list or not det_list:
            return [], list(range(len(track_list))), list(range(len(det_list)))

        cost = np.ones((len(track_list), len(det_list)), dtype=float)
        for ti, trk in enumerate(track_list):
            pbox = predicted_boxes[trk.track_id]
            for di, det in enumerate(det_list):
                cost[ti, di] = 1.0 - _iou(pbox, det[3])

        row_ind, col_ind = linear_sum_assignment(cost)
        matches: List[Tuple[int, int]] = []
        matched_t: Set[int] = set()
        matched_d: Set[int] = set()
        for r, c in zip(row_ind, col_ind):
            iou_val = 1.0 - cost[r, c]
            if iou_val >= min_iou:
                matches.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_t = [i for i in range(len(track_list)) if i not in matched_t]
        unmatched_d = [i for i in range(len(det_list)) if i not in matched_d]
        return matches, unmatched_t, unmatched_d

    def update(
        self,
        detections: List[Tuple],
        frame_index: int,
        det_metadata: Optional[List[Tuple[Optional[str], Optional[str]]]] = None,
    ) -> List[Track]:
        """
        Update tracker with detections for the current frame.

        Parameters
        ----------
        detections : list of (class_id, class_name, confidence, bbox_xyxy)
        frame_index : int
        det_metadata : optional list of (approach, lane_id) matching detections
        """
        # Filter valid detections above low_conf_thresh
        high_dets: List[Tuple[int, Tuple]] = []
        low_dets: List[Tuple[int, Tuple]] = []
        for idx, det in enumerate(detections):
            conf = float(det[2])
            if conf >= self.high_conf_thresh:
                high_dets.append((idx, det))
            elif conf >= self.low_conf_thresh:
                low_dets.append((idx, det))

        all_tracks = list(self._tracks.values())
        predicted_boxes = {trk.track_id: self._predict_bbox(trk) for trk in all_tracks}

        # Stage 1: Match existing tracks with high-confidence detections
        matches1, unm_t_idx, unm_high_idx = self._hungarian_match(
            all_tracks,
            [d for _, d in high_dets],
            predicted_boxes,
            self.iou_threshold,
        )
        matched_track_ids: Set[int] = set()
        for ti, hi in matches1:
            trk = all_tracks[ti]
            orig_idx, det = high_dets[hi]
            app, lane = det_metadata[orig_idx] if det_metadata and orig_idx < len(det_metadata) else (None, None)
            self._update_track_with_det(trk, det, frame_index, app, lane)
            matched_track_ids.add(trk.track_id)

        # Stage 2 (ByteTrack occlusion recovery): match remaining tracks with low-conf detections
        rem_tracks = [all_tracks[ti] for ti in unm_t_idx]
        matches2, unm_t2_idx, _ = self._hungarian_match(
            rem_tracks,
            [d for _, d in low_dets],
            predicted_boxes,
            self.low_iou_threshold,
        )
        for rti, li in matches2:
            trk = rem_tracks[rti]
            orig_idx, det = low_dets[li]
            app, lane = det_metadata[orig_idx] if det_metadata and orig_idx < len(det_metadata) else (None, None)
            self._update_track_with_det(trk, det, frame_index, app, lane)
            matched_track_ids.add(trk.track_id)

        # Coast unmatched tracks (occlusion handling) & purge expired tracks
        dead_ids: List[int] = []
        for rti in unm_t2_idx:
            trk = rem_tracks[rti]
            trk.frames_missing += 1
            trk.occluded = True
            # Advance predicted bbox during occlusion coasting
            trk.bbox_xyxy = predicted_boxes[trk.track_id]
            if trk.state is not None:
                cx = (trk.bbox_xyxy[0] + trk.bbox_xyxy[2]) / 2.0
                cy = (trk.bbox_xyxy[1] + trk.bbox_xyxy[3]) / 2.0
                trk.state[0] = cx
                trk.state[1] = cy
            if trk.frames_missing > self.max_missing_frames:
                dead_ids.append(trk.track_id)

        for tid in dead_ids:
            del self._tracks[tid]

        # Spawn new tracks only from unmatched high-confidence detections
        for hi in unm_high_idx:
            orig_idx, det = high_dets[hi]
            cls_id, cls_name, conf, bbox = det
            app, lane = det_metadata[orig_idx] if det_metadata and orig_idx < len(det_metadata) else (None, None)
            tid = self._next_id
            self._next_id += 1
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            new_trk = Track(
                track_id=tid,
                bbox_xyxy=bbox,
                class_id=cls_id,
                class_name=cls_name,
                confidence=conf,
                first_frame=frame_index,
                last_frame=frame_index,
                approach=app,
                lane_id=lane,
                centroid_history=[(cx, cy)],
                state=self._init_state(bbox),
            )
            self._tracks[tid] = new_trk

        self._update_counts()
        return list(self._tracks.values())

    def update_from_external_tracks(
        self,
        external_tracks: List[Tuple[int, int, str, float, Tuple[float, float, float, float], Optional[str], Optional[str]]],
        frame_index: int,
    ) -> List[Track]:
        """
        Synchronise counts & history from Ultralytics built-in ByteTrack results.
        Each item: (track_id, class_id, class_name, conf, bbox_xyxy, approach, lane_id)
        """
        seen_ids: Set[int] = set()
        for tid, cls_id, cls_name, conf, bbox, app, lane in external_tracks:
            seen_ids.add(tid)
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            if tid in self._tracks:
                trk = self._tracks[tid]
                trk.bbox_xyxy = bbox
                trk.class_id = cls_id
                trk.class_name = cls_name
                trk.confidence = conf
                trk.frames_seen += 1
                trk.frames_missing = 0
                trk.occluded = False
                trk.last_frame = frame_index
                if app is not None:
                    trk.approach = app
                if lane is not None:
                    trk.lane_id = lane
                trk.centroid_history.append((cx, cy))
                if len(trk.centroid_history) > 60:
                    trk.centroid_history.pop(0)
            else:
                self._tracks[tid] = Track(
                    track_id=tid,
                    bbox_xyxy=bbox,
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    first_frame=frame_index,
                    last_frame=frame_index,
                    approach=app,
                    lane_id=lane,
                    centroid_history=[(cx, cy)],
                )

        # Coast unseen tracks
        dead_ids: List[int] = []
        for tid, trk in self._tracks.items():
            if tid not in seen_ids:
                trk.frames_missing += 1
                trk.occluded = True
                if trk.frames_missing > self.max_missing_frames:
                    dead_ids.append(tid)
        for tid in dead_ids:
            del self._tracks[tid]

        self._update_counts()
        return list(self._tracks.values())

    def _update_counts(self) -> None:
        """Update duplicate-free cumulative counts per approach, lane, and counting line."""
        for trk in self._tracks.values():
            if trk.occluded:
                continue

            # Record unique entry into approach / lane
            if trk.approach and trk.frames_seen >= 2:
                app_set = self._approach_counted_ids.setdefault(trk.approach, set())
                if trk.track_id not in app_set:
                    app_set.add(trk.track_id)
                if trk.track_id not in self._counted_ids:
                    self._counted_ids.add(trk.track_id)
                    self.total_counted += 1
                    trk.counted = True

            if trk.lane_id and trk.frames_seen >= 2:
                lane_set = self._lane_counted_ids.setdefault(trk.lane_id, set())
                lane_set.add(trk.track_id)

            # Counting-line intersection checks (if configured)
            if self.counting_lines and len(trk.centroid_history) >= 2:
                p1 = trk.centroid_history[-2]
                p2 = trk.centroid_history[-1]
                for zone_id, (q1, q2) in self.counting_lines.items():
                    zset = self._zone_counted_ids.setdefault(zone_id, set())
                    if trk.track_id not in zset and _segments_intersect(p1, p2, q1, q2):
                        zset.add(trk.track_id)
                        trk.counted_zones.add(zone_id)
                        if trk.track_id not in self._counted_ids:
                            self._counted_ids.add(trk.track_id)
                            self.total_counted += 1
                            trk.counted = True

    def get_cumulative_approach_counts(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self._approach_counted_ids.items()}

    def get_cumulative_lane_counts(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self._lane_counted_ids.items()}

    def get_zone_counts(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self._zone_counted_ids.items()}

    def get_active_tracks(self, include_occluded: bool = True) -> List[Track]:
        if include_occluded:
            return list(self._tracks.values())
        return [t for t in self._tracks.values() if not t.occluded]

    def get_active_count(self) -> int:
        return len(self._tracks)

    def reset(self) -> None:
        self._tracks.clear()
        self._counted_ids.clear()
        for v in self._zone_counted_ids.values():
            v.clear()
        for v in self._approach_counted_ids.values():
            v.clear()
        self._lane_counted_ids.clear()
        self.total_counted = 0
        self._next_id = 1

    def get_status(self) -> dict:
        return {
            "tracker_type": "ByteTracker",
            "active_tracks": len(self._tracks),
            "occluded_tracks": sum(1 for t in self._tracks.values() if t.occluded),
            "total_counted": self.total_counted,
            "cumulative_by_approach": self.get_cumulative_approach_counts(),
            "cumulative_by_lane": self.get_cumulative_lane_counts(),
            "next_id": self._next_id,
            "high_conf_thresh": self.high_conf_thresh,
            "low_conf_thresh": self.low_conf_thresh,
            "iou_threshold": self.iou_threshold,
            "max_missing_frames": self.max_missing_frames,
        }


# ---------------------------------------------------------------------------
# Centroid Tracker (preserved for backward compatibility)
# ---------------------------------------------------------------------------
class CentroidTracker:
    """Lightweight IoU-based multi-object tracker."""

    def __init__(
        self,
        max_missing_frames: int = 10,
        iou_threshold: float = 0.35,
        counting_line_y: Optional[float] = None,
    ):
        self.max_missing_frames = max_missing_frames
        self.iou_threshold = iou_threshold
        self.counting_line_y = counting_line_y

        self._next_id: int = 1
        self._tracks: Dict[int, Track] = {}
        self._counted_ids: set = set()
        self.total_counted: int = 0

    def update(
        self,
        detections: List[Tuple],
        frame_index: int,
    ) -> List[Track]:
        track_ids = list(self._tracks.keys())
        matched_track_ids: set = set()
        matched_det_indices: set = set()

        if track_ids and detections:
            iou_matrix = np.zeros((len(track_ids), len(detections)), dtype=float)
            for ti, tid in enumerate(track_ids):
                for di, det in enumerate(detections):
                    iou_matrix[ti, di] = _iou(self._tracks[tid].bbox_xyxy, det[3])

            flat_sorted = sorted(
                [
                    (iou_matrix[ti, di], ti, di)
                    for ti in range(len(track_ids))
                    for di in range(len(detections))
                ],
                reverse=True,
            )
            for iou_val, ti, di in flat_sorted:
                if iou_val < self.iou_threshold:
                    break
                if ti in matched_track_ids or di in matched_det_indices:
                    continue
                matched_track_ids.add(ti)
                matched_det_indices.add(di)
                tid = track_ids[ti]
                cls_id, cls_name, conf, bbox = detections[di]
                trk = self._tracks[tid]
                trk.bbox_xyxy = bbox
                trk.class_id = cls_id
                trk.class_name = cls_name
                trk.confidence = conf
                trk.frames_seen += 1
                trk.frames_missing = 0
                trk.last_frame = frame_index
                trk.centroid_history.append(trk.centroid)

        for di, det in enumerate(detections):
            if di in matched_det_indices:
                continue
            cls_id, cls_name, conf, bbox = det
            new_trk = Track(
                track_id=self._next_id,
                bbox_xyxy=bbox,
                class_id=cls_id,
                class_name=cls_name,
                confidence=conf,
                first_frame=frame_index,
                last_frame=frame_index,
                centroid_history=[((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)],
            )
            self._tracks[self._next_id] = new_trk
            self._next_id += 1

        dead_ids = []
        for ti, tid in enumerate(track_ids):
            if ti not in matched_track_ids:
                self._tracks[tid].frames_missing += 1
                if self._tracks[tid].frames_missing > self.max_missing_frames:
                    dead_ids.append(tid)

        for tid in dead_ids:
            del self._tracks[tid]

        if self.counting_line_y is not None:
            self._check_counting_line()

        return list(self._tracks.values())

    def _check_counting_line(self) -> None:
        for trk in self._tracks.values():
            if trk.counted or len(trk.centroid_history) < 2:
                continue
            prev_y = trk.centroid_history[-2][1]
            curr_y = trk.centroid_history[-1][1]
            line_y = self.counting_line_y
            if prev_y < line_y <= curr_y or prev_y > line_y >= curr_y:
                trk.counted = True
                self.total_counted += 1
                self._counted_ids.add(trk.track_id)

    def get_active_tracks(self) -> List[Track]:
        return list(self._tracks.values())

    def get_active_count(self) -> int:
        return len(self._tracks)

    def reset(self) -> None:
        self._tracks.clear()
        self._counted_ids.clear()
        self.total_counted = 0
        self._next_id = 1

    def get_status(self) -> dict:
        return {
            "tracker_type": "CentroidTracker",
            "active_tracks": len(self._tracks),
            "total_counted": self.total_counted,
            "next_id": self._next_id,
            "max_missing_frames": self.max_missing_frames,
            "iou_threshold": self.iou_threshold,
            "counting_line_y": self.counting_line_y,
        }
