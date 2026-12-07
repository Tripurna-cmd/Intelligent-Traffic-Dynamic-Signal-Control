# SignalX — Module M2: Vehicle Detection & Density Estimation

## 1. M2.1 YOLO Vehicle Detection (`vehicle_detector.py`)
- **Framework:** Ultralytics YOLOv8 (`yolov8n.pt`, CPU-safe) + OpenCV (`cv2`).
- **Target COCO Vehicle Classes:** `2: car`, `3: motorcycle`, `5: bus`, `7: truck`.
- **Configurable Parameters:** `conf_threshold` (default `0.4`), `device` (`cpu`/`cuda:0`), approach ROIs (`DEFAULT_ROIS` for `North`, `South`, `East`, `West`), and lane-level ROIs (`DEFAULT_LANE_ROIS` with 2 lanes per approach, or loaded from JSON via `load_rois_from_json()`).
- **Outputs:** Bounding boxes `(x1, y1, x2, y2)`, class ID/label, confidence score, center point, approach/lane assignment, and per-approach `mean_confidence`.

---

## 2. M2.2 Vehicle Tracking, Occlusion Handling & Lane Counting (`vehicle_tracker.py`)
- **`ByteTracker` (Zhang et al., 2022 inspired):**
  - Maintains a 6D constant-velocity motion state `[cx, cy, w, h, vx, vy]` per track.
  - **Stage 1 Association:** Matches high-confidence detections (`conf >= 0.50`) against Kalman-predicted boxes via Hungarian (`scipy.optimize.linear_sum_assignment`) IoU matching.
  - **Stage 2 Association (Occlusion Recovery):** Matches remaining unmatched/occluded tracks against low-confidence detections (`0.15 <= conf < 0.50`) so partially occluded vehicles keep their track ID instead of fragmenting.
  - **Occlusion Coasting:** Unmatched tracks coast along damped predicted trajectories up to `max_missing_frames` (`15` frames) marked `occluded=True` before removal.
  - **Duplicate-Count Prevention:** Tracks unique `track_id` values per approach (`_approach_counted_ids`), per lane (`_lane_counted_ids`), and across configurable directional counting-line segments (`_zone_counted_ids`) so each vehicle is counted once.
- **Ultralytics Native ByteTrack:** `VehicleDetector.detect_and_track_frame()` also supports `model.track(..., tracker="bytetrack.yaml", persist=True)` synchronized via `ByteTracker.update_from_external_tracks()`.

---

## 3. M2.3 Traffic Density Estimation (`density_estimator.py`)
- Computes per-approach (`North`, `South`, `East`, `West`) and per-lane counts, temporal moving-average smoothing (`history_window=5`), stationary queue approximation (`stationary_fraction=0.6`), `vehicles_per_lane`, and `density_veh_per_100m`.
- **Configurable Thresholds (`DEFAULT_THRESHOLDS`):**
  - `LOW`: `0–4` vehicles in approach ROI
  - `MEDIUM`: `5–8` vehicles
  - `HIGH`: `9–14` vehicles
  - `VERY_HIGH`: `> 14` vehicles
- **Methodology & Limitation:** Without camera homography / pixel-to-metre calibration, `density_veh_per_100m` is an uncalibrated ROI-length proxy (`smoothed_count / (approach_length_m / 100.0)`), not physical ground-truth traffic density.

---

## 4. M2.4 Evaluation Pipeline (`evaluator.py`)
- **`DetectionEvaluator`** implements:
  - `Precision`, `Recall`, `F1` at `IoU=0.50`
  - Per-class all-point interpolated `AP`
  - `mAP@0.50` (`map50`) and `mAP@0.50:0.95` (`map50_95`)
  - Counting error (`pred - gt`), `Counting MAE`, and `RMSE`
  - YOLO TXT label loader (`load_yolo_labels`) and dataset availability checker (`inspect_dataset_availability`).
- **Missing Ground-Truth Policy:** When no real annotated benchmark dataset (e.g., UA-DETRAC or annotated traffic footage) is present locally, `DetectionEvaluator` reports `ground_truth_available=False` with expected annotation formats and never fabricates benchmark accuracy numbers.

---

## 5. M2.5 Detection Noise Modelling (`noise_model.py`)
- **`DetectionNoiseModel`** models:
  - Missed detections (`missed_detection_prob`, Bernoulli FN dropout)
  - False detections (`false_detection_rate`, Poisson FP additions)
  - Gaussian counting jitter (`sigma`) and systematic bias (`bias`)
  - Preset severity profiles: `none`, `low`, `medium`, `high`, plus `custom`
- **Defensive Input Sanitization:** Coerces/clamps `None`, `NaN`, `Inf`, negative values, and invalid containers safely so corrupted detection inputs cannot crash downstream modules.

---

## 6. M2.6 Video Processing Pipeline (`video_processor.py`)
- Supports `.mp4`, `.avi`, and webcam index (`0`) via OpenCV `VideoCapture`.
- Executes `YOLO -> ByteTracker -> Lane/Approach Counting -> DensityEstimator -> DetectionNoiseModel -> StructuredTrafficState`.
- Renders annotated output video (ROIs, counting lines, track IDs, occlusion markers, HUD overlay) and exports frame-level CSV and JSON logs.
- Raises clean `FileNotFoundError` / HTTP `404` on invalid or missing video paths.
