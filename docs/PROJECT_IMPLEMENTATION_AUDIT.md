# SignalX — Project Implementation Audit

**Audit Date:** 2026-12-07  
**Workspace:** `C:\Users\ADMIN\Desktop\SignalX`  
**Git Branch:** `main` (local backup ref: `backup-github-main`)  
**Git Remote:** `https://github.com/Tripurna-cmd/Intelligent-Traffic-Dynamic-Signal-Control.git`  

---

## 1. Environment & Dependency Inventory

| Component | Status | Details |
|-----------|--------|---------|
| **Python (`./venv`)** | Installed | Python `3.11.9` at `C:\Users\ADMIN\Desktop\SignalX\venv\Scripts\python.exe` |
| **SUMO** | Installed | Eclipse SUMO `1.28.0` (`C:\Program Files (x86)\SUMO\bin\sumo.exe`, `sumo-gui.exe`, `netconvert.exe`), `SUMO_HOME=C:\Program Files (x86)\SUMO\` |
| **TraCI / sumolib** | Available | Available via `%SUMO_HOME%\tools` and `sumolib==1.28.0`, `traci==1.28.0` |
| **FastAPI / Uvicorn** | Installed | `fastapi==0.162.0`, `uvicorn==0.54.0`, `pydantic==2.14.2` |
| **Computer Vision** | Installed | `ultralytics==8.4.203`, `opencv-python==5.0.0.93`, `torch==2.15.0`, `torchvision==0.29.2` |
| **Scientific / Eval** | Installed | `numpy==2.4.6`, `pandas==3.1.1`, `scipy==1.17.1`, `matplotlib==3.11.2`, `PyYAML==6.0.3` |
| **YOLO Model Weights** | Missing locally | `models/detection/yolov8n.pt` not present locally; offline download fails without network access |
| **Traffic Video / GT** | Missing locally | `data/videos/` is empty; no benchmark dataset (e.g., UA-DETRAC) present locally |

---

## 2. Existing Architecture & File Inventory

### 2.1 Git Repository State (Pre-Audit)
- `HEAD` (`99c807e5`) only contains uploaded reference papers (`Intelligent Dynamic Signal Control System.pdf`, `_basepaper.docx`, `reference1..4.pdf`).
- Working tree has staged additions for `backend/`, `data/scenarios/`, `docs/notes/week1_reading_notes.md`, `evaluation/`, `requirements.txt`, `run_simulation.py`, **plus** staged `venv/` and `__pycache__/` binaries (which must be unstaged and gitignored before pushing).
- Unstaged/untracked local work includes:
  - 16-character signal phase updates in `controllers/*.py` and `data/scenarios/intersection/network/four_arm.tll.xml`
  - `backend/app/api/routes/bridge.py`, `backend/app/services/bridge/detection_bridge.py`
  - `backend/app/services/density/density_estimator.py`
  - `backend/app/services/tracking/vehicle_tracker.py`
  - `backend/tests/test_m0_m3.py`
  - Duplicate `simulation/` directory and temporary `intersection.net.xml`, `network_check.*` files.

### 2.2 Working Components
1. **FastAPI Backend (`backend/app/main.py`)**:
   - Mounts `/api/signals`, `/api/simulation`, `/api/detection`, `/api/metrics`, `/api/bridge`.
   - Provides `/` and `/health` endpoints.
2. **SUMO Network & Scenarios (`data/scenarios/`)**:
   - Four-arm intersection (`N`, `S`, `E`, `W`, centre `C`, 200 m arms, 2 lanes/direction, 13.89 m/s).
   - Three demand route files (`off_peak.rou.xml`, `peak.rou.xml`, `asymmetric.rou.xml`) and `.sumocfg` files with `seed=42`, `duration=3600`.
3. **Controllers (`backend/app/services/controllers/`)**:
   - `FixedTimeController`: 6-phase 94s cycle (`NS_GREEN=42s`, `NS_YELLOW=3s`, `ALL_RED=2s`, `EW_GREEN=42s`, `EW_YELLOW=3s`, `ALL_RED=2s`).
   - `ActuatedController`: min/max green, yellow, all-red transitions.
   - `MaxPressureController`: upstream halting queue minus downstream occupancy pressure calculation with `min_green` and `control_interval`.
4. **Simulation Runner & Logger (`backend/app/services/simulation/`)**:
   - `SimulationRunner` executes SUMO via TraCI (`sumo` or `sumo-gui`), falls back to stub when TraCI unavailable.
   - `MetricLogger` exports JSON and CSV to `evaluation/logs/`.
   - `run_simulation.py` and `evaluation/compare_baselines.py` provide CLI execution.
5. **Detection, Tracking, Density & Bridge (`backend/app/services/`)**:
   - `VehicleDetector` (`detection/vehicle_detector.py`): YOLOv8n wrapper, COCO class filtering `{2, 3, 5, 7}`, 4-quadrant `DEFAULT_ROIS`.
   - `CentroidTracker` (`tracking/vehicle_tracker.py`): IoU matching and single `counting_line_y`.
   - `DensityEstimator` (`density/density_estimator.py`): smoothing window, `LOW`/`MEDIUM`/`HIGH`/`VERY_HIGH` categories, vehicles/100m & vehicles/lane.
   - `DetectionSimulationBridge` (`bridge/detection_bridge.py`): manual/simulation/video loops, `DetectionNoiseModel`, last-value-hold, CSV/JSON logging.

---

## 3. Incomplete Components, Missing Requirements & Existing Bugs

### 3.1 Existing Bugs
1. **`four_arm.net.xml` out of sync with `four_arm.tll.xml`**:
   - `data/scenarios/intersection/network/four_arm.net.xml` was previously generated with `--type-files four_arm.tll.xml` instead of `--tllogic-files`, resulting in a 4-phase `programID="0"` missing the 2-second All-Red clearance phases.
2. **Conflicting Left-Turn Signal Priorities (`G` vs `g`)**:
   - `four_arm.tll.xml` and all three controllers use `"GGGGrrrrGGGGrrrr"` / `"rrrrGGGGrrrrGGGG"`, giving uppercase `'G'` (priority) to left-turn links (`index 3, 7, 11, 15`) simultaneously with opposing through movements (`index 9-10, 13-14, 1-2, 5-6`).
   - Running SUMO produces emergency braking warnings (`Warning: Vehicle ... performs emergency braking on lane ':C_9_0'`). Left-turn movements under two-phase permissive operation must use lowercase `'g'` (`"GGGgrrrrGGGgrrrr"`, `"rrrrGGGgrrrrGGGg"`) so left-turners yield to opposing through traffic, and conflicting `'G'` movements never run simultaneously.
3. **`FixedTimeController._decode_state` Index Bug**:
   - Still indexes 8-char positions (`state[0], state[2], state[4], state[6]`) instead of 16-char positions (`0, 8, 4, 12` for N, S, E, W), causing West to report East's state.
4. **Failing Unit Test in `backend/tests/test_m0_m3.py` (Line 244)**:
   - `TestM1MetricLogger.test_logger_records_and_saves` accesses `logger.records[0]["step"]`, raising `TypeError: 'MetricRecord' object is not subscriptable`.
5. **Ultralytics Settings Permission Error**:
   - Importing `ultralytics` in sandboxed/restricted environments attempts to write `C:\Users\ADMIN\AppData\Roaming\Ultralytics\settings.json`, logging `[Errno 13] Permission denied`. Setting `YOLO_CONFIG_DIR` inside the project avoids this.
6. **Git Index Contamination**:
   - `venv/` and `__pycache__/` are currently staged in Git index, and `.gitignore` does not exclude `venv/`, `*.pt`, `*.mp4`, `*.avi`, `data/results/`, `data/scenarios/generated/`, or `evaluation/logs/`.

### 3.2 Missing / Incomplete M1 Requirements
1. **Actuated Controller Gap-Out Logic**:
   - Currently checks `traci.edge.getLastStepVehicleNumber(edge) == 0` over the entire 190 m edge without a `passage_time` gap timer or stop-bar detection zone, causing it to stay at `max_green` whenever any vehicle is anywhere on the edge.
2. **Max-Pressure Controller Safety Max-Green & Lane/Movement Granularity**:
   - Lacks a `max_green` phase-starvation safety limit; pressure evaluation can also incorporate lane-level/movement details and track green duration.
3. **TraCI Metrics & Logging Gaps (M1.4)**:
   - `MetricLogger` / `StepMetrics` currently lack:
     - Per-approach total vehicle count (`count_north`, `count_south`, `count_east`, `count_west`)
     - Travel time metric (`mean_travel_time_s` for arrived vehicles)
     - Current signal phase index/name (`current_phase`, `phase_name`)
     - Green duration (`green_duration_s`)
4. **Scenario Execution & Baseline Comparison**:
   - `evaluation/baseline_comparison.json` has not been generated with real SUMO runs across all 3 scenarios × 3 controllers.

### 3.3 Missing / Incomplete M2 Requirements
1. **ByteTrack & Occlusion Handling (M2.2)**:
   - No ByteTrack integration (`ultralytics` ByteTrack or two-stage Kalman + Hungarian high/low-confidence association) and no short-term occlusion coasting/recovery.
2. **Lane-Wise Counting & Duplicate Prevention (M2.2)**:
   - `VehicleDetector` only has 4 approach boxes, no per-lane ROIs or per-lane/per-approach directional counting lines with unique tracked IDs.
3. **Evaluation Pipeline (M2.3 / M2.4)**:
   - No implementation of Precision, Recall, mAP@0.5, mAP@0.5:0.95, Counting Error, or Counting MAE.
4. **Comprehensive Detection Noise Model (M2.5)**:
   - Only Gaussian count noise exists; missing missed-detection (FN) dropout, false-detection (FP) injection, and preset noise levels (`none`, `low`, `medium`, `high`) at detection/count levels.
5. **Video Processing Pipeline (M2.6)**:
   - No end-to-end MP4/AVI/webcam processor with annotated video rendering, tracking, lane counting, density estimation, and CSV/JSON export.
6. **Backend API & Frontend Gaps**:
   - Missing endpoints: `POST /api/simulation/start`, `POST /api/simulation/stop`, `GET /api/simulation/metrics`, `POST /api/detection/video`, `GET /api/detection/results`, `GET /api/density/current`.
   - `frontend/` directory is empty.

---

## 4. Reuse vs Modification Plan

### Files to Reuse (Preserving Existing Architecture)
- `data/scenarios/intersection/network/four_arm.nod.xml`, `four_arm.edg.xml`
- `data/scenarios/intersection/configuration/*.sumocfg`
- `data/scenarios/demand/*.rou.xml`
- `backend/app/main.py`, `backend/app/api/routes/*.py`
- `backend/app/services/simulation/runner.py`, `metric_logger.py`
- `backend/app/services/controllers/{fixed_time,actuated,max_pressure}.py`
- `backend/app/services/detection/vehicle_detector.py`
- `backend/app/services/tracking/vehicle_tracker.py`
- `backend/app/services/density/density_estimator.py`
- `backend/app/services/bridge/detection_bridge.py`
- `run_simulation.py`, `evaluation/compare_baselines.py`

### Proposed Implementation Sequence
1. **Fix Git hygiene & `.gitignore`** (unstage `venv/`, `__pycache__/`; protect all working-tree changes).
2. **Complete & Verify M1**:
   - Fix `four_arm.tll.xml` left-turn `'g'` states and rebuild `four_arm.net.xml` with `build_network.py`.
   - Fix `FixedTimeController._decode_state`; upgrade `ActuatedController` (stop-bar zone + passage gap timer) and `MaxPressureController` (movement pressure + `max_green` safety bound).
   - Expand `StepMetrics`, `SimulationRunner`, and `MetricLogger` with per-approach vehicle counts, travel time, phase name, and green duration.
   - Run all 3 scenarios × 3 controllers in real SUMO and save `evaluation/baseline_comparison.json` + CSVs.
3. **Complete & Verify M2**:
   - Acquire `yolov8n.pt` locally (into gitignored `models/detection/`) and configure `YOLO_CONFIG_DIR`.
   - Upgrade `vehicle_tracker.py` with `ByteTracker` (Kalman filter + Hungarian two-stage high/low-confidence matching + occlusion handling + per-lane/approach crossing counting) while keeping `CentroidTracker` backward compatible.
   - Upgrade `vehicle_detector.py` with configurable lane-level ROIs (`LaneROI`) and `YOLO_CONFIG_DIR`.
   - Upgrade `density_estimator.py` with per-lane counts, queue approximation, and documented physical density notes.
   - Create `backend/app/services/detection/noise_model.py` (or enhance `DetectionNoiseModel`) with missed detections, false detections, counting noise, and defensive validation.
   - Create `backend/app/services/detection/video_processor.py` for MP4/AVI/webcam processing, visualization, and CSV/JSON export.
   - Create `backend/app/services/detection/evaluator.py` for Precision, Recall, mAP50, mAP50-95, Counting Error, and Counting MAE.
4. **Integrate M1 & M2**:
   - Define `backend/app/schemas/traffic_state.py` (`StructuredTrafficState`).
   - Update `DetectionSimulationBridge` to connect `VideoProcessor` / `VehicleDetector` / `ByteTracker` / `DensityEstimator` / `DetectionNoiseModel` -> `StructuredTrafficState` -> SUMO/TraCI controllers.
5. **Backend API & Lightweight Frontend**:
   - Add missing FastAPI endpoints (`start`, `stop`, `metrics`, `video`, `results`, `density/current`) with Pydantic validation.
   - Build lightweight static dashboard in `frontend/` served at `/dashboard` (preserving `/` JSON API).
6. **Testing, Documentation & GitHub Push**:
   - Fix `test_m0_m3.py`, expand automated tests, run all M1/M2/integration checks, generate synthetic test video if no real video is present, write all required docs, and commit & push cleanly to `main`.
