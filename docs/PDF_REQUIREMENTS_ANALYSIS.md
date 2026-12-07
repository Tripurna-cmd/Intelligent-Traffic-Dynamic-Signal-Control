# SignalX — PDF Requirements Analysis & Traceability

**Source Document:** Uploaded Weekly Plan PDF (`[AIML-C09] Week 2 of 12: M1 (contd.), M2 (new) | Report 2 due 15 Dec | 10 weeks left | Major Project weekly plan`, Dr. M. Pardhasaradhi, Mon, Nov 9, 2026) and Official Implementation Schedule for M1 & M2.  
**Team:** AIML-C09 (Rettedi Tripurna, Shaik Chinna Khasim, Sanapala Jaswanth, Vanga Raghurami Reddy) — Guide: Mr. A. Janardhana Rao (VVIT, AIML).

---

## 1. Extracted Requirements from Uploaded PDF

### 1.1 Module M1 — Simulation Environment & Baselines (Weeks 1–3)
- **PDF Deliverable:** `Simulation + 3 baselines + metric harness`
- **PDF General Resources (M0 Foundations):**
  - Wei et al., *A Survey on Traffic Signal Control Methods* (`https://arxiv.org/abs/1904.08117`)
  - Wei et al., *Recent Advances in RL for Traffic Signal Control* (SIGKDD Explorations)
  - SUMO documentation (`https://sumo.dlr.de/docs/`)
  - TraCI programmatic control (`https://sumo.dlr.de/docs/TraCI.html`)
- **Detailed Submodules (Official Schedule M1.1–M1.5):**
  - **M1.1 Four-Approach SUMO Intersection:** North/South/East/West approaches, valid roads/lanes/junctions/routes, traffic-light-controlled junction `C`, validated non-conflicting movements, green/yellow/all-red clearance, min/max green times.
  - **M1.2 Three Reproducible Traffic Demand Scenarios:** `OFF-PEAK` (low balanced), `PEAK` (high volume & queues), `ASYMMETRIC` (uneven directional congestion) with vehicle types, routes, volumes, departure times, 3600s duration, seed=42, documented synthetic assumptions.
  - **M1.3 Three Independent Baseline Controllers:** Fixed-Time (predetermined cycle), Actuated (presence/queue gap-out with min/max green), Max-Pressure (upstream queue minus downstream occupancy with compatibility & safety timing constraints).
  - **M1.4 TraCI Metrics & Logging:** Total vehicle count, per-approach vehicle count, queue length, mean waiting time, vehicle throughput, travel time (where feasible), current signal phase, green duration, simulation time, CSV export with consistent units.
  - **M1.5 Simulation Execution & Validation:** Headless (`sumo`) and GUI (`sumo-gui`) modes; validation of network/routes/insertion/transitions/TraCI/metrics; execute all 3 scenarios × 3 controllers and save actual results.

### 1.2 Module M2 — Vehicle Detection & Density Estimation (Weeks 2–5)
- **PDF Sub-modules:**
  - `2.1` **YOLO vehicle detection per approach (fine-tune if needed)**
  - `2.2` **Counting / density per lane; handle occlusion**
  - `2.3` **Evaluate on real/benchmark traffic video (mAP, count error)**
  - `2.4` **Model detection noise to feed the controller**
- **PDF Key Tools / Techniques:** `Ultralytics YOLO`, `OpenCV`, `ByteTrack`
- **PDF Math to Present (Review II):** `mAP`, `counting MAE`
- **PDF Deliverable / Checkpoint:** `Detector + density estimator + accuracy`
- **PDF Resource Links:**
  - `M2.1`: Ultralytics detection + tracking (`https://docs.ultralytics.com/modes/track/`) — count vehicles per lane
  - `M2.2`: UA-DETRAC dataset (`https://detrac-db.rit.albany.edu`) — benchmark traffic video
  - `M2.3`: ByteTrack (`https://github.com/FoundationVision/ByteTrack`) — stable per-vehicle counting
  - `M2.4`: OpenCV (`https://docs.opencv.org/4.x/`) — video processing, counting lines
- **Detailed Submodules (Official Schedule M2.1–M2.6):**
  - **M2.1 YOLO Vehicle Detection:** Cars, motorcycles, buses, trucks; video frames, bounding boxes, class labels, confidence scores, configurable threshold, runnable pretrained model (`yolov8n`).
  - **M2.2 Vehicle Tracking & Counting:** ByteTrack / multi-object tracking, unique IDs, duplicate-count prevention, lane-wise and approach-wise (N/S/E/W) counting, cumulative counts, configurable ROI/lane coordinates, occlusion handling.
  - **M2.3 Traffic Density Estimation:** Separate N/S/E/W vehicle count, lane-wise count, density estimate, queue approximation, configurable thresholds (`LOW`, `MEDIUM`, `HIGH`, `VERY_HIGH`), documented estimation methodology.
  - **M2.4 Detection Evaluation:** Precision, Recall, mAP50, mAP50-95, vehicle counting error, counting MAE; explicit handling when ground truth is missing without fabricating numbers.
  - **M2.5 Detection Noise:** Missed detections, false detections, counting errors, configurable noise levels, defensive handling of invalid detection data.
  - **M2.6 Video Processing:** Support MP4, AVI, and webcam; video loading, frame processing, detection, tracking, counting, density, visualization, CSV/JSON logging, graceful error handling.

### 1.3 Cross-Module & Application Requirements
- **M1–M2 Integration:** `YOLO Detection -> Vehicle Tracking -> Lane-wise Counting -> Traffic Density Estimation -> Structured Traffic State -> SUMO/TraCI Integration` with approach IDs, counts, density, timestamps, frame numbers, confidence, optional noise.
- **Backend & Frontend:** Preserve FastAPI architecture; expose simulation, detection, density, and health endpoints with validation; lightweight dashboard displaying 4-way intersection, counts, density, signal phase, simulation/detection status, and metrics.

---

## 2. Requirement Traceability Table

| PDF Requirement | Existing Status | Implementation Needed | File / Module | Verification |
|---|---|---|---|---|
| **M1.1** 4-approach SUMO intersection (`N, S, E, W`, junction `C`, valid movements, no conflicting greens) | Partial (all-red missing in `.net.xml`; left-turn `'G'` conflicts with opposing through) | Fix left-turn permissive `'g'` in `four_arm.tll.xml`, rebuild `four_arm.net.xml` via `build_network.py`, verify with `netconvert`/SUMO | `data/scenarios/intersection/network/four_arm.tll.xml`, `four_arm.net.xml`, `build_network.py` | `netconvert` validation + SUMO run with 0 emergency braking/conflict errors |
| **M1.2** 3 reproducible scenarios (`off_peak`, `peak`, `asymmetric`, seed=42, 3600s) | Implemented | Verify routes, document synthetic assumptions, test all 3 in SUMO | `data/scenarios/demand/*.rou.xml`, `data/scenarios/intersection/configuration/*.sumocfg` | SUMO execution & vehicle insertion counts per approach |
| **M1.3** Fixed-Time baseline controller | Partial (`_decode_state` index bug on 16-char string) | Update state strings to permissive `'g'`, fix `_decode_state` for 16-char states | `backend/app/services/controllers/fixed_time.py` | Unit tests + SUMO 3600s runs |
| **M1.3** Actuated baseline controller (presence/queue extension, min/max green) | Partial (checks whole 190 m edge, no gap-out passage timer) | Add stop-bar detection zone, `passage_time` gap-out timer, permissive `'g'` states, clean stub mode | `backend/app/services/controllers/actuated.py` | Unit tests + SUMO 3600s runs |
| **M1.3** Max-Pressure baseline controller (upstream queue - downstream occupancy, safety bounds) | Partial (no `max_green` anti-starvation bound) | Add `max_green` safety constraint, permissive `'g'` states, movement pressure tracking | `backend/app/services/controllers/max_pressure.py` | Unit tests + SUMO 3600s runs |
| **M1.4** TraCI metrics & CSV logging (counts/approach, queue, wait, throughput, travel time, phase, green dur, sim time) | Partial (missing per-approach counts, travel time, phase name, green duration) | Extend `StepMetrics`, `SimulationRunner`, `MetricLogger` with all 9 fields & documented CSV units | `backend/app/services/simulation/runner.py`, `metric_logger.py` | CSV/JSON schema checks + real SUMO run logs |
| **M1.5** Simulation runner (GUI + headless) & 3×3 benchmark run | Partial (stub comparison only) | Support seed/GUI options, run full 3 scenarios × 3 controllers in SUMO, save results | `run_simulation.py`, `evaluation/compare_baselines.py` | `evaluation/baseline_comparison.json` + 9 CSV/JSON logs |
| **M2.1** YOLO vehicle detection (car, motorcycle, bus, truck, conf threshold) | Partial (`yolov8n.pt` missing offline, settings permission warning) | Configure `YOLO_CONFIG_DIR`, acquire `yolov8n.pt`, verify inference on real/test images & frames | `backend/app/services/detection/vehicle_detector.py` | Unit tests + real YOLO inference test |
| **M2.2** ByteTrack tracking, occlusion handling, lane/approach & cumulative counting | Missing (only basic IoU `CentroidTracker`, no lane ROIs or ByteTrack) | Implement `ByteTracker` (Kalman + two-stage high/low-conf Hungarian matching + occlusion coasting) + Ultralytics ByteTrack option + lane ROIs & crossing lines | `backend/app/services/tracking/vehicle_tracker.py`, `backend/app/services/detection/vehicle_detector.py` | Unit tests (occlusion, ID stability, no duplicate counts) + video run |
| **M2.3** Per-approach & per-lane density estimation (`LOW/MEDIUM/HIGH/VERY_HIGH`, queue approx) | Partial (approach-level only, no lane counts) | Add lane-wise counts & configurable thresholds/methodology documentation | `backend/app/services/density/density_estimator.py` | Unit tests across all 4 density bands |
| **M2.4** Detection evaluation (Precision, Recall, mAP50, mAP50-95, counting error, counting MAE) | Missing | Implement `DetectionEvaluator` supporting YOLO/JSON GT + synthetic fixture tests & honest missing-GT reporting | `backend/app/services/detection/evaluator.py` | Unit tests verifying exact IoU/AP/mAP/MAE math |
| **M2.5** Detection noise model (missed detections, false detections, counting error, noise levels, safety) | Partial (Gaussian count noise only) | Upgrade `DetectionNoiseModel` with FN dropout, FP injection, Gaussian error, preset levels (`none`/`low`/`medium`/`high`), input sanitization | `backend/app/services/detection/noise_model.py`, `backend/app/services/bridge/detection_bridge.py` | Unit tests for all noise modes & malformed inputs |
| **M2.6** Video processing (MP4, AVI, webcam, visualization, CSV/JSON logging, error handling) | Missing (only basic frame loop without tracking/export/API) | Implement `VideoProcessor` with tracking, lane/approach counting, density overlay video export, CSV/JSON logging, graceful error handling | `backend/app/services/detection/video_processor.py` | Automated test on generated MP4/AVI + invalid path test |
| **Integration** `YOLO -> Tracking -> Lane Count -> Density -> TrafficState -> SUMO/TraCI` | Partial (`bridge` lacks structured `TrafficState` & controller feed interface) | Define `StructuredTrafficState` schema, connect video/bridge outputs to controller observation/demand interface | `backend/app/schemas/traffic_state.py`, `backend/app/services/bridge/detection_bridge.py` | End-to-end M1+M2 integration test |
| **Backend & Frontend** Complete REST API + lightweight 4-way intersection UI | Partial (missing `start`, `stop`, `metrics`, `video`, `results`, `density/current`; empty `frontend/`) | Add missing FastAPI endpoints + validation; build lightweight static dashboard in `frontend/` | `backend/app/api/routes/*.py`, `backend/app/main.py`, `frontend/*` | FastAPI `TestClient` tests for all endpoints |
