# SignalX — Testing & Verification Report

**Test Date:** 2026-12-07  
**Environment:** Windows, Python `3.11.9` (`./venv`), Eclipse SUMO `1.28.0`, Ultralytics `8.4.203` (`yolov8n.pt`), OpenCV `5.0.0.93`, FastAPI `0.162.0`.

---

## 1. Automated Unit & Integration Test Suites

Command executed:
```powershell
.\venv\Scripts\python.exe -m unittest discover -s backend/tests -p "test_*.py" -v
```

**Result:** `Ran 81 tests in 47.985s — OK` (0 failures, 0 errors, 0 skipped).

### Breakdown by Suite
| Test File | Scope Covered | Result |
|---|---|---|
| `backend/tests/test_backend.py` | Fixed-Time, Actuated, Max-Pressure controllers; `MetricLogger`; `VehicleDetector`; `SimulationRunner` across all 9 combos | 24 passed |
| `backend/tests/test_simulation_and_bridge.py` | Controller math & safety; SUMO network/route/config validation; detector, tracker, density; detection-simulation bridge pipeline | 47 passed |
| `backend/tests/test_detection_simulation_integration.py` | 16-char decode fix; gap-out & max-green safety; real SUMO extended CSV/JSON logging; real YOLOv8n inference on `bus.jpg`; ByteTrack occlusion recovery & duplicate-count prevention; `DetectionEvaluator` mAP50/mAP50-95/MAE & missing-GT handling; `DetectionNoiseModel` defensive sanitization; `VideoProcessor` MP4 generation/annotation/CSV/JSON export; FastAPI `TestClient` checks | 10 passed |

---

## 2. SUMO Network & 3×3 Benchmark Execution

1. **Network Build (`data/scenarios/intersection/build_network.py`):**
   - `netconvert` succeeded cleanly (exit code `0`), generating `four_arm.net.xml` (`13.7 KB`) with 5 nodes, 8 edges, 1 traffic light (`C`), 6-phase `94 s` cycle, and permissive `'g'` left turns.
2. **Full 3 Scenarios × 3 Controllers Benchmark (`evaluation/compare_baselines.py`):**
   - Executed `3600` simulated seconds per run (`seed=42`) in headless SUMO + TraCI (`0` emergency braking warnings):

| Scenario | Controller | Mean Wait (s) | Mean Travel Time (s) | Mean Queue (veh/arm) | Mean Speed (m/s) | Throughput |
|---|---|---:|---:|---:|---:|---:|
| `off_peak` | `fixed_time` | 9.835 | 48.640 | 0.25 | 7.352 | 286 |
| `off_peak` | `actuated` | 3.006 | 40.885 | 0.11 | 9.066 | 286 |
| `off_peak` | `max_pressure` | 5.087 | 44.210 | 0.15 | 8.295 | 286 |
| `peak` | `fixed_time` | 10.445 | 50.476 | 0.81 | 7.579 | 883 |
| `peak` | `actuated` | 4.129 | 42.326 | 0.36 | 9.374 | 886 |
| `peak` | `max_pressure` | 6.006 | 45.091 | 0.59 | 8.501 | 886 |
| `asymmetric` | `fixed_time` | 10.277 | 49.802 | 0.57 | 7.734 | 612 |
| `asymmetric` | `actuated` | 3.487 | 41.020 | 0.21 | 9.779 | 611 |
| `asymmetric` | `max_pressure` | 5.615 | 43.895 | 0.37 | 8.880 | 611 |

3. **CLI Runner (`run_simulation.py --scenario off_peak --controller actuated --max-steps 50 --seed 42`):**
   - Completed in `0.90 s` wall time, inserted `20` vehicles, throughput `10`, mean wait `6.263 s`, saved JSON & CSV logs.

---

## 3. Video, Detection & FastAPI Endpoint Verification

- **Real YOLOv8n Image Inference:** Verified on Ultralytics `bus.jpg` (`model_loaded=True`, detected `bus`).
- **MP4 Video Processing (`TestVideoProcessor`):** Synthesized 10-frame `1280x720` MP4 containing a moving `bus.jpg` vehicle across the North ROI; verified `frames_processed=10`, `total_unique_tracked >= 1`, annotated MP4 output, CSV/JSON log export, and `FileNotFoundError` on missing path.
- **AVI Video & Background Simulation API Verification:**
  - `POST /api/simulation/start` -> `200 OK` (`status="started"`)
  - `POST /api/simulation/stop` -> `200 OK` (`status="stopping"`)
  - `POST /api/detection/video` (5-frame `.avi`, `noise_level="low"`) -> `200 OK`, `frames_processed=5`, `total_unique_tracked=1`
  - `POST /api/bridge/run_integrated` (`asymmetric`, 60 steps, closed-loop `StructuredTrafficState` -> `MaxPressureController` via TraCI) -> `200 OK`
  - `GET /health`, `GET /dashboard/`, `GET /api/simulation/status`, `GET /api/simulation/metrics`, `GET /api/detection/status`, `GET /api/detection/results`, `GET /api/density/current`, `POST /api/bridge/process` -> all `200 OK`; `POST /api/detection/video` with missing file -> `404 Not Found`.
- **Detection Evaluation Script (`evaluation/evaluate_detection.py` -> `evaluation/detection_evaluation.json`):**
  - `YOLOv8n bus.jpg`: `1` detection (`['bus']`); synthesized 10-frame MP4 probe: `1` unique tracked vehicle.
  - Noise-level counting MAE ablation across 50 synthetic ground-truth frames: `none` MAE=`0.000`, `low` MAE=`0.520`, `medium` MAE=`1.660`, `high` MAE=`2.420`.

---

## 4. Verification Limitations (Honest Scope)
- **Real CCTV / Benchmark Dataset (UA-DETRAC):** No real multi-approach traffic video or ground-truth dataset (e.g., UA-DETRAC) is present locally in `data/videos/`, so real-world benchmark mAP and counting MAE were not measured on external footage. `DetectionEvaluator` was verified on synthetic ground-truth fixtures and reports `ground_truth_available=False` when ground truth is absent.
- **SUMO-GUI & Live Webcam:** `sumo-gui` visual window and physical webcam hardware (`source=0`) were not interactively exercised in this headless automated run; CLI `--gui` flag and webcam integer source parsing are implemented.
