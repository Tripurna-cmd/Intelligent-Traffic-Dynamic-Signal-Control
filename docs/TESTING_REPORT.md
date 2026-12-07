# SignalX — Testing & Verification Report (M0–M9)

**Test Date:** 2026-12-07  
**Environment:** Windows, Python `3.11.9` (`./venv`), Eclipse SUMO `1.28.0`, Ultralytics `8.4.203` (`yolov8n.pt`), PyTorch `2.15.0`, OpenCV `5.0.0.93`, FastAPI `0.162.0`.

---

## 1. Automated Unit & Integration Test Suites

Command executed:
```powershell
.\venv\Scripts\python.exe -m unittest discover -s backend/tests -p "test_*.py" -v
```

**Result:** `Ran 86 tests in 53.208s — OK` (0 failures, 0 errors, 0 skipped).

### Breakdown by Suite
| Test File | Scope Covered | Result |
|---|---|---|
| `backend/tests/test_backend.py` | Fixed-Time, Actuated, Max-Pressure controllers; `MetricLogger`; `VehicleDetector`; `SimulationRunner` across baseline combos | 24 passed |
| `backend/tests/test_m0_m3.py` | M0 controller math & safety; M1 SUMO network/route/config validation; M2 detector, tracker, density; M3 bridge pipeline | 47 passed |
| `backend/tests/test_m1_m2_integration.py` | 16-char decode fix; gap-out & max-green safety; real SUMO extended CSV/JSON logging (`p95_waiting_time_s`, `mean_emergency_wait_s`); M3 lane mapping & loop timing; real YOLOv8n inference on `bus.jpg`; ByteTrack occlusion recovery & duplicate-count prevention; `DetectionEvaluator` mAP50/mAP50-95/MAE & missing-GT handling; `DetectionNoiseModel` defensive sanitization; `VideoProcessor` MP4 generation/annotation/CSV/JSON export; M7 dashboard disclaimer, `/plots/`, M5/M6 API metrics, and `/api/signals/{adaptive,dqn}/state` checks | 11 passed |
| `backend/tests/test_m4_adaptive_rl.py` | M4 `AdaptivePriorityController` (`pedestrian_min`, `anti_starvation`, `time_of_day`, `zone_weights`); `DQNPressLightController` 14D state shape & safety guards; live SUMO TraCI execution for `emergency_priority` and `dqn` | 4 passed |

---

## 2. Deterministic Reproducibility Verification (M9)

Command executed (`seed=42`, `off_peak`, `adaptive`, `max_steps=300` twice back-to-back):
- Both runs produced identical outputs: `mean_waiting_time_s = 2.168 s`, `total_throughput = 36`, `p95_waiting_time_s = 19.5 s`.

---

## 3. Benchmark & Experiment Script Verification

1. **M1 Network & 3×3 Baseline (`evaluation/compare_baselines.py` -> `evaluation/baseline_comparison.json`):**
   - Executed `3600 s` per combination in headless SUMO + TraCI (`0` emergency braking warnings).
2. **M2 Detection & Synthetic Noise (`evaluation/evaluate_detection.py` -> `evaluation/detection_evaluation.json`):**
   - Verified real YOLOv8n (`bus.jpg`), synthesized MP4 probe, and synthetic noise MAE (`none=0.00`, `low=0.52`, `medium=1.66`, `high=2.42`).
3. **M4 PressLight DQN Training (`evaluation/train_dqn_presslight.py` -> `models/dqn/presslight_dqn.pt`, `evaluation/dqn_training_log.json`):**
   - Trained across 8 SUMO episodes (`off_peak`, `peak`, `asymmetric`, `emergency_priority`), saving `24,169`-byte weight checkpoint.
4. **M5 Multi-Seed Statistical Evaluation (`evaluation/run_m5_experiments.py`):**
   - Executed 4 scenarios × 5 controllers × 3 seeds (`42, 101, 202`, `1200 s`) + closed-loop noise check + surge check + 3-seed priority ablation -> `evaluation/m5_experiment_results.json`, `evaluation/m5_comparison_table.csv`, 4 PNG plots.
5. **M6 Robustness & Sensitivity (`evaluation/run_m6_sensitivity.py`):**
   - Executed 3×4 noise×demand closed-loop sweep, `min_green`/`max_green` sensitivity grid, asymmetric Jain's fairness evaluation, and `~2600 veh/h` oversaturated stress test -> `evaluation/m6_robustness_results.json`, 2 PNG plots.

---

## 4. Verification Limitations (Honest Scope)
- **Real CCTV / Benchmark Dataset (UA-DETRAC):** `data/videos/` contains no real traffic CCTV dataset or ground-truth annotations, so real-world benchmark mAP/MAE cannot be reported until labeled footage is added.
- **SUMO-GUI & Live Webcam Hardware:** `sumo-gui` and live webcam devices were not visually operated during automated headless execution; FastAPI routes and static dashboard HTML/JS/CSS were verified via `TestClient` (port binding inside the isolated terminal sandbox is restricted by OS policy; local `uvicorn` server startup is documented for direct execution).
