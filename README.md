# SignalX — Intelligent Dynamic Traffic Signal Control System

**Institution:** VVIT — Department of Artificial Intelligence and Machine Learning (Batch AIML-C09)  
**Modules Implemented:** Complete Module Plan **M0–M9** (Foundations, SUMO Baselines, YOLOv8+ByteTrack Detection, Closed-Loop Bridge, Adaptive+Priority+PressLight DQN, Multi-Seed Statistical Evaluation, Robustness/Sensitivity, Live Dashboard, Report & Paper, Reproducibility Verification).

> **Simulation Study Disclaimer:** All signal control timing experiments, demand scenarios, and evaluation metrics in SignalX were conducted in SUMO/TraCI simulation and offline video/noise probes. SignalX has not been field-deployed on live intersection hardware.

---

## 1. Prerequisites & Installation

1. **Python 3.11+** (existing virtual environment at `./venv`)
2. **Eclipse SUMO (1.28.0)** with `SUMO_HOME` set (e.g., `C:\Program Files (x86)\SUMO`) and `%SUMO_HOME%\bin` on `PATH`.
3. Install Python dependencies (already installed in `venv`):
   ```powershell
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
4. Build the SUMO intersection network (already built at `data/scenarios/intersection/network/four_arm.net.xml`):
   ```powershell
   .\venv\Scripts\python.exe data/scenarios/intersection/build_network.py
   ```
5. Models:
   - Pretrained `models/detection/yolov8n.pt` (YOLOv8n object detector)
   - Trained `models/dqn/presslight_dqn.pt` (8-episode M4 PressLight DQN stretch checkpoint)

---

## 2. Execution Instructions

### A. Single SUMO Simulation & GUI Mode (M1 & M4)
```powershell
# Headless Adaptive + Priority controller on Emergency Priority scenario
.\venv\Scripts\python.exe run_simulation.py --scenario emergency_priority --controller adaptive --max-steps 1200

# Headless PressLight DQN stretch controller
.\venv\Scripts\python.exe run_simulation.py --scenario peak --controller dqn --max-steps 1200

# Interactive SUMO-GUI
.\venv\Scripts\python.exe run_simulation.py --scenario asymmetric --controller max_pressure --gui
```

### B. Benchmark, Training & Experiment Scripts (M1–M6)
```powershell
# M1: 3x3 Baseline Benchmark
.\venv\Scripts\python.exe evaluation/compare_baselines.py

# M2: Detection, ByteTrack & Synthetic Noise Ablation
.\venv\Scripts\python.exe evaluation/evaluate_detection.py

# M4: Train PressLight DQN Stretch Agent in SUMO
.\venv\Scripts\python.exe evaluation/train_dqn_presslight.py

# M5: Multi-Seed Statistical Experiments + Plots + CSV/JSON
.\venv\Scripts\python.exe evaluation/run_m5_experiments.py

# M6: Robustness, Sensitivity, Fairness & Saturation Experiments + Plots
.\venv\Scripts\python.exe evaluation/run_m6_sensitivity.py
```

### C. FastAPI Backend & Live Dashboard (M7)
```powershell
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
- **Dashboard UI:** `http://127.0.0.1:8000/dashboard/` (live 4-arm status, before/after vs fixed-time table, M5/M6 evaluation plots, simulation-only disclaimer)
- **API Docs:** `http://127.0.0.1:8000/docs`
- **Key Endpoints:**
  - `GET /health`
  - `GET /api/signals/`, `POST /api/signals/controller`, `GET /api/signals/adaptive/state`, `GET /api/signals/dqn/state`
  - `GET /api/simulation/status`, `POST /api/simulation/start`, `POST /api/simulation/stop`, `GET /api/simulation/metrics`, `POST /api/simulation/run`
  - `GET /api/detection/status`, `POST /api/detection/video`, `GET /api/detection/results`
  - `GET /api/density/current`, `POST /api/density/estimate`
  - `GET /api/bridge/status`, `POST /api/bridge/process`, `GET /api/bridge/observation`, `POST /api/bridge/configure_noise`, `POST /api/bridge/run_integrated`
  - Static evaluation plots mounted at `/plots/`

### D. Run Complete Automated Test Suite (M9)
```powershell
.\venv\Scripts\python.exe -m unittest discover -s backend/tests -p "test_*.py" -v
```

---

## 3. Documentation & Deliverables Index
- [Project Audit](docs/PROJECT_IMPLEMENTATION_AUDIT.md)
- [PDF Requirements Traceability](docs/PDF_REQUIREMENTS_ANALYSIS.md)
- [M0 Foundations](docs/M0_FOUNDATIONS.md)
- [M1 Simulation & Baselines](docs/M1_SIMULATION_IMPLEMENTATION.md)
- [M2 Vehicle Detection & Density](docs/M2_VEHICLE_DETECTION_IMPLEMENTATION.md)
- [M4 Adaptive Controller, Priority & DQN](docs/M4_ADAPTIVE_AND_PRIORITY.md)
- [M5 Multi-Seed Experiments & Statistical Evaluation](docs/M5_EXPERIMENTS_AND_EVALUATION.md)
- [M6 Robustness & Sensitivity Analysis](docs/M6_ROBUSTNESS_AND_SENSITIVITY.md)
- [M7 Visualization & Demo Dashboard](docs/M7_VISUALIZATION_DASHBOARD.md)
- [M8 Final Project Report](docs/M8_FINAL_PROJECT_REPORT.md)
- [M8 Research Paper Draft](docs/M8_RESEARCH_PAPER_DRAFT.md) & [IEEE LaTeX Source](docs/paper/signalx_paper.tex)
- [M9 Verification & Reproducibility](docs/M9_VERIFICATION_AND_REPRODUCIBILITY.md)
- [Testing & Verification Report](docs/TESTING_REPORT.md)
- [System Architecture](docs/ARCHITECTURE.md)

---

## 4. Known Limitations
- All traffic demand profiles (`off_peak`, `peak`, `asymmetric`, `emergency_priority`, `oversaturated`) use seeded synthetic assumptions, not measured municipal traffic surveys.
- Default pixel ROIs (`1280x720`) require camera-specific calibration for live CCTV feeds; `density_veh_per_100m` is an uncalibrated ROI-length estimate.
- No labeled public traffic video dataset (e.g., UA-DETRAC) is stored in `data/videos/`, so real-camera mAP@50/mAP@50-95 requires supplying external labels to `DetectionEvaluator`.
- PressLight DQN was trained for 8 episodes (`models/dqn/presslight_dqn.pt`) as an RL stretch baseline and degrades under out-of-distribution `2600 veh/h` oversaturation (`52.766 s` wait vs `21.745 s` for rule-bounded `adaptive`).
