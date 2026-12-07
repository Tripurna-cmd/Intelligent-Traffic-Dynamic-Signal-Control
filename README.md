# SignalX — Intelligent Dynamic Traffic Signal Control System

**Institution:** VVIT — Department of Artificial Intelligence and Machine Learning (Batch AIML-C09)  
**Modules Implemented:** Module M1 (Simulation Environment & Baselines) and Module M2 (Vehicle Detection, Tracking & Density Estimation) + M1/M2 Integration.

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
5. Pretrained YOLOv8n weights: placed at `models/detection/yolov8n.pt` (auto-downloaded by Ultralytics if absent when online).

---

## 2. Execution Instructions

### A. Run SUMO Simulations (M1)
```powershell
# Single simulation (headless)
.\venv\Scripts\python.exe run_simulation.py --scenario off_peak --controller actuated --max-steps 3600

# Single simulation with SUMO-GUI
.\venv\Scripts\python.exe run_simulation.py --scenario asymmetric --controller max_pressure --gui

# Full 3 scenarios x 3 controllers benchmark (M1)
.\venv\Scripts\python.exe evaluation/compare_baselines.py

# M2 Detection, Tracking & Noise Evaluation
.\venv\Scripts\python.exe evaluation/evaluate_detection.py
```

### B. Run FastAPI Backend & Dashboard
```powershell
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
- API Docs: `http://127.0.0.1:8000/docs`
- Dashboard UI: `http://127.0.0.1:8000/dashboard`

### C. Key API Endpoints
- `GET /health`
- `GET /api/simulation/status`, `POST /api/simulation/start`, `POST /api/simulation/stop`, `GET /api/simulation/metrics`, `POST /api/simulation/run`
- `GET /api/detection/status`, `POST /api/detection/video`, `GET /api/detection/results`
- `GET /api/density/current`, `POST /api/density/estimate`
- `GET /api/bridge/status`, `POST /api/bridge/process`, `GET /api/bridge/observation`, `POST /api/bridge/configure_noise`, `POST /api/bridge/run_integrated`

### D. Run Automated Tests
```powershell
.\venv\Scripts\python.exe -m unittest discover -s backend/tests -p "test_*.py" -v
```

---

## 3. Documentation Index
- [Project Audit](docs/PROJECT_IMPLEMENTATION_AUDIT.md)
- [PDF Requirements Traceability](docs/PDF_REQUIREMENTS_ANALYSIS.md)
- [M1 Simulation & Baselines](docs/M1_SIMULATION_IMPLEMENTATION.md)
- [M2 Vehicle Detection & Density](docs/M2_VEHICLE_DETECTION_IMPLEMENTATION.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Testing Report](docs/TESTING_REPORT.md)

---

## 4. Known Limitations
- Traffic volumes in `off_peak`, `peak`, and `asymmetric` are synthetic assumptions (`seed=42`), not measured Indian field data.
- Default pixel ROIs (`DEFAULT_ROIS` / `DEFAULT_LANE_ROIS` for `1280x720`) require per-camera calibration for real CCTV footage; `density_veh_per_100m` is an uncalibrated ROI-length approximation.
- No labelled benchmark traffic dataset (e.g., UA-DETRAC) is stored locally; real-world mAP and counting MAE require providing annotated video/labels to `DetectionEvaluator`.
