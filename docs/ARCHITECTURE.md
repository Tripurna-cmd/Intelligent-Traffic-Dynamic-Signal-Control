# SignalX — System Architecture

## 1. End-to-End Pipeline (M1 + M2 Integration)

```
Traffic Video (MP4 / AVI / Webcam)
        │
        ▼
[M2.1] VehicleDetector (YOLOv8n, COCO {car, motorcycle, bus, truck})
        │  - Configurable approach & lane ROIs
        ▼
[M2.2] ByteTracker (Kalman + 2-Stage Hungarian IoU + Occlusion Coasting)
        │  - Unique track IDs, duplicate-free lane/approach & line counts
        ▼
[M2.3] DensityEstimator (N/S/E/W + per-lane counts, queue approx, LOW..VERY_HIGH)
        │
        ▼
[M2.5] DetectionNoiseModel (missed detections, false detections, Gaussian jitter)
        │
        ▼
[Schema] StructuredTrafficState (timestamp, frame, counts, density, confidence)
        │
        ▼
[Bridge] DetectionSimulationBridge ──► Controller Observation (ns_demand, ew_demand, per_edge)
        ▲
        │ (Simulation-observation mode)
[M1] SimulationRunner (SUMO 1.28.0 + TraCI)
        ├── FixedTimeController (94s fixed cycle)
        ├── ActuatedController (stop-bar zone + passage gap-out)
        ├── MaxPressureController (Varaiya pressure + max_green bound)
        └── MetricLogger (CSV + JSON export to evaluation/logs/)
```

*Architectural Note:* In video mode, M2 produces aggregated traffic counts and densities to inform controller observations; it does not claim that video-detected objects correspond to individual SUMO vehicle IDs.

---

## 2. Backend & Frontend Structure
- **FastAPI Entry (`backend/app/main.py`):**
  - `GET /`, `GET /health`, `GET /api/traffic/status`
  - `/api/signals/*`: `fixed_time`, `actuated`, `max_pressure` live inspection & stepping
  - `/api/simulation/*`: `status`, `start`, `stop`, `metrics`, `run`, `scenarios`, `controllers`
  - `/api/detection/*`: `status`, `video`, `results`, `from_queue`, `week2_progress`
  - `/api/density/*`: `current`, `estimate`
  - `/api/bridge/*`: `status`, `process`, `simulation_step`, `latest`, `observation`, `save_logs`, `configure_noise`, `approach_map`
  - `GET /dashboard`: Static HTML/CSS/JS dashboard (`frontend/`) displaying the 4-way intersection, signal lights, vehicle counts, density categories, simulation controls, and benchmark metrics.
