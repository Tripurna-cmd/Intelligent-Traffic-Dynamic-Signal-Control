"""
SignalX — FastAPI Application Entry Point
==========================================
AI-Powered Dynamic Traffic Signal Control System

Run command:
    python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import bridge, density, detection, metrics, signals, simulation
from backend.app.services.simulation.runner import TRACI_AVAILABLE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"

app = FastAPI(
    title="SignalX",
    description=(
        "AI-Powered Dynamic Traffic Signal Control System\n\n"
        "Intelligent Dynamic Traffic Signal Control using SUMO, TraCI, and YOLO.\n"
        "B.Tech AI/ML Major Project — AIML-C09 Batch."
    ),
    version="2.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(signals.router,    prefix="/api/signals",    tags=["Signal Control"])
app.include_router(simulation.router, prefix="/api/simulation", tags=["SUMO Simulation"])
app.include_router(detection.router,  prefix="/api/detection",  tags=["Vehicle Detection"])
app.include_router(density.router,    prefix="/api/density",    tags=["Traffic Density"])
app.include_router(metrics.router,    prefix="/api/metrics",    tags=["Metrics"])
app.include_router(bridge.router,     prefix="/api/bridge",     tags=["Detection-Simulation Bridge"])

if FRONTEND_DIR.exists() and (FRONTEND_DIR / "index.html").exists():
    app.mount("/dashboard", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="dashboard")

PLOTS_DIR = PROJECT_ROOT / "evaluation" / "plots"
if PLOTS_DIR.exists():
    app.mount("/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")


@app.get("/", tags=["Root"])
def home():
    return {
        "project": "SignalX",
        "description": "AI-Powered Dynamic Traffic Signal Control System",
        "message": "Welcome to SignalX Backend!",
        "status": "running",
        "version": "2.1.0",
        "modules": ["M1 Simulation & Baselines", "M2 Detection & Density"],
        "docs": "http://127.0.0.1:8000/docs",
        "dashboard": "http://127.0.0.1:8000/dashboard",
    }


@app.get("/health", tags=["Root"])
def health_check():
    import os

    sumo_home = os.environ.get("SUMO_HOME", "")
    sumo_ok = bool(sumo_home)

    try:
        import ultralytics
        yolo_ok = True
        yolo_version = ultralytics.__version__
    except ImportError:
        yolo_ok = False
        yolo_version = "not installed"

    try:
        import numpy  # noqa: F401
        numpy_ok = True
    except ImportError:
        numpy_ok = False

    weights_present = (PROJECT_ROOT / "models" / "detection" / "yolov8n.pt").exists()

    return {
        "status": "healthy",
        "backend": "running",
        "project": "SignalX",
        "version": "2.1.0",
        "dependencies": {
            "sumo_home_set": sumo_ok,
            "traci_available": TRACI_AVAILABLE,
            "yolo_available": yolo_ok,
            "yolo_version": yolo_version,
            "yolov8n_weights_present": weights_present,
            "numpy_available": numpy_ok,
        },
        "simulation_mode": "SUMO+TraCI" if TRACI_AVAILABLE else "STUB (SUMO not installed)",
        "detection_mode": "YOLO" if (yolo_ok and weights_present) else "STUB (weights/ultralytics missing)",
        "frontend_available": (FRONTEND_DIR / "index.html").exists(),
    }


@app.get("/api/traffic/status", tags=["Root"])
def traffic_status():
    """Legacy endpoint — preserved from previous backend."""
    return {
        "junction": "Four-Arm Intersection",
        "directions": ["North", "South", "East", "West"],
        "control_mode": "Fixed-Time (default)",
        "status": "Simulation ready — use /api/simulation/start or /api/simulation/run",
        "baselines": ["fixed_time", "actuated", "max_pressure"],
        "scenarios": ["off_peak", "peak", "asymmetric"],
    }
