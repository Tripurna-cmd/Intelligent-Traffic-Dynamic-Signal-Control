"""
SignalX — Simulation API Routes
=================================
Provides RESTful endpoints to launch, monitor, stop, and query SUMO simulations.

Endpoints
---------
  GET  /api/simulation/status       — Environment & live simulation status
  POST /api/simulation/start        — Start background SUMO simulation
  POST /api/simulation/stop         — Stop active background simulation
  GET  /api/simulation/metrics      — Live / latest simulation metrics & benchmark summary
  POST /api/simulation/run          — Run a blocking simulation (short demo)
  GET  /api/simulation/scenarios    — List available scenarios
  GET  /api/simulation/controllers  — List available controllers
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, HTTPException, Query

from backend.app.schemas.traffic_state import SimulationStartRequest
from backend.app.services.simulation.metric_logger import MetricLogger
from backend.app.services.simulation.runner import (
    PROJECT_ROOT,
    SimulationRunner,
    StepMetrics,
    TRACI_AVAILABLE,
)

router = APIRouter()

_sim_lock = threading.Lock()
_sim_state: Dict[str, Any] = {
    "running": False,
    "scenario": None,
    "controller": None,
    "current_step": 0,
    "latest_step": None,
    "last_result": None,
    "last_error": None,
    "runner": None,
    "thread": None,
}


def _record_and_save(results, scenario: str, controller: str) -> dict:
    metric_log = MetricLogger(scenario=scenario, controller=controller)
    for entry in results.step_log:
        metric_log.record(
            step=entry.step,
            queue=entry.queue_lengths,
            waiting=entry.mean_waiting_time,
            speed=entry.mean_speed,
            throughput=entry.throughput_so_far,
            vehicle_count=entry.vehicle_count,
            tl_state=entry.tl_state,
            approach_counts=entry.approach_counts,
            mean_travel_time_s=entry.mean_travel_time_s,
            current_phase=entry.current_phase,
            green_duration_s=entry.green_duration_s,
            sim_time_s=entry.sim_time,
        )
    return metric_log.save() if results.step_log else {"note": "No step data to save."}


def _format_results(results, saved: dict) -> dict:
    return {
        "scenario": results.scenario,
        "controller": results.controller,
        "duration_steps": results.duration_steps,
        "real_wall_time_s": results.real_wall_time_s,
        "total_vehicles_inserted": results.total_vehicles_inserted,
        "total_throughput": results.total_throughput,
        "mean_waiting_time_s": results.mean_waiting_time_s,
        "p95_waiting_time_s": results.p95_waiting_time_s,
        "mean_emergency_wait_s": results.mean_emergency_wait_s,
        "emergency_vehicles_count": results.emergency_vehicles_count,
        "mean_travel_time_s": results.mean_travel_time_s,
        "mean_queue_length": results.mean_queue_length,
        "mean_speed_ms": results.mean_speed_ms,
        "per_approach_avg_queue": results.per_approach_avg_queue,
        "per_approach_avg_count": results.per_approach_avg_count,
        "simulation_mode": "SUMO+TraCI" if TRACI_AVAILABLE else "STUB",
        "notes": results.notes,
        "metric_files": saved,
    }


def _background_worker(req: SimulationStartRequest, runner: SimulationRunner) -> None:
    try:
        results = runner.run()
        saved = _record_and_save(results, req.scenario, req.controller)
        formatted = _format_results(results, saved)
        with _sim_lock:
            _sim_state["last_result"] = formatted
            _sim_state["last_error"] = None
    except Exception as exc:
        with _sim_lock:
            _sim_state["last_error"] = str(exc)
    finally:
        with _sim_lock:
            _sim_state["running"] = False
            _sim_state["runner"] = None


@router.get("/status")
def simulation_status():
    """Return SUMO/TraCI environment status and live runner status."""
    sumo_home = os.environ.get("SUMO_HOME", "")
    guidance = []
    if not sumo_home:
        guidance.append("SUMO_HOME not set. Download SUMO from https://sumo.dlr.de/docs/Downloads.php")
    if not TRACI_AVAILABLE:
        guidance.append("Install TraCI or add %SUMO_HOME%\\tools to PYTHONPATH.")

    with _sim_lock:
        live = {
            "running": _sim_state["running"],
            "active_scenario": _sim_state["scenario"],
            "active_controller": _sim_state["controller"],
            "current_step": _sim_state["current_step"],
            "latest_step": _sim_state["latest_step"],
            "last_error": _sim_state["last_error"],
        }

    return {
        "sumo_installed": TRACI_AVAILABLE,
        "sumo_home": sumo_home or "NOT SET",
        "traci_available": TRACI_AVAILABLE,
        "simulation_mode": "SUMO+TraCI" if TRACI_AVAILABLE else "STUB",
        "available_scenarios": ["off_peak", "peak", "asymmetric", "emergency_priority", "oversaturated"],
        "available_controllers": ["fixed_time", "actuated", "max_pressure", "adaptive", "dqn"],
        "installation_guidance": guidance,
        "network_files_ready": (
            PROJECT_ROOT / "data" / "scenarios" / "intersection" / "network" / "four_arm.net.xml"
        ).exists(),
        "live": live,
    }


@router.post("/start")
def start_simulation(body: SimulationStartRequest):
    """Start a SUMO simulation asynchronously in a background thread."""
    with _sim_lock:
        if _sim_state["running"]:
            raise HTTPException(status_code=409, detail="A simulation is already running.")

        def _on_step(snap: StepMetrics) -> None:
            with _sim_lock:
                _sim_state["current_step"] = snap.step
                _sim_state["latest_step"] = asdict(snap)

        try:
            runner = SimulationRunner(
                scenario=body.scenario,
                controller=body.controller,
                gui=body.gui,
                max_steps=body.max_steps,
                log_every=body.log_every,
                seed=body.seed,
                step_callback=_on_step,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        _sim_state["running"] = True
        _sim_state["scenario"] = body.scenario
        _sim_state["controller"] = body.controller
        _sim_state["current_step"] = 0
        _sim_state["latest_step"] = None
        _sim_state["last_error"] = None
        _sim_state["runner"] = runner

        t = threading.Thread(
            target=_background_worker,
            args=(body, runner),
            daemon=True,
        )
        _sim_state["thread"] = t
        t.start()

    return {
        "status": "started",
        "scenario": body.scenario,
        "controller": body.controller,
        "max_steps": body.max_steps,
        "gui": body.gui,
    }


@router.post("/stop")
def stop_simulation():
    """Request graceful stop of a currently running background simulation."""
    with _sim_lock:
        runner = _sim_state.get("runner")
        running = _sim_state.get("running", False)
        if not running or runner is None:
            return {"status": "idle", "message": "No active background simulation to stop."}
        runner.stop()
    return {"status": "stopping", "message": "Stop signal sent to simulation runner."}


@router.get("/metrics")
def get_simulation_metrics():
    """Return live step metrics, last completed simulation results, and saved benchmark/M5/M6 data."""
    def _load_json(rel: Path):
        if not rel.exists():
            return None
        try:
            with open(rel, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None

    baseline_comparison = _load_json(PROJECT_ROOT / "evaluation" / "baseline_comparison.json")
    m5_experiments = _load_json(PROJECT_ROOT / "evaluation" / "m5_experiment_results.json")
    m6_robustness = _load_json(PROJECT_ROOT / "evaluation" / "m6_robustness_results.json")
    detection_eval = _load_json(PROJECT_ROOT / "evaluation" / "detection_evaluation.json")

    with _sim_lock:
        return {
            "running": _sim_state["running"],
            "scenario": _sim_state["scenario"],
            "controller": _sim_state["controller"],
            "current_step": _sim_state["current_step"],
            "latest_step": _sim_state["latest_step"],
            "last_result": _sim_state["last_result"],
            "last_error": _sim_state["last_error"],
            "baseline_comparison": baseline_comparison,
            "m5_experiments": m5_experiments,
            "m6_robustness": m6_robustness,
            "detection_evaluation": detection_eval,
        }


@router.get("/scenarios")
def list_scenarios():
    """List available traffic demand scenarios."""
    return {
        "scenarios": {
            "off_peak": {
                "description": "Low-demand scenario (~400 veh/h). Uniform across approaches.",
                "duration_s": 3600,
                "seed": 42,
                "config": "data/scenarios/intersection/configuration/off_peak.sumocfg",
            },
            "peak": {
                "description": "High-demand scenario (~1200 veh/h). Uniform, 3x off-peak.",
                "duration_s": 3600,
                "seed": 42,
                "config": "data/scenarios/intersection/configuration/peak.sumocfg",
            },
            "asymmetric": {
                "description": "Directional commute scenario (~800 veh/h). Heavy North & West, light South & East.",
                "duration_s": 3600,
                "seed": 42,
                "config": "data/scenarios/intersection/configuration/asymmetric.sumocfg",
            },
        }
    }


@router.get("/controllers")
def list_controllers():
    """List available baseline signal controllers."""
    return {
        "controllers": {
            "fixed_time": {
                "name": "Fixed-Time (Pre-Timed) Controller",
                "description": "Static 94s cycle plan. NS Green 42s, EW Green 42s, Yellow 3s, All-Red 2s.",
                "reference": "Webster (1958). M1 Baseline 1.",
                "parameters": {"cycle_length_s": 94, "ns_green_s": 42, "ew_green_s": 42},
            },
            "actuated": {
                "name": "Gap-Based Actuated Controller",
                "description": "Extends green while vehicles detected in stop-bar zone; gaps out on passage time.",
                "reference": "FHWA Actuated Control. M1 Baseline 2.",
                "parameters": {
                    "min_green_s": 15, "max_green_s": 60,
                    "passage_time_s": 3, "yellow_s": 3, "all_red_s": 2,
                },
            },
            "max_pressure": {
                "name": "Max-Pressure Controller",
                "description": "Selects phase maximizing upstream queue minus downstream occupancy with min/max green.",
                "reference": "Varaiya (2013). M1 Baseline 3.",
                "parameters": {
                    "control_interval_s": 10,
                    "min_green_s": 15,
                    "max_green_s": 60,
                    "use_downstream_correction": True,
                },
            },
        }
    }


@router.post("/run")
def run_simulation(
    scenario: Literal["off_peak", "peak", "asymmetric", "emergency_priority", "oversaturated"] = Query(
        "off_peak", description="Traffic demand scenario"
    ),
    controller: Literal["fixed_time", "actuated", "max_pressure", "adaptive", "dqn"] = Query(
        "fixed_time", description="Signal control algorithm"
    ),
    max_steps: int = Query(
        200, ge=10, le=3600,
        description="Max simulation steps (capped for API responsiveness)"
    ),
    gui: bool = Query(False, description="Launch SUMO-GUI"),
    seed: Optional[int] = Query(None, ge=0, description="Optional random seed override"),
):
    """Run a blocking SUMO simulation and return aggregated metrics."""
    try:
        runner = SimulationRunner(
            scenario=scenario,
            controller=controller,
            gui=gui,
            max_steps=max_steps,
            log_every=10,
            seed=seed,
        )
        results = runner.run()
        saved = _record_and_save(results, scenario, controller)
        formatted = _format_results(results, saved)
        with _sim_lock:
            _sim_state["last_result"] = formatted
            _sim_state["scenario"] = scenario
            _sim_state["controller"] = controller
            _sim_state["current_step"] = results.duration_steps
            if results.step_log:
                _sim_state["latest_step"] = asdict(results.step_log[-1])
        return formatted

    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Simulation error: {exc}")
