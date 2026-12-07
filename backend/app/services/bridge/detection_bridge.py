"""
SignalX — Detection-to-Simulation Bridge (M1 <-> M2 Integration)
================================================================
Connects the M2 vehicle detection / tracking / density pipeline with the
M1 SUMO/TraCI simulation environment through a canonical `StructuredTrafficState`
interface:

  YOLO Detection -> ByteTrack Tracking -> Lane Counting -> Density Estimation
  -> StructuredTrafficState -> SUMO / TraCI Signal Controller Observation

Architectural boundary (documented)
-----------------------------------
  - In video mode, M2 produces `StructuredTrafficState` (approach counts,
    lane counts, density, confidence, optional noise).
  - In simulation mode, M1 TraCI provides ground-truth simulated queue/edge
    counts, which pass through `DetectionNoiseModel` + `DensityEstimator` to
    test controller robustness under noisy perception.
  - Video-derived counts represent aggregated traffic demand/state estimates,
    NOT individual real-world SUMO vehicle identities.
"""

from __future__ import annotations

import csv
import json
import logging
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.schemas.traffic_state import (
    ApproachTrafficState,
    StructuredTrafficState,
)
from backend.app.services.density.density_estimator import DensityEstimator
from backend.app.services.detection.noise_model import DetectionNoiseModel
from backend.app.services.detection.video_processor import VideoProcessor

logger = logging.getLogger(__name__)

YOLO_AVAILABLE = False
try:
    from backend.app.services.detection.vehicle_detector import VehicleDetector
    YOLO_AVAILABLE = True
except ImportError:
    pass

CV2_AVAILABLE = False
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    logger.warning("[Bridge] opencv-python not installed. Video mode disabled.")

TRACI_AVAILABLE = False
try:
    import traci
    TRACI_AVAILABLE = True
except ImportError:
    pass

DEFAULT_APPROACH_TO_EDGE = {
    "North": "NC",
    "South": "SC",
    "East": "EC",
    "West": "WC",
}
DEFAULT_EDGE_TO_APPROACH = {v: k for k, v in DEFAULT_APPROACH_TO_EDGE.items()}
APPROACHES = ["North", "South", "East", "West"]

DEFAULT_LANE_TO_SUMO_LANE = {
    "North_L0": "NC_0",
    "North_L1": "NC_1",
    "South_L0": "SC_0",
    "South_L1": "SC_1",
    "East_L0": "EC_0",
    "East_L1": "EC_1",
    "West_L0": "WC_0",
    "West_L1": "WC_1",
}

DEFAULT_APPROACH_ROUTES = {
    "North": "N_S",
    "South": "S_N",
    "East": "E_W",
    "West": "W_E",
}


@dataclass
class BridgeFrameLog:
    """Log record for one processing cycle (video frame or sim step)."""
    frame_index: int
    timestamp_ms: float
    sim_time_s: float
    approach: str
    raw_count: int
    noisy_count: int
    density_category: str
    density_veh_100m: float
    queue_approx: int
    noise_sigma: float
    mode: str
    loop_latency_ms: float = 0.0
    lane_counts_json: str = "{}"


@dataclass
class BridgeCycleResult:
    """Aggregated result for one complete processing cycle."""
    frame_index: int
    timestamp_ms: float
    sim_time_s: float
    total_count: int
    per_approach: Dict[str, dict]
    mode: str
    structured_state: Optional[StructuredTrafficState] = None
    loop_latency_ms: float = 0.0
    lane_state_map: Dict[str, int] = None  # type: ignore[assignment]


class DetectionSimulationBridge:
    """
    Connects the M2 detection/tracking/density pipeline with M1 SUMO simulation.
    """

    def __init__(
        self,
        approach_map: Optional[Dict[str, str]] = None,
        lane_map: Optional[Dict[str, str]] = None,
        noise_model: Optional[DetectionNoiseModel] = None,
        density_estimator: Optional[DensityEstimator] = None,
        log_dir: Optional[Path] = None,
        mode: str = "simulation",
        target_step_period_ms: float = 100.0,
    ):
        self.approach_map = approach_map or dict(DEFAULT_APPROACH_TO_EDGE)
        self.lane_map = lane_map or dict(DEFAULT_LANE_TO_SUMO_LANE)
        self.noise_model = noise_model or DetectionNoiseModel(sigma=0.0, level="none")
        self.density_estimator = density_estimator or DensityEstimator()
        self.mode = mode
        self.target_step_period_ms = float(target_step_period_ms)

        project_root = self._find_project_root()
        self.log_dir = Path(log_dir) if log_dir else (project_root / "data" / "results")
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._frame_logs: List[BridgeFrameLog] = []
        self._cycle_results: List[BridgeCycleResult] = []
        self._last_valid_counts: Dict[str, int] = {a: 0 for a in APPROACHES}
        self._latest_structured_state: Optional[StructuredTrafficState] = None
        self._latencies_ms: List[float] = []
        self._injected_veh_counter: int = 0

        logger.info(
            f"[Bridge] Initialised. Mode={mode}, Noise level={self.noise_model.level}, "
            f"sigma={self.noise_model.sigma:.2f}"
        )

    @staticmethod
    def _find_project_root() -> Path:
        candidate = Path(__file__).resolve()
        for _ in range(10):
            if (candidate / "requirements.txt").exists() or (candidate / "backend").exists():
                return candidate
            candidate = candidate.parent
        return Path(__file__).resolve().parents[6]

    def process_video(
        self,
        video_path: str,
        detector=None,
        tracker=None,
        max_frames: int = 1000,
        sample_every_n: int = 1,
        sim_step_ratio: float = 1.0,
    ) -> List[BridgeCycleResult]:
        """Process a video file through M2 VideoProcessor and record bridge cycles."""
        if not CV2_AVAILABLE:
            logger.error("[Bridge] opencv not available. Cannot process video.")
            return []

        processor = VideoProcessor(
            detector=detector,
            tracker=tracker,
            density_estimator=self.density_estimator,
            noise_model=self.noise_model,
            approach_map=self.approach_map,
            output_dir=self.log_dir,
        )
        try:
            states, _ = processor.process(
                source=video_path,
                sample_every_n=sample_every_n,
                max_frames=max_frames,
                use_bytetrack=True,
                save_annotated_video=False,
                save_logs=False,
            )
        except FileNotFoundError as exc:
            logger.error(f"[Bridge] {exc}")
            return []

        cycles: List[BridgeCycleResult] = []
        for st in states:
            sim_time = st.frame_number * sim_step_ratio
            per_app_dict = {}
            for app, info in st.per_approach.items():
                per_app_dict[app] = {
                    "raw_count": info.raw_count,
                    "noisy_count": info.noisy_count,
                    "density_category": info.density_category,
                    "density_veh_100m": info.density_veh_per_100m,
                    "queue_approx": info.queue_approx,
                    "vehicles_per_lane": info.vehicles_per_lane,
                    "lane_counts": info.lane_counts,
                    "cumulative_count": info.cumulative_count,
                    "mean_confidence": info.mean_confidence,
                    "sumo_edge": info.sumo_edge,
                }
                self._frame_logs.append(BridgeFrameLog(
                    frame_index=st.frame_number,
                    timestamp_ms=st.timestamp_ms,
                    sim_time_s=sim_time,
                    approach=app,
                    raw_count=info.raw_count,
                    noisy_count=info.noisy_count,
                    density_category=info.density_category,
                    density_veh_100m=info.density_veh_per_100m,
                    queue_approx=info.queue_approx,
                    noise_sigma=self.noise_model.sigma,
                    mode="video",
                ))
            cycle = BridgeCycleResult(
                frame_index=st.frame_number,
                timestamp_ms=st.timestamp_ms,
                sim_time_s=sim_time,
                total_count=st.total_count,
                per_approach=per_app_dict,
                mode="video",
                structured_state=st,
            )
            self._cycle_results.append(cycle)
            self._latest_structured_state = st
            cycles.append(cycle)
        return cycles

    def process_simulation_step(
        self,
        sim_time_s: float,
        frame_index: int = 0,
        tl_id: str = "C",
    ) -> BridgeCycleResult:
        """Read approach & lane queue counts from a running SUMO simulation via TraCI."""
        raw_counts: Dict[str, int] = {}
        lane_counts_by_app: Dict[str, Dict[str, int]] = {a: {} for a in APPROACHES}
        traci_connected = False
        if TRACI_AVAILABLE:
            try:
                traci_connected = bool(traci.isLoaded())
            except Exception:
                traci_connected = False

        if traci_connected:
            for approach, edge in self.approach_map.items():
                try:
                    q = traci.edge.getLastStepHaltingNumber(edge)
                    raw_counts[approach] = int(q)
                except Exception as exc:
                    logger.debug(f"[Bridge] TraCI read failed for {edge}: {exc}")
                    raw_counts[approach] = self._last_valid_counts.get(approach, 0)

            for lane_label, sumo_lane in self.lane_map.items():
                app = lane_label.split("_")[0]
                if app in lane_counts_by_app:
                    try:
                        lane_counts_by_app[app][lane_label] = int(
                            traci.lane.getLastStepHaltingNumber(sumo_lane)
                        )
                    except Exception:
                        lane_counts_by_app[app][lane_label] = 0
        else:
            raw_counts = {a: 0 for a in APPROACHES}

        return self._process_counts(
            raw_counts,
            frame_index,
            sim_time_s * 1000.0,
            sim_time_s,
            lane_counts_by_approach=lane_counts_by_app,
        )

    def drive_sumo_demand_from_state(
        self,
        state: StructuredTrafficState,
        sim_step: int,
        spawn_scale: float = 0.25,
    ) -> Dict[str, int]:
        """
        Translate video-derived per-approach density/counts into synthetic SUMO
        vehicle insertions via TraCI (M3.1 video-driven SUMO demand mode).
        Returns the number of synthetic vehicles injected per approach.
        """
        injected: Dict[str, int] = {a: 0 for a in APPROACHES}
        if not TRACI_AVAILABLE:
            return injected
        try:
            if not traci.isLoaded():
                return injected
        except Exception:
            return injected

        existing_routes = set(traci.route.getIDList())
        for app, app_state in state.per_approach.items():
            route_id = DEFAULT_APPROACH_ROUTES.get(app)
            if not route_id or route_id not in existing_routes:
                continue
            edge_id = self.approach_map.get(app)
            try:
                current_sumo_n = int(traci.edge.getLastStepVehicleNumber(edge_id)) if edge_id else 0
            except Exception:
                current_sumo_n = 0
            deficit = max(0, int(round((app_state.noisy_count - current_sumo_n) * spawn_scale)))
            for _ in range(min(deficit, 3)):
                self._injected_veh_counter += 1
                vid = f"vid_bridge_{sim_step}_{self._injected_veh_counter}"
                try:
                    traci.vehicle.add(
                        vehID=vid,
                        routeID=route_id,
                        typeID="passenger",
                        departLane="best",
                        departSpeed="max",
                    )
                    injected[app] += 1
                except Exception:
                    pass
        return injected

    def process_manual_counts(
        self,
        counts: Dict[str, Any],
        frame_index: int = 0,
        sim_time_s: float = 0.0,
        lane_counts_by_approach: Optional[Dict[str, Dict[str, int]]] = None,
        confidences_by_approach: Optional[Dict[str, float]] = None,
    ) -> BridgeCycleResult:
        """Process manually provided per-approach vehicle counts safely."""
        return self._process_counts(
            counts,
            frame_index,
            sim_time_s * 1000.0,
            sim_time_s,
            lane_counts_by_approach=lane_counts_by_approach,
            confidences_by_approach=confidences_by_approach,
        )

    def ingest_structured_state(self, state: StructuredTrafficState) -> BridgeCycleResult:
        """Accept a pre-built `StructuredTrafficState` from M2 and convert to a BridgeCycleResult."""
        per_app_dict: Dict[str, dict] = {}
        for app, info in state.per_approach.items():
            self._last_valid_counts[app] = info.noisy_count
            per_app_dict[app] = {
                "raw_count": info.raw_count,
                "noisy_count": info.noisy_count,
                "density_category": info.density_category,
                "density_veh_100m": info.density_veh_per_100m,
                "queue_approx": info.queue_approx,
                "vehicles_per_lane": info.vehicles_per_lane,
                "lane_counts": info.lane_counts,
                "cumulative_count": info.cumulative_count,
                "mean_confidence": info.mean_confidence,
                "sumo_edge": info.sumo_edge,
            }
            self._frame_logs.append(BridgeFrameLog(
                frame_index=state.frame_number,
                timestamp_ms=state.timestamp_ms,
                sim_time_s=state.timestamp_s,
                approach=app,
                raw_count=info.raw_count,
                noisy_count=info.noisy_count,
                density_category=info.density_category,
                density_veh_100m=info.density_veh_per_100m,
                queue_approx=info.queue_approx,
                noise_sigma=self.noise_model.sigma,
                mode=state.mode,
            ))
        cycle = BridgeCycleResult(
            frame_index=state.frame_number,
            timestamp_ms=state.timestamp_ms,
            sim_time_s=state.timestamp_s,
            total_count=state.total_count,
            per_approach=per_app_dict,
            mode=state.mode,
            structured_state=state,
        )
        self._cycle_results.append(cycle)
        self._latest_structured_state = state
        return cycle

    def to_controller_observation(
        self,
        cycle: Optional[BridgeCycleResult] = None,
    ) -> Dict[str, Any]:
        """
        Convert the latest (or given) bridge cycle into a clean phase-demand
        observation dict consumable by M1/future adaptive signal controllers.
        """
        c = cycle or self.get_latest_cycle()
        if c is None:
            return {
                "ns_demand": 0,
                "ew_demand": 0,
                "recommended_phase": "NS_GREEN",
                "per_edge": {edge: 0 for edge in self.approach_map.values()},
            }
        ns_demand = (
            c.per_approach.get("North", {}).get("noisy_count", 0)
            + c.per_approach.get("South", {}).get("noisy_count", 0)
        )
        ew_demand = (
            c.per_approach.get("East", {}).get("noisy_count", 0)
            + c.per_approach.get("West", {}).get("noisy_count", 0)
        )
        return {
            "sim_time_s": c.sim_time_s,
            "frame_index": c.frame_index,
            "ns_demand": ns_demand,
            "ew_demand": ew_demand,
            "recommended_phase": "NS_GREEN" if ns_demand >= ew_demand else "EW_GREEN",
            "per_edge": {
                info.get("sumo_edge", self.approach_map.get(app, app)): info.get("noisy_count", 0)
                for app, info in c.per_approach.items()
            },
        }

    def run_sumo_with_bridge(
        self,
        scenario: str = "asymmetric",
        max_steps: int = 180,
        seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        """
        Execute an integrated closed-loop SUMO simulation where TraCI edge
        counts pass through `DetectionNoiseModel` + `DensityEstimator` to build
        `StructuredTrafficState`, which directly drives `MaxPressureController`.
        """
        from backend.app.services.controllers.max_pressure import MaxPressureController
        from backend.app.services.simulation.runner import SCENARIO_CONFIGS

        if scenario not in SCENARIO_CONFIGS:
            raise ValueError(f"Unknown scenario '{scenario}'")

        ctrl = MaxPressureController(tl_id="C")
        if not TRACI_AVAILABLE:
            ctrl.on_simulation_start()
            for step in range(1, min(max_steps, 30) + 1):
                cyc = self.process_manual_counts(
                    {"North": 5, "South": 2, "East": 1, "West": 1},
                    frame_index=step,
                    sim_time_s=float(step),
                )
                ctrl.step_with_traffic_state(step, cyc.structured_state)
            return {
                "mode": "STUB",
                "scenario": scenario,
                "steps_executed": min(max_steps, 30),
                "total_throughput": 0,
                "final_phase": ctrl.get_current_state()["phase_name"],
            }

        import os
        cfg_path = SCENARIO_CONFIGS[scenario]
        sumo_bin = "sumo"
        sumo_home = os.environ.get("SUMO_HOME", "")
        if sumo_home:
            cand = Path(sumo_home) / "bin" / "sumo.exe"
            if cand.exists():
                sumo_bin = str(cand)

        cmd = [sumo_bin, "-c", str(cfg_path), "--no-step-log", "true"]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])

        throughput = 0
        steps_executed = 0
        try:
            traci.start(cmd)
            ctrl.on_simulation_start()
            while steps_executed < max_steps:
                traci.simulationStep()
                steps_executed += 1
                sim_time = float(traci.simulation.getTime())
                throughput += int(traci.simulation.getArrivedNumber())
                cycle = self.process_simulation_step(sim_time_s=sim_time, frame_index=steps_executed)
                ctrl.step_with_traffic_state(steps_executed, cycle.structured_state)
        finally:
            try:
                if traci.isLoaded():
                    traci.close()
            except Exception:
                pass

        return {
            "mode": "SUMO+TraCI+Bridge",
            "scenario": scenario,
            "steps_executed": steps_executed,
            "total_throughput": throughput,
            "noise_level": self.noise_model.level,
            "final_phase": ctrl.get_current_state()["phase_name"],
            "latest_state": self._latest_structured_state.model_dump() if self._latest_structured_state else None,
        }

    def _process_counts(
        self,
        raw_counts: Dict[str, Any],
        frame_index: int,
        timestamp_ms: float,
        sim_time_s: float,
        lane_counts_by_approach: Optional[Dict[str, Dict[str, int]]] = None,
        confidences_by_approach: Optional[Dict[str, float]] = None,
    ) -> BridgeCycleResult:
        t_start = time.perf_counter()
        validated: Dict[str, int] = {}
        safe_input = raw_counts if isinstance(raw_counts, dict) else {}

        for approach in APPROACHES:
            raw = safe_input.get(approach)
            if raw is None:
                validated[approach] = self._last_valid_counts.get(approach, 0)
            else:
                validated[approach] = DetectionNoiseModel.sanitize_count(
                    raw, fallback=self._last_valid_counts.get(approach, 0)
                )

        noisy = self.noise_model.apply_all(validated)
        self._last_valid_counts = dict(noisy)

        density_results = self.density_estimator.estimate(
            noisy,
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            lane_counts_by_approach=lane_counts_by_approach,
            confidences_by_approach=confidences_by_approach,
        )

        loop_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        self._latencies_ms.append(loop_latency_ms)

        per_approach_info: Dict[str, dict] = {}
        structured_approaches: Dict[str, ApproachTrafficState] = {}
        lane_state_map: Dict[str, int] = {}

        for approach, dr in density_results.items():
            edge_id = self.approach_map.get(approach, "unknown")
            for lid, lcnt in dr.lane_counts.items():
                sumo_lane = self.lane_map.get(lid, lid)
                lane_state_map[sumo_lane] = lcnt

            per_approach_info[approach] = {
                "raw_count": validated.get(approach, 0),
                "noisy_count": noisy.get(approach, 0),
                "density_category": dr.density_category.value,
                "density_veh_100m": dr.density_veh_per_100m,
                "queue_approx": dr.queue_approx,
                "vehicles_per_lane": dr.vehicles_per_lane,
                "lane_counts": dr.lane_counts,
                "mean_confidence": dr.mean_confidence,
                "sumo_edge": edge_id,
            }
            structured_approaches[approach] = ApproachTrafficState(
                approach=approach,  # type: ignore[arg-type]
                sumo_edge=edge_id,
                vehicle_count=dr.vehicle_count,
                raw_count=validated.get(approach, 0),
                noisy_count=noisy.get(approach, 0),
                lane_counts=dr.lane_counts,
                cumulative_count=0,
                density_veh_per_100m=dr.density_veh_per_100m,
                density_category=dr.density_category.value,  # type: ignore[arg-type]
                queue_approx=dr.queue_approx,
                vehicles_per_lane=dr.vehicles_per_lane,
                mean_confidence=dr.mean_confidence,
            )

            self._frame_logs.append(BridgeFrameLog(
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                sim_time_s=sim_time_s,
                approach=approach,
                raw_count=validated.get(approach, 0),
                noisy_count=noisy.get(approach, 0),
                density_category=dr.density_category.value,
                density_veh_100m=dr.density_veh_per_100m,
                queue_approx=dr.queue_approx,
                noise_sigma=self.noise_model.sigma,
                mode=self.mode,
                loop_latency_ms=loop_latency_ms,
                lane_counts_json=json.dumps(dr.lane_counts),
            ))

        total = sum(noisy.values())
        structured = StructuredTrafficState(
            timestamp_s=round(sim_time_s, 3),
            timestamp_ms=round(timestamp_ms, 2),
            frame_number=frame_index,
            mode=self.mode if self.mode in ("video", "simulation", "manual") else "simulation",  # type: ignore[arg-type]
            total_count=total,
            noise_applied=self.noise_model.is_active(),
            noise_level=self.noise_model.level,
            per_approach=structured_approaches,
        )
        self._latest_structured_state = structured

        result = BridgeCycleResult(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            sim_time_s=sim_time_s,
            total_count=total,
            per_approach=per_approach_info,
            mode=self.mode,
            structured_state=structured,
            loop_latency_ms=loop_latency_ms,
            lane_state_map=lane_state_map,
        )
        self._cycle_results.append(result)
        return result

    def save_logs(self, prefix: str = "bridge_run") -> Dict[str, str]:
        """Save all frame logs to CSV and JSON files."""
        if not self._frame_logs:
            return {}

        ts = int(time.time())
        csv_path = self.log_dir / f"{prefix}_{ts}.csv"
        json_path = self.log_dir / f"{prefix}_{ts}.json"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "frame_index", "timestamp_ms", "sim_time_s", "approach",
                "raw_count", "noisy_count", "density_category",
                "density_veh_100m", "queue_approx", "noise_sigma", "mode",
                "loop_latency_ms", "lane_counts_json",
            ])
            writer.writeheader()
            for log in self._frame_logs:
                writer.writerow(asdict(log))

        summary = {
            "total_frames": len(self._cycle_results),
            "total_logs": len(self._frame_logs),
            "mode": self.mode,
            "noise_config": self.noise_model.get_config(),
            "density_config": self.density_estimator.get_config(),
            "approach_map": self.approach_map,
            "lane_map": self.lane_map,
            "timing_stats": self.get_timing_stats(),
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return {"csv": str(csv_path), "json": str(json_path)}

    def get_timing_stats(self) -> dict:
        """Return real-time loop timing statistics (M3.3)."""
        if not self._latencies_ms:
            return {
                "cycles": 0,
                "mean_latency_ms": 0.0,
                "max_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "target_step_period_ms": self.target_step_period_ms,
                "overrun_count": 0,
            }
        import numpy as np
        arr = np.asarray(self._latencies_ms, dtype=float)
        return {
            "cycles": len(arr),
            "mean_latency_ms": round(float(np.mean(arr)), 3),
            "max_latency_ms": round(float(np.max(arr)), 3),
            "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
            "target_step_period_ms": self.target_step_period_ms,
            "overrun_count": int(np.sum(arr > self.target_step_period_ms)),
        }

    def clear_logs(self) -> None:
        self._frame_logs.clear()
        self._cycle_results.clear()
        self._latencies_ms.clear()
        self._latest_structured_state = None

    def get_latest_cycle(self) -> Optional[BridgeCycleResult]:
        return self._cycle_results[-1] if self._cycle_results else None

    def get_latest_structured_state(self) -> Optional[StructuredTrafficState]:
        return self._latest_structured_state

    def get_status(self) -> dict:
        return {
            "mode": self.mode,
            "approach_map": self.approach_map,
            "lane_map": self.lane_map,
            "noise_config": self.noise_model.get_config(),
            "density_config": self.density_estimator.get_config(),
            "timing_stats": self.get_timing_stats(),
            "frames_logged": len(self._frame_logs),
            "cycles_logged": len(self._cycle_results),
            "traci_available": TRACI_AVAILABLE,
            "cv2_available": CV2_AVAILABLE,
            "yolo_available": YOLO_AVAILABLE,
        }
