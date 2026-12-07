"""
SignalX — SUMO/TraCI Simulation Runner
=======================================
Loads and runs a SUMO simulation via TraCI, collects traffic metrics at every
configured interval, and returns structured results on completion.

Supported controllers
---------------------
  fixed_time    : Fixed-time signal controller (M1 baseline)
  actuated      : Gap-based actuated controller  (M1 baseline)
  max_pressure  : Max-pressure controller        (M1 baseline)
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# Resolve SUMO_HOME (including default Windows install path if unset)
SUMO_HOME = os.environ.get("SUMO_HOME", "")
if not SUMO_HOME:
    for _candidate in (r"C:\Program Files (x86)\SUMO", r"C:\Program Files\Eclipse\Sumo"):
        if Path(_candidate).exists():
            SUMO_HOME = _candidate
            os.environ["SUMO_HOME"] = SUMO_HOME
            break

if SUMO_HOME:
    _tools = Path(SUMO_HOME) / "tools"
    if str(_tools) not in sys.path:
        sys.path.insert(0, str(_tools))

try:
    import traci
    TRACI_AVAILABLE = True
except ImportError:
    TRACI_AVAILABLE = False
    logger.warning(
        "TraCI not found. SUMO must be installed and SUMO_HOME must be set. "
        "Simulation runner will operate in STUB mode."
    )


def _find_project_root() -> Path:
    candidate = Path(__file__).resolve()
    for _ in range(10):
        if (candidate / "requirements.txt").exists() or (candidate / "backend").exists():
            return candidate
        candidate = candidate.parent
    return Path(__file__).resolve().parents[5]


PROJECT_ROOT = _find_project_root()
SCENARIOS_DIR = PROJECT_ROOT / "data" / "scenarios"
GENERATED_DIR = PROJECT_ROOT / "data" / "scenarios" / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

SCENARIO_CONFIGS: Dict[str, Path] = {
    "off_peak": SCENARIOS_DIR / "intersection" / "configuration" / "off_peak.sumocfg",
    "peak": SCENARIOS_DIR / "intersection" / "configuration" / "peak.sumocfg",
    "asymmetric": SCENARIOS_DIR / "intersection" / "configuration" / "asymmetric.sumocfg",
    "emergency_priority": SCENARIOS_DIR / "intersection" / "configuration" / "emergency_priority.sumocfg",
    "oversaturated": SCENARIOS_DIR / "intersection" / "configuration" / "oversaturated.sumocfg",
}

JUNCTION_ID = "C"
TL_ID = "C"

APPROACH_EDGES = {
    "NC": "North",
    "SC": "South",
    "EC": "East",
    "WC": "West",
}


@dataclass
class StepMetrics:
    """Per-simulation-step snapshot of traffic state."""
    step: int
    sim_time: float
    vehicle_count: int
    mean_speed: float                   # m/s
    mean_waiting_time: float            # s
    queue_lengths: Dict[str, int]       # approach -> halted vehicle count
    tl_state: str                       # TraCI 16-char state string
    throughput_so_far: int              # cumulative arrived vehicles
    approach_counts: Dict[str, int] = field(default_factory=dict)
    mean_travel_time_s: float = 0.0
    current_phase: str = ""
    green_duration_s: int = 0


@dataclass
class SimulationResults:
    """Aggregated results returned when a simulation run completes."""
    scenario: str
    controller: str
    duration_steps: int
    real_wall_time_s: float
    total_vehicles_inserted: int
    total_throughput: int
    mean_waiting_time_s: float
    mean_queue_length: float            # averaged across all approaches
    mean_speed_ms: float
    per_approach_avg_queue: Dict[str, float]
    per_approach_avg_wait: Dict[str, float]
    per_approach_avg_count: Dict[str, float] = field(default_factory=dict)
    mean_travel_time_s: float = 0.0
    p95_waiting_time_s: float = 0.0
    mean_emergency_wait_s: float = 0.0
    emergency_vehicles_count: int = 0
    step_log: List[StepMetrics] = field(default_factory=list)
    notes: str = ""


class SimulationRunner:
    """Runs a SUMO simulation via TraCI for a given scenario and controller."""

    def __init__(
        self,
        scenario: str = "off_peak",
        controller: str = "fixed_time",
        gui: bool = False,
        max_steps: int = 3600,
        log_every: int = 10,
        seed: Optional[int] = None,
        external_controller=None,
        step_callback: Optional[Callable[[StepMetrics], None]] = None,
    ):
        self.scenario = scenario
        self.controller = controller
        self.gui = gui
        self.max_steps = max_steps
        self.log_every = max(1, log_every)
        self.seed = seed
        self.step_callback = step_callback
        self._stop_event = threading.Event()

        if scenario not in SCENARIO_CONFIGS:
            raise ValueError(
                f"Unknown scenario '{scenario}'. "
                f"Choose from: {list(SCENARIO_CONFIGS.keys())}"
            )

        self.config_path = SCENARIO_CONFIGS[scenario]
        self._ctrl = external_controller or self._load_controller(controller)

    def stop(self) -> None:
        """Request early termination of a running simulation."""
        self._stop_event.set()

    def _load_controller(self, name: str):
        from backend.app.services.controllers.fixed_time import FixedTimeController
        from backend.app.services.controllers.actuated import ActuatedController
        from backend.app.services.controllers.max_pressure import MaxPressureController
        from backend.app.services.controllers.adaptive_priority import AdaptivePriorityController
        from backend.app.services.controllers.dqn_presslight import DQNPressLightController

        controllers = {
            "fixed_time": FixedTimeController,
            "actuated": ActuatedController,
            "max_pressure": MaxPressureController,
            "adaptive": AdaptivePriorityController,
            "dqn": DQNPressLightController,
        }
        if name not in controllers:
            raise ValueError(
                f"Unknown controller '{name}'. "
                f"Choose from: {list(controllers.keys())}"
            )
        return controllers[name](tl_id=TL_ID)

    def _get_queue_lengths(self) -> Dict[str, int]:
        queues: Dict[str, int] = {}
        for edge_id, label in APPROACH_EDGES.items():
            try:
                queues[label] = int(traci.edge.getLastStepHaltingNumber(edge_id))
            except Exception:
                queues[label] = 0
        return queues

    def _get_approach_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for edge_id, label in APPROACH_EDGES.items():
            try:
                counts[label] = int(traci.edge.getLastStepVehicleNumber(edge_id))
            except Exception:
                counts[label] = 0
        return counts

    def _get_per_approach_wait(self) -> Dict[str, float]:
        waits: Dict[str, float] = {}
        for edge_id, label in APPROACH_EDGES.items():
            try:
                veh_ids = traci.edge.getLastStepVehicleIDs(edge_id)
                if veh_ids:
                    waits[label] = sum(
                        traci.vehicle.getAccumulatedWaitingTime(v) for v in veh_ids
                    ) / len(veh_ids)
                else:
                    waits[label] = 0.0
            except Exception:
                waits[label] = 0.0
        return waits

    def _get_mean_waiting_time(self) -> float:
        veh_ids = traci.vehicle.getIDList()
        if not veh_ids:
            return 0.0
        return sum(traci.vehicle.getAccumulatedWaitingTime(v) for v in veh_ids) / len(veh_ids)

    def _get_mean_speed(self) -> float:
        veh_ids = traci.vehicle.getIDList()
        if not veh_ids:
            return 0.0
        return sum(traci.vehicle.getSpeed(v) for v in veh_ids) / len(veh_ids)

    def run(self) -> SimulationResults:
        """Execute the simulation and return aggregated results."""
        if not TRACI_AVAILABLE:
            logger.warning("TraCI unavailable — returning stub simulation results.")
            return self._stub_results()

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"SUMO config not found: {self.config_path}\n"
                "Run data/scenarios/intersection/build_network.py first."
            )

        sumo_binary = "sumo-gui" if self.gui else "sumo"
        sumo_home = os.environ.get("SUMO_HOME", "")
        if sumo_home:
            sumo_bin = Path(sumo_home) / "bin" / (sumo_binary + ".exe")
            if sumo_bin.exists():
                sumo_binary = str(sumo_bin)

        cmd = [sumo_binary, "-c", str(self.config_path), "--no-step-log", "true"]
        if self.seed is not None:
            cmd.extend(["--seed", str(self.seed)])

        logger.info(f"[SimRunner] Starting SUMO: {' '.join(cmd)}")
        wall_start = time.perf_counter()

        step_log: List[StepMetrics] = []
        total_waiting = 0.0
        total_speed = 0.0
        total_queue_sum: Dict[str, int] = {k: 0 for k in APPROACH_EDGES.values()}
        total_count_sum: Dict[str, int] = {k: 0 for k in APPROACH_EDGES.values()}
        total_wait_sum: Dict[str, float] = {k: 0.0 for k in APPROACH_EDGES.values()}
        step_count = 0
        throughput = 0
        vehicles_seen: set = set()
        depart_times: Dict[str, float] = {}
        emergency_vids: set = set()
        travel_times: List[float] = []
        vehicle_max_wait: Dict[str, float] = {}
        emergency_waits: Dict[str, float] = {}

        try:
            traci.start(cmd)
            self._ctrl.on_simulation_start()

            while step_count < self.max_steps and not self._stop_event.is_set():
                traci.simulationStep()
                step_count += 1
                sim_time = float(traci.simulation.getTime())

                for vid in traci.simulation.getDepartedIDList():
                    vehicles_seen.add(vid)
                    depart_times[vid] = sim_time
                    try:
                        if traci.vehicle.getTypeID(vid) == "emergency" or traci.vehicle.getVehicleClass(vid) == "emergency":
                            emergency_vids.add(vid)
                    except Exception:
                        pass

                if step_count % 5 == 0 or emergency_vids:
                    for vid in traci.vehicle.getIDList():
                        try:
                            w_acc = float(traci.vehicle.getAccumulatedWaitingTime(vid))
                            vehicle_max_wait[vid] = max(vehicle_max_wait.get(vid, 0.0), w_acc)
                            if vid in emergency_vids:
                                emergency_waits[vid] = max(emergency_waits.get(vid, 0.0), w_acc)
                        except Exception:
                            pass

                arrived_ids = traci.simulation.getArrivedIDList()
                throughput += len(arrived_ids)
                for vid in arrived_ids:
                    if vid in depart_times:
                        travel_times.append(max(0.0, sim_time - depart_times.pop(vid)))

                if step_count % self.log_every == 0:
                    q = self._get_queue_lengths()
                    ac = self._get_approach_counts()
                    pw = self._get_per_approach_wait()
                    wt = self._get_mean_waiting_time()
                    sp = self._get_mean_speed()
                    vc = traci.vehicle.getIDCount()
                    mean_tt = (
                        sum(travel_times) / len(travel_times) if travel_times else 0.0
                    )

                    try:
                        tl_state = traci.trafficlight.getRedYellowGreenState(TL_ID)
                    except Exception:
                        tl_state = "unknown"

                    ctrl_state = (
                        self._ctrl.get_current_state()
                        if hasattr(self._ctrl, "get_current_state")
                        else {}
                    )
                    current_phase = str(
                        ctrl_state.get("phase_name", ctrl_state.get("phase_index", ""))
                    )
                    green_dur = int(ctrl_state.get("green_duration_s", 0))

                    snap = StepMetrics(
                        step=step_count,
                        sim_time=sim_time,
                        vehicle_count=vc,
                        mean_speed=round(sp, 3),
                        mean_waiting_time=round(wt, 3),
                        queue_lengths=dict(q),
                        tl_state=tl_state,
                        throughput_so_far=throughput,
                        approach_counts=dict(ac),
                        mean_travel_time_s=round(mean_tt, 3),
                        current_phase=current_phase,
                        green_duration_s=green_dur,
                    )
                    step_log.append(snap)
                    if self.step_callback is not None:
                        try:
                            self.step_callback(snap)
                        except Exception:
                            pass

                    total_waiting += wt
                    total_speed += sp
                    for label, cnt in q.items():
                        total_queue_sum[label] += cnt
                    for label, cnt in ac.items():
                        total_count_sum[label] += cnt
                    for label, wval in pw.items():
                        total_wait_sum[label] += wval

                self._ctrl.step(step_count)

                if (
                    traci.simulation.getMinExpectedNumber() == 0
                    and traci.vehicle.getIDCount() == 0
                    and step_count > 60
                ):
                    logger.info("[SimRunner] All vehicles processed — ending early.")
                    break

        finally:
            try:
                if traci.isLoaded():
                    traci.close()
            except Exception:
                pass

        wall_time = time.perf_counter() - wall_start
        log_steps = max(len(step_log), 1)

        per_approach_avg_queue = {
            k: round(v / log_steps, 2) for k, v in total_queue_sum.items()
        }
        per_approach_avg_count = {
            k: round(v / log_steps, 2) for k, v in total_count_sum.items()
        }
        per_approach_avg_wait = {
            k: round(v / log_steps, 2) for k, v in total_wait_sum.items()
        }
        avg_queue_all = round(
            sum(total_queue_sum.values()) / (log_steps * len(total_queue_sum)), 2
        )
        final_mean_tt = round(sum(travel_times) / len(travel_times), 3) if travel_times else 0.0
        import numpy as np
        p95_wait = round(float(np.percentile(list(vehicle_max_wait.values()), 95)), 3) if vehicle_max_wait else 0.0
        mean_emg_wait = round(sum(emergency_waits.values()) / len(emergency_waits), 3) if emergency_waits else 0.0

        return SimulationResults(
            scenario=self.scenario,
            controller=self.controller,
            duration_steps=step_count,
            real_wall_time_s=round(wall_time, 2),
            total_vehicles_inserted=len(vehicles_seen),
            total_throughput=throughput,
            mean_waiting_time_s=round(total_waiting / log_steps, 3),
            mean_queue_length=avg_queue_all,
            mean_speed_ms=round(total_speed / log_steps, 3),
            per_approach_avg_queue=per_approach_avg_queue,
            per_approach_avg_wait=per_approach_avg_wait,
            per_approach_avg_count=per_approach_avg_count,
            mean_travel_time_s=final_mean_tt,
            p95_waiting_time_s=p95_wait,
            mean_emergency_wait_s=mean_emg_wait,
            emergency_vehicles_count=len(emergency_waits),
            step_log=step_log,
            notes=f"Controller={self.controller}, Scenario={self.scenario}",
        )

    def _stub_results(self) -> SimulationResults:
        """Return mock results when SUMO/TraCI is not available."""
        import random
        rng = random.Random(self.seed or 42)
        stub_queues = {
            "off_peak": {"North": 2.1, "South": 2.0, "East": 1.8, "West": 1.9},
            "peak": {"North": 8.4, "South": 8.1, "East": 7.6, "West": 7.9},
            "asymmetric": {"North": 9.2, "South": 2.1, "East": 1.8, "West": 8.8},
        }
        q = stub_queues.get(self.scenario, {k: rng.uniform(1, 5) for k in APPROACH_EDGES.values()})
        return SimulationResults(
            scenario=self.scenario,
            controller=self.controller,
            duration_steps=self.max_steps,
            real_wall_time_s=0.0,
            total_vehicles_inserted=0,
            total_throughput=0,
            mean_waiting_time_s=round(rng.uniform(15, 60), 2),
            mean_queue_length=round(sum(q.values()) / len(q), 2),
            mean_speed_ms=round(rng.uniform(3, 10), 2),
            per_approach_avg_queue=q,
            per_approach_avg_wait={},
            per_approach_avg_count=q,
            mean_travel_time_s=0.0,
            step_log=[],
            notes="STUB: SUMO/TraCI not installed. Install SUMO and set SUMO_HOME.",
        )
