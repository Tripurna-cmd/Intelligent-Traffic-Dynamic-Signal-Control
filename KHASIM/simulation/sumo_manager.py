"""SUMO/TraCI simulation lifecycle manager."""

import os
import shutil
import sys
from pathlib import Path
from typing import Any


def _ensure_sumo_on_path() -> Path | None:
    """Locate SUMO_HOME and ensure its tools directory is on sys.path."""
    candidate_homes = []
    env_home = os.environ.get("SUMO_HOME")
    if env_home:
        candidate_homes.append(Path(env_home))

    candidate_homes.extend([
        Path(r"C:\Program Files (x86)\Eclipse\Sumo"),
        Path(r"C:\Program Files\Eclipse\Sumo"),
        Path("/usr/share/sumo"),
        Path("/opt/homebrew/opt/sumo/share/sumo"),
    ])

    for home in candidate_homes:
        tools_dir = home / "tools"
        if tools_dir.is_dir():
            if str(tools_dir) not in sys.path:
                sys.path.append(str(tools_dir))
            os.environ.setdefault("SUMO_HOME", str(home))
            return home

    return None


_SUMO_HOME = _ensure_sumo_on_path()

try:
    import traci
except ImportError as exc:  # pragma: no cover - depends on local SUMO install
    traci = None
    _TRACI_IMPORT_ERROR = exc
else:
    _TRACI_IMPORT_ERROR = None


class SumoManager:
    """Manages a SUMO simulation session and exposes TraCI metrics and signal control."""

    DIRECTIONS = ("N", "S", "E", "W")
    DEFAULT_CONFIG = (
        Path(__file__).resolve().parent
        / "advanced"
        / "intersection.sumocfg"
    )

    def __init__(
        self,
        config_path: str | Path | None = None,
        use_gui: bool = False,
        label: str = "default",
        step_length: float = 1.0,
        tl_id: str | None = None,
    ) -> None:
        self.config_path = Path(config_path) if config_path else self.DEFAULT_CONFIG
        self.use_gui = use_gui
        self.label = label
        self.step_length = float(step_length)
        self.tl_id = tl_id
        self.is_running = False
        self.current_step = 0

    def _find_sumo_binary(self) -> str:
        """Resolve the path to the sumo or sumo-gui executable."""
        binary_name = "sumo-gui" if self.use_gui else "sumo"
        resolved = shutil.which(binary_name)
        if resolved:
            return resolved

        if _SUMO_HOME is not None:
            exe_name = f"{binary_name}.exe" if os.name == "nt" else binary_name
            candidate = _SUMO_HOME / "bin" / exe_name
            if candidate.is_file():
                return str(candidate)

        raise FileNotFoundError(
            f"Could not locate '{binary_name}' executable. "
            "Ensure SUMO is installed and SUMO_HOME or PATH is configured."
        )

    def _require_traci(self) -> None:
        if traci is None:
            raise ImportError(
                "TraCI is not available. Ensure SUMO_HOME/tools is accessible or "
                "install the 'traci' Python package."
            ) from _TRACI_IMPORT_ERROR

    def start(self) -> None:
        """Launch SUMO and attach TraCI."""
        self._require_traci()

        if self.is_running:
            return

        if not self.config_path.is_file():
            raise FileNotFoundError(f"SUMO configuration not found: {self.config_path}")

        sumo_binary = self._find_sumo_binary()
        command = [
            sumo_binary,
            "-c",
            str(self.config_path),
            "--step-length",
            str(self.step_length),
            "--no-step-log",
            "true",
            "--seed",
            "42",
        ]

        if self.use_gui:
            command.extend([
                "--start",
                "--delay", "50"
            ])

        traci.start(command, label=self.label)
        self.is_running = True
        self.current_step = 0

        conn = self._conn()
        tl_ids = conn.trafficlight.getIDList()
        if self.tl_id is None:
            if not tl_ids:
                raise RuntimeError("No traffic lights found in the SUMO network.")
            self.tl_id = tl_ids[0]
        elif self.tl_id not in tl_ids:
            raise ValueError(f"Traffic light '{self.tl_id}' not found. Available: {tl_ids}")

    def _conn(self):
        """Return the TraCI connection for this manager's label."""
        self._require_traci()
        if not self.is_running:
            raise RuntimeError("SUMO simulation is not running. Call start() first.")
        return traci.getConnection(self.label)

    def step(self, steps: int = 1) -> int:
        """Advance the simulation by the given number of steps."""
        conn = self._conn()
        for _ in range(steps):
            conn.simulationStep()
            self.current_step += 1
        return self.current_step

    def has_vehicles(self) -> bool:
        """Return True while vehicles remain active or scheduled in the simulation."""
        conn = self._conn()
        return conn.simulation.getMinExpectedNumber() > 0

    def get_direction_state(self, direction: str) -> dict[str, float | int]:
        """Collect traffic metrics for an incoming approach ('N', 'S', 'E', 'W')."""
        conn = self._conn()
        edge_id = f"{direction}_in"
        return {
            "vehicle_count": int(conn.edge.getLastStepVehicleNumber(edge_id)),
            "queue_length": int(conn.edge.getLastStepHaltingNumber(edge_id)),
            "waiting_time": round(float(conn.edge.getWaitingTime(edge_id)), 2),
            "mean_speed": round(float(conn.edge.getLastStepMeanSpeed(edge_id)), 2),
            "occupancy": round(float(conn.edge.getLastStepOccupancy(edge_id)), 2),
        }

    def get_traffic_state(self) -> dict[str, Any]:
        """Collect intersection-wide and per-direction traffic state."""
        conn = self._conn()
        sim_time = round(float(conn.simulation.getTime()), 2)
        current_phase = int(conn.trafficlight.getPhase(self.tl_id))
        phase_state = str(conn.trafficlight.getRedYellowGreenState(self.tl_id))

        directions: dict[str, dict[str, float | int]] = {}
        total_vehicles = 0
        total_queue = 0
        total_waiting_time = 0.0

        for direction in self.DIRECTIONS:
            metrics = self.get_direction_state(direction)
            directions[direction] = metrics
            total_vehicles += int(metrics["vehicle_count"])
            total_queue += int(metrics["queue_length"])
            total_waiting_time += float(metrics["waiting_time"])

        return {
            "step": self.current_step,
            "sim_time": sim_time,
            "tl_id": self.tl_id,
            "current_phase": current_phase,
            "phase_state": phase_state,
            "total_vehicles": total_vehicles,
            "total_queue": total_queue,
            "total_waiting_time": round(total_waiting_time, 2),
            "directions": directions,
        }

    def get_flat_state(self) -> dict[str, Any]:
        """Return a flat dictionary of metrics suitable for CSV logging."""
        state = self.get_traffic_state()
        row: dict[str, Any] = {
            "step": state["step"],
            "sim_time": state["sim_time"],
            "current_phase": state["current_phase"],
            "phase_state": state["phase_state"],
            "total_vehicles": state["total_vehicles"],
            "total_queue": state["total_queue"],
            "total_waiting_time": state["total_waiting_time"],
        }
        for direction, metrics in state["directions"].items():
            row[f"{direction}_vehicles"] = metrics["vehicle_count"]
            row[f"{direction}_queue"] = metrics["queue_length"]
            row[f"{direction}_wait"] = metrics["waiting_time"]
            row[f"{direction}_speed"] = metrics["mean_speed"]
        return row

    def get_state_vector(self) -> list[float]:
        """Return a numeric state vector [queues..., waits..., current_phase] for RL."""
        state = self.get_traffic_state()
        queues = [float(state["directions"][d]["queue_length"]) for d in self.DIRECTIONS]
        waits = [float(state["directions"][d]["waiting_time"]) for d in self.DIRECTIONS]
        return queues + waits + [float(state["current_phase"])]

    def get_signal_state(self) -> dict:
        """Return current signal information."""
        conn = self._conn()
        return {
            "phase": conn.trafficlight.getPhase(
                self.tl_id
            ),
            "state": conn.trafficlight.getRedYellowGreenState(
                self.tl_id
            ),
            "remaining_time": round(
                max(
                    0,
                    conn.trafficlight.getNextSwitch(
                        self.tl_id
                    ) - conn.simulation.getTime()
                ),
                2
            )
        }

    def get_simulation_time(self) -> float:
        """Return current simulation time."""
        return self._conn().simulation.getTime()

    def get_arrived_vehicles(self) -> int:
        """Return vehicles that completed routes this step."""
        return self._conn().simulation.getArrivedNumber()

    def get_phase(self) -> int:
        """Return the current traffic light phase index."""
        return int(self._conn().trafficlight.getPhase(self.tl_id))

    def set_phase(self, phase_index: int) -> None:
        """Switch the traffic light to a specific phase index."""
        self._conn().trafficlight.setPhase(self.tl_id, int(phase_index))

    def set_phase_duration(self, duration: float) -> None:
        """Set remaining duration (in seconds) for the active traffic light phase."""
        self._conn().trafficlight.setPhaseDuration(self.tl_id, float(duration))

    def close(self) -> None:
        """Close the TraCI connection and terminate SUMO."""
        if not self.is_running:
            return
        try:
            conn = traci.getConnection(self.label)
            conn.close(False)
        finally:
            self.is_running = False

    def __enter__(self) -> "SumoManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
