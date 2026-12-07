"""
SignalX — Metric Logger (M1 Deliverable)
==========================================
Collects, stores and exports traffic performance metrics from simulation runs.

Metrics & Units (documented)
----------------------------
  - step               : simulation step index (steps)
  - sim_time_s         : simulation clock time (seconds)
  - vehicle_count      : active vehicles in network (vehicles)
  - count_{n,s,e,w}    : active vehicles on each inbound approach (vehicles)
  - queue_{n,s,e,w}    : halted vehicles (<0.1 m/s) per inbound approach (vehicles)
  - mean_speed_ms      : mean network vehicle speed (m/s)
  - mean_waiting_s     : mean accumulated waiting time of active vehicles (seconds)
  - mean_travel_time_s : mean travel time of arrived/completed vehicles (seconds)
  - throughput         : cumulative vehicles that completed their trip (vehicles)
  - current_phase      : active controller phase label (e.g. NS_GREEN)
  - green_duration_s   : elapsed green time in current phase or last green phase (seconds)
  - tl_state           : TraCI 16-char traffic-light state string
"""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def _find_project_root() -> Path:
    candidate = Path(__file__).resolve()
    for _ in range(10):
        if (candidate / "requirements.txt").exists() or (candidate / "backend").exists():
            return candidate
        candidate = candidate.parent
    return Path(__file__).resolve().parents[4]


PROJECT_ROOT = _find_project_root()
LOG_DIR = PROJECT_ROOT / "evaluation" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


METRIC_UNITS: Dict[str, str] = {
    "step": "step",
    "sim_time_s": "seconds",
    "vehicle_count": "vehicles",
    "count_north": "vehicles",
    "count_south": "vehicles",
    "count_east": "vehicles",
    "count_west": "vehicles",
    "queue_north": "vehicles",
    "queue_south": "vehicles",
    "queue_east": "vehicles",
    "queue_west": "vehicles",
    "mean_speed_ms": "m/s",
    "mean_waiting_s": "seconds",
    "mean_travel_time_s": "seconds",
    "throughput": "vehicles",
    "current_phase": "phase_label",
    "green_duration_s": "seconds",
    "tl_state": "sumo_ryg_string",
}


@dataclass
class MetricRecord:
    """Single time-step metric snapshot."""
    step: int
    sim_time_s: float
    vehicle_count: int
    mean_speed_ms: float
    mean_waiting_s: float
    throughput: int
    count_north: int = 0
    count_south: int = 0
    count_east: int = 0
    count_west: int = 0
    queue_north: int = 0
    queue_south: int = 0
    queue_east: int = 0
    queue_west: int = 0
    mean_travel_time_s: float = 0.0
    current_phase: str = ""
    green_duration_s: int = 0
    tl_state: str = ""


class MetricLogger:
    """Records and persists traffic simulation metrics to JSON and CSV."""

    def __init__(
        self,
        scenario: str,
        controller: str,
        run_id: Optional[str] = None,
        log_dir: Optional[Path] = None,
    ):
        self.scenario = scenario
        self.controller = controller
        self.run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
        self.log_dir = Path(log_dir) if log_dir else LOG_DIR
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.records: List[MetricRecord] = []
        self._start_time = time.perf_counter()

    def record(
        self,
        step: int,
        queue: Dict[str, int],
        waiting: float,
        speed: float,
        throughput: int,
        vehicle_count: int = 0,
        tl_state: str = "",
        approach_counts: Optional[Dict[str, int]] = None,
        mean_travel_time_s: float = 0.0,
        current_phase: str = "",
        green_duration_s: int = 0,
        sim_time_s: Optional[float] = None,
    ) -> None:
        """Append a metric snapshot."""
        ac = approach_counts or {}
        self.records.append(MetricRecord(
            step=step,
            sim_time_s=float(sim_time_s if sim_time_s is not None else step),
            vehicle_count=vehicle_count,
            mean_speed_ms=round(speed, 3),
            mean_waiting_s=round(waiting, 3),
            throughput=throughput,
            count_north=int(ac.get("North", 0)),
            count_south=int(ac.get("South", 0)),
            count_east=int(ac.get("East", 0)),
            count_west=int(ac.get("West", 0)),
            queue_north=int(queue.get("North", 0)),
            queue_south=int(queue.get("South", 0)),
            queue_east=int(queue.get("East", 0)),
            queue_west=int(queue.get("West", 0)),
            mean_travel_time_s=round(mean_travel_time_s, 3),
            current_phase=current_phase,
            green_duration_s=int(green_duration_s),
            tl_state=tl_state,
        ))

    def summary(self) -> dict:
        """Return aggregate summary statistics."""
        if not self.records:
            return {"error": "No records collected."}

        n = len(self.records)
        total_waiting = sum(r.mean_waiting_s for r in self.records)
        total_speed = sum(r.mean_speed_ms for r in self.records)
        total_q = sum(
            r.queue_north + r.queue_south + r.queue_east + r.queue_west
            for r in self.records
        )
        total_c = sum(
            r.count_north + r.count_south + r.count_east + r.count_west
            for r in self.records
        )
        final_throughput = self.records[-1].throughput
        final_travel_time = self.records[-1].mean_travel_time_s

        return {
            "scenario": self.scenario,
            "controller": self.controller,
            "run_id": self.run_id,
            "steps_recorded": n,
            "mean_waiting_time_s": round(total_waiting / n, 3),
            "mean_speed_ms": round(total_speed / n, 3),
            "mean_total_queue": round(total_q / n, 2),
            "mean_approach_count": round(total_c / n, 2),
            "mean_travel_time_s": round(final_travel_time, 3),
            "final_throughput": final_throughput,
            "wall_time_s": round(time.perf_counter() - self._start_time, 2),
        }

    def save(self) -> dict:
        """Persist records as JSON and CSV under evaluation/logs/."""
        prefix = f"{self.scenario}_{self.controller}_{self.run_id}"
        json_path = self.log_dir / f"{prefix}.json"
        csv_path = self.log_dir / f"{prefix}.csv"

        payload = {
            "metadata": {
                "scenario": self.scenario,
                "controller": self.controller,
                "run_id": self.run_id,
                "units": METRIC_UNITS,
            },
            "summary": self.summary(),
            "records": [asdict(r) for r in self.records],
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        if self.records:
            fieldnames = list(asdict(self.records[0]).keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for r in self.records:
                    writer.writerow(asdict(r))

        logger.info(f"[MetricLogger] Saved -> {json_path.name}, {csv_path.name}")
        return {
            "json": str(json_path),
            "csv": str(csv_path),
            "summary": self.summary(),
        }
