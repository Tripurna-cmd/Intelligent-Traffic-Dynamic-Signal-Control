"""
SignalX — Adaptive Density & Priority-Aware Signal Controller (M4)
==================================================================
Implements Module M4 (submodules 4.1, 4.2, 4.3, 4.5):
  4.1 Density-proportional & pressure-weighted green allocation
  4.2 Time-of-day schedules + location priority zone weights
  4.3 Safety constraints:
      - min_green_s
      - pedestrian_min_s (enforces effective green floor >= pedestrian crossing minimum)
      - max_green_s
      - yellow_time (3 s) + all_red_time (2 s) clearance
      - anti_starvation_max_red_s (forces phase service if opposing phase waits too long)
  4.5 Scoped emergency-vehicle preemption rule (toggleable for M5.5 ablation)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from backend.app.services.controllers.fixed_time import (
    _is_traci_connected,
    decode_16char_state,
)

logger = logging.getLogger(__name__)

TRACI_AVAILABLE = False
try:
    import traci
    TRACI_AVAILABLE = True
except ImportError:
    pass

PHASE_NS_GREEN  = 0
PHASE_NS_YELLOW = 1
PHASE_ALL_RED_1 = 2
PHASE_EW_GREEN  = 3
PHASE_EW_YELLOW = 4
PHASE_ALL_RED_2 = 5

PHASE_NAMES = {
    PHASE_NS_GREEN:  "NS_GREEN",
    PHASE_NS_YELLOW: "NS_YELLOW",
    PHASE_ALL_RED_1: "ALL_RED_NS",
    PHASE_EW_GREEN:  "EW_GREEN",
    PHASE_EW_YELLOW: "EW_YELLOW",
    PHASE_ALL_RED_2: "ALL_RED_EW",
}

STATES = {
    PHASE_NS_GREEN:  "GGGgrrrrGGGgrrrr",
    PHASE_NS_YELLOW: "yyyyrrrryyyyrrrr",
    PHASE_ALL_RED_1: "rrrrrrrrrrrrrrrr",
    PHASE_EW_GREEN:  "rrrrGGGgrrrrGGGg",
    PHASE_EW_YELLOW: "rrrryyyyrrrryyyy",
    PHASE_ALL_RED_2: "rrrrrrrrrrrrrrrr",
}

NS_EDGES = ["NC", "SC"]
EW_EDGES = ["EC", "WC"]
EDGE_TO_APPROACH = {"NC": "North", "SC": "South", "EC": "East", "WC": "West"}

TIME_OF_DAY_PROFILES: Dict[str, Dict[str, float]] = {
    "default":      {"ns_bias": 1.0,  "ew_bias": 1.0,  "base_cycle_green": 30.0},
    "morning_peak": {"ns_bias": 1.25, "ew_bias": 1.05, "base_cycle_green": 38.0},
    "midday":       {"ns_bias": 1.0,  "ew_bias": 1.0,  "base_cycle_green": 26.0},
    "evening_peak": {"ns_bias": 1.05, "ew_bias": 1.25, "base_cycle_green": 38.0},
    "night":        {"ns_bias": 0.9,  "ew_bias": 0.9,  "base_cycle_green": 20.0},
}


class AdaptivePriorityController:
    """
    Adaptive density-proportional signal controller with safety constraints,
    time-of-day scheduling, location priority zones, and emergency preemption.
    """

    def __init__(
        self,
        tl_id: str = "C",
        min_green: int = 12,
        pedestrian_min_s: int = 15,
        max_green: int = 60,
        yellow_time: int = 3,
        all_red_time: int = 2,
        anti_starvation_s: int = 70,
        priority_enabled: bool = True,
        max_preemption_s: int = 35,
        time_of_day: str = "default",
        zone_weights: Optional[Dict[str, float]] = None,
    ):
        self.tl_id = tl_id
        self.min_green = int(min_green)
        self.pedestrian_min_s = int(pedestrian_min_s)
        self.effective_min_green = max(self.min_green, self.pedestrian_min_s)
        self.max_green = max(self.effective_min_green + 5, int(max_green))
        self.yellow_time = int(yellow_time)
        self.all_red_time = int(all_red_time)
        self.anti_starvation_s = int(anti_starvation_s)
        self.priority_enabled = bool(priority_enabled)
        self.max_preemption_s = int(max_preemption_s)
        self.time_of_day = time_of_day if time_of_day in TIME_OF_DAY_PROFILES else "default"
        self.zone_weights = zone_weights or {
            "North": 1.15,  # e.g., hospital / arterial priority corridor
            "South": 1.0,
            "East":  1.0,
            "West":  1.10,  # e.g., transit corridor
        }

        self._phase: int = PHASE_NS_GREEN
        self._timer: int = 0
        self._total: int = 0
        self._last_green_duration: int = 0
        self._ns_red_wait: int = 0
        self._ew_red_wait: int = 0
        self._allocated_green_s: int = self.effective_min_green
        self._preemption_active: bool = False
        self._preemption_count: int = 0
        self._last_emergency_approach: Optional[str] = None

    def on_simulation_start(self) -> None:
        self._phase = PHASE_NS_GREEN
        self._timer = 0
        self._total = 0
        self._last_green_duration = 0
        self._ns_red_wait = 0
        self._ew_red_wait = 0
        self._allocated_green_s = self.effective_min_green
        self._preemption_active = False
        self._preemption_count = 0
        self._last_emergency_approach = None
        if _is_traci_connected():
            self._apply_state()

    def _apply_state(self) -> None:
        try:
            traci.trafficlight.setRedYellowGreenState(self.tl_id, STATES[self._phase])
        except Exception as exc:
            logger.warning(f"[AdaptivePriority] TraCI error: {exc}")

    def _collect_edge_state(self) -> tuple[Dict[str, float], Dict[str, bool]]:
        """Return weighted demand scores per approach and emergency presence per phase."""
        scores: Dict[str, float] = {"North": 0.0, "South": 0.0, "East": 0.0, "West": 0.0}
        emg = {"NS": False, "EW": False}

        if not _is_traci_connected():
            return scores, emg

        for edge, app in EDGE_TO_APPROACH.items():
            try:
                halted = float(traci.edge.getLastStepHaltingNumber(edge))
                veh_ids = traci.edge.getLastStepVehicleIDs(edge)
                total = float(len(veh_ids))
                # Combine halted queue and moving demand
                raw_score = halted * 1.5 + max(0.0, total - halted) * 0.6
                scores[app] = raw_score * self.zone_weights.get(app, 1.0)

                if self.priority_enabled:
                    for vid in veh_ids:
                        vtype = traci.vehicle.getTypeID(vid)
                        vclass = traci.vehicle.getVehicleClass(vid)
                        if vtype == "emergency" or vclass == "emergency":
                            if edge in NS_EDGES:
                                emg["NS"] = True
                            else:
                                emg["EW"] = True
                            self._last_emergency_approach = app
            except Exception:
                pass
        return scores, emg

    def _compute_allocated_green(self, scores: Dict[str, float]) -> tuple[int, float, float]:
        """Compute density-proportional target green duration for current green phase."""
        prof = TIME_OF_DAY_PROFILES[self.time_of_day]
        ns_score = (scores["North"] + scores["South"]) * prof["ns_bias"]
        ew_score = (scores["East"] + scores["West"]) * prof["ew_bias"]
        total = ns_score + ew_score

        if total <= 0.0:
            return self.effective_min_green, ns_score, ew_score

        active_score = ns_score if self._phase == PHASE_NS_GREEN else ew_score
        share = active_score / total
        budget = prof["base_cycle_green"] * 1.6
        target = int(round(max(self.effective_min_green, min(self.max_green, share * budget))))
        return target, ns_score, ew_score

    def step(self, sim_step: int) -> None:
        self._total = sim_step
        self._timer += 1

        scores, emg = self._collect_edge_state()
        if self._phase == PHASE_NS_GREEN:
            self._ew_red_wait += 1
            self._ns_red_wait = 0
        elif self._phase == PHASE_EW_GREEN:
            self._ns_red_wait += 1
            self._ew_red_wait = 0
        else:
            self._ns_red_wait += 1
            self._ew_red_wait += 1

        if self._phase in (PHASE_NS_GREEN, PHASE_EW_GREEN):
            is_ns = self._phase == PHASE_NS_GREEN
            active_emg = emg["NS"] if is_ns else emg["EW"]
            opp_emg = emg["EW"] if is_ns else emg["NS"]
            opp_red_wait = self._ew_red_wait if is_ns else self._ns_red_wait
            next_yellow = PHASE_NS_YELLOW if is_ns else PHASE_EW_YELLOW

            target_g, ns_score, ew_score = self._compute_allocated_green(scores)
            self._allocated_green_s = target_g

            # Rule 1 (4.5): Scoped Emergency Priority Preemption (after safe pedestrian min)
            if self.priority_enabled and opp_emg and not active_emg:
                if self._timer >= self.effective_min_green:
                    self._preemption_active = True
                    self._preemption_count += 1
                    self._last_green_duration = self._timer
                    self._transition(next_yellow)
                    return

            # Hold green while emergency vehicle is clearing active approach (up to max_preemption_s)
            if self.priority_enabled and active_emg and self._timer < max(self.max_green, self.max_preemption_s):
                self._preemption_active = True
                return
            self._preemption_active = False

            # Rule 2 (4.3): Hard max_green safety limit
            if self._timer >= self.max_green:
                self._last_green_duration = self._timer
                self._transition(next_yellow)
                return

            # Rule 3 (4.3): Anti-starvation force switch when opposing approach has demand
            opp_score = ew_score if is_ns else ns_score
            if opp_red_wait >= self.anti_starvation_s and opp_score > 0 and self._timer >= self.effective_min_green:
                self._last_green_duration = self._timer
                self._transition(next_yellow)
                return

            # Rule 4 (4.1): Density-proportional adaptive switch once effective_min_green is met
            if self._timer >= self.effective_min_green:
                active_score = ns_score if is_ns else ew_score
                if active_score <= 0.0 and opp_score > 0.0:
                    self._last_green_duration = self._timer
                    self._transition(next_yellow)
                elif self._timer >= target_g and opp_score > active_score * 0.75:
                    self._last_green_duration = self._timer
                    self._transition(next_yellow)

        elif self._phase == PHASE_NS_YELLOW and self._timer >= self.yellow_time:
            self._transition(PHASE_ALL_RED_1)
        elif self._phase == PHASE_ALL_RED_1 and self._timer >= self.all_red_time:
            self._transition(PHASE_EW_GREEN)
        elif self._phase == PHASE_EW_YELLOW and self._timer >= self.yellow_time:
            self._transition(PHASE_ALL_RED_2)
        elif self._phase == PHASE_ALL_RED_2 and self._timer >= self.all_red_time:
            self._transition(PHASE_NS_GREEN)

    def _transition(self, new_phase: int) -> None:
        self._phase = new_phase
        self._timer = 0
        if _is_traci_connected():
            self._apply_state()

    def get_current_state(self) -> dict:
        state_str = STATES.get(self._phase, "unknown")
        is_green = self._phase in (PHASE_NS_GREEN, PHASE_EW_GREEN)
        return {
            "controller": "adaptive",
            "phase_index": self._phase,
            "phase_name": PHASE_NAMES.get(self._phase, f"PHASE_{self._phase}"),
            "phase_state": state_str,
            "phase_elapsed_s": self._timer,
            "green_duration_s": self._timer if is_green else self._last_green_duration,
            "allocated_green_s": self._allocated_green_s,
            "total_elapsed_s": self._total,
            "pedestrian_min_s": self.pedestrian_min_s,
            "effective_min_green_s": self.effective_min_green,
            "max_green_s": self.max_green,
            "anti_starvation_s": self.anti_starvation_s,
            "priority_enabled": self.priority_enabled,
            "preemption_active": self._preemption_active,
            "preemption_count": self._preemption_count,
            "last_emergency_approach": self._last_emergency_approach,
            "time_of_day": self.time_of_day,
            "approach_states": decode_16char_state(state_str),
        }

    def advance(self, seconds: int = 1) -> dict:
        for _ in range(seconds):
            self.step(self._total + 1)
        return self.get_current_state()

    def reset(self) -> dict:
        self.on_simulation_start()
        return self.get_current_state()
