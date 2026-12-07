"""
SignalX — Max-Pressure Signal Controller (M1 Baseline 3)
==========================================================
Implements the Max-Pressure (MP) signal control algorithm (Varaiya, 2013).

Mathematical formulation
------------------------
  For each movement m = (upstream_edge, downstream_edge):
    q_m = queue length (halted vehicles) on upstream edge
    d_m = downstream occupancy (vehicles on downstream edge)
    w_m = q_m - d_m

  For each compatible phase p:
    P(p) = sum_{m in p} max(0, w_m)

  Safety timing constraints:
    - Minimum green (`min_green`, default 15 s)
    - Maximum green (`max_green`, default 60 s) to prevent phase starvation
    - Yellow clearance (`yellow_time`, default 3 s) + All-Red (`all_red_time`, default 2 s)
"""

from __future__ import annotations

import logging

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

# Phase codes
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

# Movement -> (upstream_edge, downstream_edge) pairs
NS_MOVEMENTS = [("NC", "CS"), ("SC", "CN")]
EW_MOVEMENTS = [("EC", "CW"), ("WC", "CE")]

STATES = {
    PHASE_NS_GREEN:  "GGGgrrrrGGGgrrrr",
    PHASE_NS_YELLOW: "yyyyrrrryyyyrrrr",
    PHASE_ALL_RED_1: "rrrrrrrrrrrrrrrr",
    PHASE_EW_GREEN:  "rrrrGGGgrrrrGGGg",
    PHASE_EW_YELLOW: "rrrryyyyrrrryyyy",
    PHASE_ALL_RED_2: "rrrrrrrrrrrrrrrr",
}


class MaxPressureController:
    """
    Max-pressure signal controller for a two-phase four-arm intersection.
    """

    def __init__(
        self,
        tl_id: str = "C",
        control_interval: int = 10,
        min_green: int = 15,
        max_green: int = 60,
        yellow_time: int = 3,
        all_red_time: int = 2,
        use_downstream: bool = True,
    ):
        self.tl_id = tl_id
        self.control_interval = control_interval
        self.min_green = min_green
        self.max_green = max_green
        self.yellow_time = yellow_time
        self.all_red_time = all_red_time
        self.use_downstream = use_downstream

        self._phase: int = PHASE_NS_GREEN
        self._timer: int = 0
        self._total: int = 0
        self._last_green_duration: int = 0
        self._last_ns_pressure: float = 0.0
        self._last_ew_pressure: float = 0.0

        logger.info(
            f"[MaxPressure] Initialised. Interval={control_interval}s, "
            f"MinGreen={min_green}s, MaxGreen={max_green}s, Downstream={use_downstream}."
        )

    def on_simulation_start(self) -> None:
        self._phase = PHASE_NS_GREEN
        self._timer = 0
        self._total = 0
        self._last_green_duration = 0
        self._last_ns_pressure = 0.0
        self._last_ew_pressure = 0.0
        if _is_traci_connected():
            self._apply_state()

    def _apply_state(self) -> None:
        try:
            traci.trafficlight.setRedYellowGreenState(self.tl_id, STATES[self._phase])
        except Exception as exc:
            logger.warning(f"[MaxPressure] TraCI error: {exc}")

    def _edge_halting(self, edge: str) -> int:
        if not _is_traci_connected():
            return 0
        try:
            return int(traci.edge.getLastStepHaltingNumber(edge))
        except Exception:
            return 0

    def _edge_occupancy(self, edge: str) -> int:
        if not _is_traci_connected():
            return 0
        try:
            return int(traci.edge.getLastStepVehicleNumber(edge))
        except Exception:
            return 0

    def _compute_pressure(self, movements: list) -> float:
        """
        Compute total phase pressure = sum max(0, upstream_queue - downstream_occupancy).
        """
        pressure = 0.0
        for up_edge, dn_edge in movements:
            q = self._edge_halting(up_edge)
            d = self._edge_occupancy(dn_edge) if self.use_downstream else 0
            pressure += max(0.0, float(q - d))
        return pressure

    def step(self, sim_step: int) -> None:
        """Called every simulation step by SimulationRunner."""
        self._total = sim_step
        self._timer += 1

        if self._phase in (PHASE_NS_GREEN, PHASE_EW_GREEN):
            if self._timer >= self.max_green:
                # Safety anti-starvation cap if opposing approach has waiting demand
                opp_edges = EW_MOVEMENTS if self._phase == PHASE_NS_GREEN else NS_MOVEMENTS
                if any(self._edge_halting(up) > 0 for up, _ in opp_edges) or not _is_traci_connected():
                    self._last_green_duration = self._timer
                    next_y = PHASE_NS_YELLOW if self._phase == PHASE_NS_GREEN else PHASE_EW_YELLOW
                    self._transition(next_y)
                    return

            if self._timer >= self.min_green and self._timer % self.control_interval == 0:
                self._evaluate_switch()

        elif self._phase == PHASE_NS_YELLOW:
            if self._timer >= self.yellow_time:
                self._transition(PHASE_ALL_RED_1)
        elif self._phase == PHASE_ALL_RED_1:
            if self._timer >= self.all_red_time:
                self._transition(PHASE_EW_GREEN)
        elif self._phase == PHASE_EW_YELLOW:
            if self._timer >= self.yellow_time:
                self._transition(PHASE_ALL_RED_2)
        elif self._phase == PHASE_ALL_RED_2:
            if self._timer >= self.all_red_time:
                self._transition(PHASE_NS_GREEN)

    def _evaluate_switch(self) -> None:
        """Compare NS vs EW pressure and switch if opposing pressure is strictly higher."""
        ns_p = self._compute_pressure(NS_MOVEMENTS)
        ew_p = self._compute_pressure(EW_MOVEMENTS)
        self._last_ns_pressure = ns_p
        self._last_ew_pressure = ew_p

        if self._phase == PHASE_NS_GREEN and ew_p > ns_p:
            self._last_green_duration = self._timer
            self._transition(PHASE_NS_YELLOW)
        elif self._phase == PHASE_EW_GREEN and ns_p > ew_p:
            self._last_green_duration = self._timer
            self._transition(PHASE_EW_YELLOW)

    def step_with_traffic_state(self, sim_step: int, traffic_state) -> None:
        """
        Advance controller using an external `StructuredTrafficState` (from M2
        detection/density/noise pipeline) instead of querying TraCI directly.
        """
        self._total = sim_step
        self._timer += 1

        per_app = getattr(traffic_state, "per_approach", {}) or {}
        ns_q = sum(
            float(getattr(per_app.get(a), "queue_approx", 0) or 0)
            for a in ("North", "South")
            if a in per_app
        )
        ew_q = sum(
            float(getattr(per_app.get(a), "queue_approx", 0) or 0)
            for a in ("East", "West")
            if a in per_app
        )
        if self.use_downstream and _is_traci_connected():
            ns_dn = sum(self._edge_occupancy(dn) for _, dn in NS_MOVEMENTS)
            ew_dn = sum(self._edge_occupancy(dn) for _, dn in EW_MOVEMENTS)
            ns_p = max(0.0, ns_q - ns_dn)
            ew_p = max(0.0, ew_q - ew_dn)
        else:
            ns_p, ew_p = ns_q, ew_q

        if self._phase in (PHASE_NS_GREEN, PHASE_EW_GREEN):
            if self._timer >= self.max_green:
                opp_q = ew_q if self._phase == PHASE_NS_GREEN else ns_q
                if opp_q > 0 or not _is_traci_connected():
                    self._last_green_duration = self._timer
                    self._transition(PHASE_NS_YELLOW if self._phase == PHASE_NS_GREEN else PHASE_EW_YELLOW)
                    return

            if self._timer >= self.min_green and self._timer % self.control_interval == 0:
                self._last_ns_pressure = ns_p
                self._last_ew_pressure = ew_p
                if self._phase == PHASE_NS_GREEN and ew_p > ns_p:
                    self._last_green_duration = self._timer
                    self._transition(PHASE_NS_YELLOW)
                elif self._phase == PHASE_EW_GREEN and ns_p > ew_p:
                    self._last_green_duration = self._timer
                    self._transition(PHASE_EW_YELLOW)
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
            "controller": "max_pressure",
            "phase_index": self._phase,
            "phase_name": PHASE_NAMES.get(self._phase, f"PHASE_{self._phase}"),
            "phase_state": state_str,
            "phase_elapsed_s": self._timer,
            "green_duration_s": self._timer if is_green else self._last_green_duration,
            "total_elapsed_s": self._total,
            "last_ns_pressure": self._last_ns_pressure,
            "last_ew_pressure": self._last_ew_pressure,
            "control_interval_s": self.control_interval,
            "min_green_s": self.min_green,
            "max_green_s": self.max_green,
            "approach_states": decode_16char_state(state_str),
        }

    def advance(self, seconds: int = 1) -> dict:
        for _ in range(seconds):
            self.step(self._total + 1)
        return self.get_current_state()

    def reset(self) -> dict:
        self.on_simulation_start()
        return self.get_current_state()
