"""
SignalX — Actuated Signal Controller (M1 Baseline 2)
======================================================
Implements a gap-based full-actuated (vehicle-actuated) controller.

Algorithm
---------
  For the current green phase:
    1. Enforce minimum green (`min_green_ns` / `min_green_ew`).
    2. Monitor virtual stop-bar detection zones (last `detection_zone_m` metres
       of the active inbound edges, plus halted vehicles).
    3. Reset `gap_timer` whenever a vehicle is detected in the active zone;
       otherwise increment `gap_timer` each second.
    4. Terminate green (transition to yellow -> all-red) when:
       - `timer >= max_green` (force-off), OR
       - `timer >= min_green` AND `gap_timer >= passage_time` (gap-out).
"""

from __future__ import annotations

import logging
from typing import List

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

# Phase identifiers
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

NS_EDGES = ["NC", "SC"]
EW_EDGES = ["EC", "WC"]


class ActuatedController:
    """
    Full-actuated gap-based signal controller.
    """

    def __init__(
        self,
        tl_id: str = "C",
        min_green_ns: int = 15,
        max_green_ns: int = 60,
        min_green_ew: int = 15,
        max_green_ew: int = 60,
        yellow_time: int = 3,
        all_red_time: int = 2,
        passage_time: int = 3,
        detection_zone_m: float = 55.0,
    ):
        self.tl_id = tl_id
        self.min_green = {PHASE_NS_GREEN: min_green_ns, PHASE_EW_GREEN: min_green_ew}
        self.max_green = {PHASE_NS_GREEN: max_green_ns, PHASE_EW_GREEN: max_green_ew}
        self.yellow_time = yellow_time
        self.all_red_time = all_red_time
        self.passage_time = passage_time
        self.detection_zone_m = detection_zone_m

        self._phase: int = PHASE_NS_GREEN
        self._timer: int = 0
        self._gap_timer: int = 0
        self._total: int = 0
        self._last_green_duration: int = 0
        self._edge_lengths: dict[str, float] = {}

        # Phase state strings (16-char: NC=0-3, EC=4-7, SC=8-11, WC=12-15; permissive left 'g')
        self._states = {
            PHASE_NS_GREEN:  "GGGgrrrrGGGgrrrr",
            PHASE_NS_YELLOW: "yyyyrrrryyyyrrrr",
            PHASE_ALL_RED_1: "rrrrrrrrrrrrrrrr",
            PHASE_EW_GREEN:  "rrrrGGGgrrrrGGGg",
            PHASE_EW_YELLOW: "rrrryyyyrrrryyyy",
            PHASE_ALL_RED_2: "rrrrrrrrrrrrrrrr",
        }

        logger.info(
            f"[Actuated] Initialised. NS green {min_green_ns}-{max_green_ns}s, "
            f"EW green {min_green_ew}-{max_green_ew}s, passage={passage_time}s."
        )

    def on_simulation_start(self) -> None:
        self._phase = PHASE_NS_GREEN
        self._timer = 0
        self._gap_timer = 0
        self._total = 0
        self._last_green_duration = 0
        self._edge_lengths.clear()
        if _is_traci_connected():
            self._apply_state()

    def _apply_state(self) -> None:
        try:
            traci.trafficlight.setRedYellowGreenState(
                self.tl_id, self._states[self._phase]
            )
        except Exception as exc:
            logger.warning(f"[Actuated] TraCI error: {exc}")

    def _get_edge_length(self, edge: str) -> float:
        if edge in self._edge_lengths:
            return self._edge_lengths[edge]
        try:
            length = float(traci.lane.getLength(f"{edge}_0"))
        except Exception:
            length = 189.6
        self._edge_lengths[edge] = length
        return length

    def _vehicles_in_detection_zone(self, edges: List[str]) -> int:
        """
        Count vehicles in the virtual stop-bar detection zone (within
        `detection_zone_m` of the stop bar) or halted on the approach.
        """
        if not _is_traci_connected():
            return 0
        detected = 0
        for edge in edges:
            try:
                halted = traci.edge.getLastStepHaltingNumber(edge)
                edge_len = self._get_edge_length(edge)
                threshold_pos = max(0.0, edge_len - self.detection_zone_m)
                in_zone = 0
                for veh_id in traci.edge.getLastStepVehicleIDs(edge):
                    if traci.vehicle.getLanePosition(veh_id) >= threshold_pos:
                        in_zone += 1
                detected += max(int(halted), in_zone)
            except Exception:
                pass
        return detected

    def step(self, sim_step: int) -> None:
        """Called every simulation step by SimulationRunner."""
        self._total = sim_step
        self._timer += 1

        if self._phase == PHASE_NS_GREEN:
            self._handle_green_phase(NS_EDGES, PHASE_NS_GREEN, PHASE_NS_YELLOW)
        elif self._phase == PHASE_NS_YELLOW:
            if self._timer >= self.yellow_time:
                self._transition_to(PHASE_ALL_RED_1)
        elif self._phase == PHASE_ALL_RED_1:
            if self._timer >= self.all_red_time:
                self._transition_to(PHASE_EW_GREEN)
        elif self._phase == PHASE_EW_GREEN:
            self._handle_green_phase(EW_EDGES, PHASE_EW_GREEN, PHASE_EW_YELLOW)
        elif self._phase == PHASE_EW_YELLOW:
            if self._timer >= self.yellow_time:
                self._transition_to(PHASE_ALL_RED_2)
        elif self._phase == PHASE_ALL_RED_2:
            if self._timer >= self.all_red_time:
                self._transition_to(PHASE_NS_GREEN)

    def _handle_green_phase(self, edges: List[str], green_phase: int, yellow_phase: int) -> None:
        """Extend or terminate a green phase based on stop-bar detection gap-out."""
        min_g = self.min_green[green_phase]
        max_g = self.max_green[green_phase]

        present = self._vehicles_in_detection_zone(edges)
        if present > 0:
            self._gap_timer = 0
        else:
            self._gap_timer += 1

        if self._timer >= max_g:
            self._last_green_duration = self._timer
            self._transition_to(yellow_phase)
        elif self._timer >= min_g and self._gap_timer >= self.passage_time:
            self._last_green_duration = self._timer
            self._transition_to(yellow_phase)

    def _transition_to(self, new_phase: int) -> None:
        self._phase = new_phase
        self._timer = 0
        self._gap_timer = 0
        if _is_traci_connected():
            self._apply_state()

    def get_current_state(self) -> dict:
        state_str = self._states.get(self._phase, "unknown")
        is_green = self._phase in (PHASE_NS_GREEN, PHASE_EW_GREEN)
        return {
            "controller": "actuated",
            "phase_index": self._phase,
            "phase_name": PHASE_NAMES.get(self._phase, f"PHASE_{self._phase}"),
            "phase_state": state_str,
            "phase_elapsed_s": self._timer,
            "green_duration_s": self._timer if is_green else self._last_green_duration,
            "gap_timer_s": self._gap_timer,
            "passage_time_s": self.passage_time,
            "total_elapsed_s": self._total,
            "ns_min_green": self.min_green[PHASE_NS_GREEN],
            "ns_max_green": self.max_green[PHASE_NS_GREEN],
            "ew_min_green": self.min_green[PHASE_EW_GREEN],
            "ew_max_green": self.max_green[PHASE_EW_GREEN],
            "approach_states": decode_16char_state(state_str),
        }

    def advance(self, seconds: int = 1) -> dict:
        for _ in range(seconds):
            self.step(self._total + 1)
        return self.get_current_state()

    def reset(self) -> dict:
        self.on_simulation_start()
        return self.get_current_state()
