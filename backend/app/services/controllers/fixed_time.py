"""
SignalX — Fixed-Time Signal Controller (M1 Baseline 1)
========================================================
Implements a pre-timed (fixed-cycle) signal controller that follows a
static phase schedule regardless of real-time traffic conditions.

Cycle structure implemented
----------------------------
  Phase 0 : NS Green  — 42 s  (GGGgrrrrGGGgrrrr, permissive lefts)
  Phase 1 : NS Yellow —  3 s  (yyyyrrrryyyyrrrr)
  Phase 2 : All-Red   —  2 s  (rrrrrrrrrrrrrrrr)
  Phase 3 : EW Green  — 42 s  (rrrrGGGgrrrrGGGg, permissive lefts)
  Phase 4 : EW Yellow —  3 s  (rrrryyyyrrrryyyy)
  Phase 5 : All-Red   —  2 s  (rrrrrrrrrrrrrrrr)
  Total cycle length  = 94 s

References
----------
  - Webster, F.V. (1958). Traffic signal settings. Road Research Technical
    Paper No. 39, Road Research Laboratory, UK.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

TRACI_AVAILABLE = False
try:
    import traci
    TRACI_AVAILABLE = True
except ImportError:
    pass


def _is_traci_connected() -> bool:
    """Return True only when TraCI is imported and connected to a running SUMO instance."""
    if not TRACI_AVAILABLE:
        return False
    try:
        return bool(traci.isLoaded())
    except Exception:
        return False


def decode_16char_state(state: str) -> Dict[str, str]:
    """Map a 16-char (or legacy 8-char) SUMO signal state string to per-approach labels."""
    def _char_to_label(c: str) -> str:
        return {"G": "GREEN", "g": "GREEN", "y": "YELLOW", "r": "RED"}.get(c, "UNKNOWN")

    if len(state) >= 16:
        return {
            "North": _char_to_label(state[0]),
            "East":  _char_to_label(state[4]),
            "South": _char_to_label(state[8]),
            "West":  _char_to_label(state[12]),
        }
    if len(state) >= 8:
        return {
            "North": _char_to_label(state[0]),
            "South": _char_to_label(state[2]),
            "East":  _char_to_label(state[4]),
            "West":  _char_to_label(state[6]),
        }
    return {}


# Phase plan: list of (state_string, duration_seconds)
# Network has 16 link indices (4 approaches x 2 lanes x 2 movements each):
#   Indices 0-3  : NC (North approach: right, through, through, permissive left)
#   Indices 4-7  : EC (East approach:  right, through, through, permissive left)
#   Indices 8-11 : SC (South approach: right, through, through, permissive left)
#   Indices 12-15: WC (West approach:  right, through, through, permissive left)
FIXED_PHASE_PLAN: List[Tuple[str, int]] = [
    ("GGGgrrrrGGGgrrrr", 42),   # Phase 0: NS Green
    ("yyyyrrrryyyyrrrr",  3),   # Phase 1: NS Yellow
    ("rrrrrrrrrrrrrrrr",  2),   # Phase 2: All-Red
    ("rrrrGGGgrrrrGGGg", 42),   # Phase 3: EW Green
    ("rrrryyyyrrrryyyy",  3),   # Phase 4: EW Yellow
    ("rrrrrrrrrrrrrrrr",  2),   # Phase 5: All-Red
]

FIXED_PHASE_NAMES = [
    "NS_GREEN", "NS_YELLOW", "ALL_RED_NS",
    "EW_GREEN", "EW_YELLOW", "ALL_RED_EW",
]


class FixedTimeController:
    """
    Fixed-time (pre-timed) signal controller.

    When SUMO is running via TraCI, pushes the active phase state string
    at each phase transition. Otherwise operates cleanly in offline/stub mode.
    """

    def __init__(
        self,
        tl_id: str = "C",
        phase_plan: List[Tuple[str, int]] | None = None,
    ):
        self.tl_id = tl_id
        self.phase_plan = phase_plan or FIXED_PHASE_PLAN
        self._cycle_length = sum(d for _, d in self.phase_plan)

        self._current_phase_idx: int = 0
        self._phase_elapsed: int = 0
        self._total_elapsed: int = 0
        self._last_green_duration: int = 0

        logger.info(
            f"[FixedTime] Initialised. Cycle = {self._cycle_length} s, "
            f"{len(self.phase_plan)} phases."
        )

    def on_simulation_start(self) -> None:
        """Called once after TraCI connects, before the first step."""
        self._current_phase_idx = 0
        self._phase_elapsed = 0
        self._total_elapsed = 0
        self._last_green_duration = 0
        if _is_traci_connected():
            self._apply_phase(0)

    def step(self, sim_step: int) -> None:
        """Advance fixed-time controller by one simulation step."""
        self._total_elapsed = sim_step
        self._phase_elapsed += 1

        _, duration = self.phase_plan[self._current_phase_idx]

        if self._phase_elapsed >= duration:
            if self._current_phase_idx in (0, 3):
                self._last_green_duration = self._phase_elapsed
            self._phase_elapsed = 0
            self._current_phase_idx = (self._current_phase_idx + 1) % len(self.phase_plan)
            if _is_traci_connected():
                self._apply_phase(self._current_phase_idx)

    def _apply_phase(self, phase_idx: int) -> None:
        """Push the phase state string to TraCI."""
        state, _ = self.phase_plan[phase_idx]
        try:
            traci.trafficlight.setRedYellowGreenState(self.tl_id, state)
        except Exception as exc:
            logger.warning(f"[FixedTime] TraCI setRedYellowGreenState failed: {exc}")

    def get_current_state(self) -> dict:
        """Return the current signal state as a dictionary."""
        state_str, duration = self.phase_plan[self._current_phase_idx]
        phase_name = (
            FIXED_PHASE_NAMES[self._current_phase_idx]
            if self._current_phase_idx < len(FIXED_PHASE_NAMES)
            else f"PHASE_{self._current_phase_idx}"
        )
        is_green = self._current_phase_idx in (0, 3)
        return {
            "controller": "fixed_time",
            "phase_index": self._current_phase_idx,
            "phase_name": phase_name,
            "phase_state": state_str,
            "phase_duration_s": duration,
            "phase_elapsed_s": self._phase_elapsed,
            "green_duration_s": self._phase_elapsed if is_green else self._last_green_duration,
            "cycle_length_s": self._cycle_length,
            "total_elapsed_s": self._total_elapsed,
            "approach_states": self._decode_state(state_str),
        }

    @staticmethod
    def _decode_state(state: str) -> dict:
        """Map the 16-char (or legacy 8-char) state string to per-approach labels."""
        return decode_16char_state(state)

    def advance(self, seconds: int = 1) -> dict:
        """Manually advance the controller by N seconds (no SUMO)."""
        for _ in range(seconds):
            self.step(self._total_elapsed + 1)
        return self.get_current_state()

    def reset(self) -> dict:
        """Reset controller to phase 0."""
        self.on_simulation_start()
        return self.get_current_state()
