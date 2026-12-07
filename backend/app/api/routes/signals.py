"""
SignalX — Signal Control API Routes
=====================================
Provides RESTful endpoints for all three M1 baseline signal controllers.

Endpoints
---------
  GET  /api/signals/                  — Get current state of active controller
  POST /api/signals/controller        — Switch active controller
  POST /api/signals/advance           — Advance active controller N seconds
  POST /api/signals/reset             — Reset active controller to phase 0
  GET  /api/signals/fixed_time/state  — Fixed-time controller state
  GET  /api/signals/actuated/state    — Actuated controller state
  GET  /api/signals/max_pressure/state — Max-pressure controller state
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query

from backend.app.services.controllers.fixed_time   import FixedTimeController
from backend.app.services.controllers.actuated     import ActuatedController
from backend.app.services.controllers.max_pressure import MaxPressureController
from backend.app.services.controllers.adaptive_priority import AdaptivePriorityController
from backend.app.services.controllers.dqn_presslight import DQNPressLightController

router = APIRouter()

# ---------------------------------------------------------------------------
# Global controller instances (in-memory state for the backend session)
# ---------------------------------------------------------------------------
_fixed   = FixedTimeController(tl_id="C")
_fixed.on_simulation_start()

_actuated = ActuatedController(tl_id="C")
_actuated.on_simulation_start()

_max_pressure = MaxPressureController(tl_id="C")
_max_pressure.on_simulation_start()

_adaptive = AdaptivePriorityController(tl_id="C")
_adaptive.on_simulation_start()

_dqn = DQNPressLightController(tl_id="C")
_dqn.on_simulation_start()

_CONTROLLERS = {
    "fixed_time":   _fixed,
    "actuated":     _actuated,
    "max_pressure": _max_pressure,
    "adaptive":     _adaptive,
    "dqn":          _dqn,
}
_active_controller_name: str = "fixed_time"


def _active() -> object:
    return _CONTROLLERS[_active_controller_name]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@router.get("/")
def get_signal_state():
    """Return the current state of the active signal controller."""
    ctrl = _active()
    return {
        "active_controller": _active_controller_name,
        "state": ctrl.get_current_state(),
        "available_controllers": list(_CONTROLLERS.keys()),
    }


@router.post("/controller")
def set_controller(
    name: Literal["fixed_time", "actuated", "max_pressure", "adaptive", "dqn"] = Query(
        ..., description="Controller to activate"
    )
):
    """Switch the active signal controller."""
    global _active_controller_name
    _active_controller_name = name
    ctrl = _active()
    return {
        "message": f"Controller switched to '{name}'.",
        "state":   ctrl.get_current_state(),
    }


@router.post("/advance")
def advance_controller(
    seconds: int = Query(1, ge=1, le=120, description="Seconds to advance")
):
    """Advance the active signal controller by N seconds (without SUMO)."""
    ctrl = _active()
    state = ctrl.advance(seconds)
    return {
        "advanced_seconds": seconds,
        "controller": _active_controller_name,
        "state": state,
    }


@router.post("/reset")
def reset_controller():
    """Reset the active signal controller to phase 0."""
    ctrl = _active()
    state = ctrl.reset()
    return {
        "message":    "Controller reset to phase 0.",
        "controller": _active_controller_name,
        "state":      state,
    }


@router.get("/fixed_time/state")
def fixed_time_state():
    return _fixed.get_current_state()


@router.get("/actuated/state")
def actuated_state():
    return _actuated.get_current_state()


@router.get("/max_pressure/state")
def max_pressure_state():
    return _max_pressure.get_current_state()


@router.get("/adaptive/state")
def adaptive_state():
    return _adaptive.get_current_state()


@router.get("/dqn/state")
def dqn_state():
    return _dqn.get_current_state()
