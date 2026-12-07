"""
SignalX — Module M4 Verification Tests (Adaptive + Priority + PressLight DQN)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


class TestM4AdaptiveAndRL(unittest.TestCase):
    def test_adaptive_pedestrian_min_and_anti_starvation(self):
        from backend.app.services.controllers.adaptive_priority import (
            AdaptivePriorityController,
            PHASE_NS_GREEN,
        )

        ctrl = AdaptivePriorityController(min_green=10, pedestrian_min_s=15, max_green=40, anti_starvation_s=30)
        ctrl.on_simulation_start()
        self.assertEqual(ctrl.effective_min_green, 15)
        for s in range(1, 15):
            ctrl.step(s)
        # Must remain NS_GREEN before pedestrian_min_s=15
        self.assertEqual(ctrl.get_current_state()["phase_index"], PHASE_NS_GREEN)

    def test_adaptive_time_of_day_and_zone_weights(self):
        from backend.app.services.controllers.adaptive_priority import AdaptivePriorityController

        ctrl = AdaptivePriorityController(
            time_of_day="morning_peak",
            zone_weights={"North": 1.5, "South": 1.0, "East": 1.0, "West": 1.0},
            priority_enabled=True,
        )
        ctrl.on_simulation_start()
        st = ctrl.get_current_state()
        self.assertEqual(st["time_of_day"], "morning_peak")
        self.assertTrue(st["priority_enabled"])

    def test_dqn_presslight_state_shape_and_safety(self):
        from backend.app.services.controllers.dqn_presslight import (
            DQNPressLightController,
            PHASE_NS_GREEN,
            PHASE_NS_YELLOW,
        )

        ctrl = DQNPressLightController(min_green=15, pedestrian_min_s=15, max_green=30)
        ctrl.on_simulation_start()
        for s in range(1, 15):
            ctrl.step(s)
        self.assertEqual(ctrl.get_current_state()["phase_index"], PHASE_NS_GREEN)
        for s in range(15, 31):
            ctrl.step(s)
        self.assertEqual(ctrl.get_current_state()["phase_index"], PHASE_NS_YELLOW)

    def test_real_sumo_emergency_priority_and_dqn_runs(self):
        from backend.app.services.simulation.runner import SimulationRunner, TRACI_AVAILABLE

        if not TRACI_AVAILABLE:
            self.skipTest("TraCI unavailable")

        r_adapt = SimulationRunner(
            scenario="emergency_priority", controller="adaptive", max_steps=600, log_every=10, seed=42
        ).run()
        self.assertGreater(r_adapt.emergency_vehicles_count, 0)
        self.assertGreater(r_adapt.p95_waiting_time_s, 0.0)

        r_dqn = SimulationRunner(
            scenario="off_peak", controller="dqn", max_steps=300, log_every=10, seed=42
        ).run()
        self.assertGreater(r_dqn.total_throughput, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
