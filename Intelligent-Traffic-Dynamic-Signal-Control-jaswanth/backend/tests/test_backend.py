"""
SignalX — Backend Test Suite
==============================
Tests all three baseline controllers, the metric logger,
and the detection pipeline in STUB mode (no SUMO required).

Run with:
    python -m pytest backend/tests/test_backend.py -v
    OR
    python backend/tests/test_backend.py
"""

from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Controller Tests
# ---------------------------------------------------------------------------
class TestFixedTimeController(unittest.TestCase):
    """Unit tests for the Fixed-Time signal controller."""

    def setUp(self):
        from backend.app.services.controllers.fixed_time import FixedTimeController
        self.ctrl = FixedTimeController(tl_id="C")
        self.ctrl.on_simulation_start()

    def test_initial_state(self):
        state = self.ctrl.get_current_state()
        self.assertEqual(state["controller"], "fixed_time")
        self.assertEqual(state["phase_index"], 0)
        self.assertIn("GGGgrrrr", state["phase_state"])
        print(f"  ✅ initial state: {state['phase_state']}")

    def test_phase_transitions(self):
        """After 42 steps the controller should move to phase 1 (yellow)."""
        for i in range(42):
            self.ctrl.step(i + 1)
        state = self.ctrl.get_current_state()
        self.assertEqual(state["phase_index"], 1, "Should be NS Yellow after 42 steps")
        self.assertIn("yyyy", state["phase_state"])
        print(f"  ✅ after 42 steps: phase={state['phase_index']} state={state['phase_state']}")

    def test_full_cycle(self):
        """After 94 steps the controller should return to phase 0."""
        for i in range(94):
            self.ctrl.step(i + 1)
        state = self.ctrl.get_current_state()
        self.assertEqual(state["phase_index"], 0, "Full cycle should return to phase 0")
        print(f"  ✅ full 94-step cycle: phase={state['phase_index']}")

    def test_advance_method(self):
        state = self.ctrl.advance(10)
        self.assertIsInstance(state, dict)
        print(f"  ✅ advance(10): phase_elapsed={state['phase_elapsed_s']}")

    def test_reset(self):
        self.ctrl.advance(50)
        state = self.ctrl.reset()
        self.assertEqual(state["phase_index"], 0)
        print(f"  ✅ reset: phase_index=0")

    def test_cycle_length(self):
        from backend.app.services.controllers.fixed_time import FIXED_PHASE_PLAN
        total = sum(d for _, d in FIXED_PHASE_PLAN)
        self.assertEqual(total, 94)
        print(f"  ✅ cycle_length={total}s")

    def test_no_conflicting_greens(self):
        """NS and EW movements should never both be green.

        Link index mapping (16-char state string):
          0-3  : NC (North approach)
          4-7  : EC (East approach)
          8-11 : SC (South approach)
          12-15: WC (West approach)

        NS phase = indices {0,1,2,3,8,9,10,11}
        EW phase = indices {4,5,6,7,12,13,14,15}
        """
        NS_INDICES = [0, 1, 2, 3, 8, 9, 10, 11]
        EW_INDICES = [4, 5, 6, 7, 12, 13, 14, 15]
        for i in range(94):
            self.ctrl.step(i + 1)
            state = self.ctrl.get_current_state()
            s = state["phase_state"]
            if len(s) == 16:
                ns_green = any(s[idx] in ("G", "g") for idx in NS_INDICES)
                ew_green = any(s[idx] in ("G", "g") for idx in EW_INDICES)
            else:
                # Legacy 8-char state: first 4 = NS, last 4 = EW
                ns_green = any(c in ("G", "g") for c in s[:4])
                ew_green = any(c in ("G", "g") for c in s[4:])
            self.assertFalse(
                ns_green and ew_green,
                f"Conflicting greens at step {i+1}: state={s}"
            )
        print(f"  ✅ no conflicting greens in full 94-step cycle")


class TestActuatedController(unittest.TestCase):
    """Unit tests for the Actuated signal controller."""

    def setUp(self):
        from backend.app.services.controllers.actuated import ActuatedController
        self.ctrl = ActuatedController(tl_id="C")
        self.ctrl.on_simulation_start()

    def test_initial_state(self):
        state = self.ctrl.get_current_state()
        self.assertEqual(state["controller"], "actuated")
        self.assertEqual(state["phase_index"], 0)
        print(f"  ✅ actuated initial: phase={state['phase_index']}")

    def test_min_green_respected(self):
        """Should not switch before min_green (15 steps default)."""
        for i in range(14):
            self.ctrl.step(i + 1)
        state = self.ctrl.get_current_state()
        self.assertEqual(state["phase_index"], 0, "Should still be in NS Green before min_green")
        print(f"  ✅ min_green respected: still phase 0 at step 14")

    def test_max_green_forces_switch(self):
        """After max_green steps (60) with no SUMO, should switch."""
        for i in range(65):
            self.ctrl.step(i + 1)
        state = self.ctrl.get_current_state()
        # Phase should have moved beyond NS Green by now
        self.assertGreater(state["phase_index"], 0)
        print(f"  ✅ max_green triggers switch: phase={state['phase_index']}")

    def test_reset(self):
        self.ctrl.advance(30)
        state = self.ctrl.reset()
        self.assertEqual(state["phase_index"], 0)
        print(f"  ✅ actuated reset: phase_index=0")


class TestMaxPressureController(unittest.TestCase):
    """Unit tests for the Max-Pressure signal controller."""

    def setUp(self):
        from backend.app.services.controllers.max_pressure import MaxPressureController
        self.ctrl = MaxPressureController(tl_id="C", control_interval=10, min_green=10)
        self.ctrl.on_simulation_start()

    def test_initial_state(self):
        state = self.ctrl.get_current_state()
        self.assertEqual(state["controller"], "max_pressure")
        self.assertEqual(state["phase_index"], 0)
        print(f"  ✅ max_pressure initial: phase={state['phase_index']}")

    def test_control_interval(self):
        self.assertEqual(self.ctrl.control_interval, 10)
        print(f"  ✅ control_interval=10")

    def test_advance_works(self):
        state = self.ctrl.advance(15)
        self.assertIsInstance(state, dict)
        print(f"  ✅ max_pressure advance(15): phase={state['phase_index']}")

    def test_reset(self):
        self.ctrl.advance(20)
        state = self.ctrl.reset()
        self.assertEqual(state["phase_index"], 0)
        print(f"  ✅ max_pressure reset: phase_index=0")


# ---------------------------------------------------------------------------
# Metric Logger Tests
# ---------------------------------------------------------------------------
class TestMetricLogger(unittest.TestCase):
    """Unit tests for the MetricLogger."""

    def test_record_and_summary(self):
        from backend.app.services.simulation.metric_logger import MetricLogger
        log = MetricLogger(scenario="off_peak", controller="fixed_time", run_id="test001")

        for step in range(10, 110, 10):
            log.record(
                step=step,
                queue={"North": 2, "South": 3, "East": 1, "West": 2},
                waiting=12.5,
                speed=6.0,
                throughput=step // 10,
                vehicle_count=20,
                tl_state="GGGGrrrr",
            )

        self.assertEqual(len(log.records), 10)
        summary = log.summary()
        self.assertEqual(summary["scenario"], "off_peak")
        self.assertEqual(summary["controller"], "fixed_time")
        self.assertAlmostEqual(summary["mean_waiting_time_s"], 12.5)
        self.assertAlmostEqual(summary["mean_speed_ms"], 6.0)
        print(f"  ✅ metric_logger: {len(log.records)} records, mean_wait={summary['mean_waiting_time_s']}s")

    def test_save_json_csv(self):
        from backend.app.services.simulation.metric_logger import MetricLogger, LOG_DIR
        log = MetricLogger(scenario="peak", controller="actuated", run_id="test_save")
        log.record(
            step=10, queue={"North": 5}, waiting=20.0,
            speed=4.0, throughput=5, vehicle_count=15
        )
        saved = log.save()
        self.assertIn("json", saved)
        self.assertIn("csv",  saved)
        self.assertTrue(Path(saved["json"]).exists())
        self.assertTrue(Path(saved["csv"]).exists())
        print(f"  ✅ saved: {Path(saved['json']).name}")


# ---------------------------------------------------------------------------
# Vehicle Detector Tests (STUB mode)
# ---------------------------------------------------------------------------
class TestVehicleDetector(unittest.TestCase):
    """Unit tests for VehicleDetector in stub mode."""

    def setUp(self):
        from backend.app.services.detection.vehicle_detector import VehicleDetector
        self.det = VehicleDetector(model_name="yolov8n", conf_threshold=0.4, device="cpu")

    def test_status(self):
        status = self.det.get_status()
        self.assertIn("model", status)
        self.assertIn("detection_status", status)
        self.assertEqual(status["conf_threshold"], 0.4)
        print(f"  ✅ detector status: yolo={status['yolo_available']}, cv2={status['cv2_available']}")

    def test_detect_from_queue_stub(self):
        """Simulate detection from SUMO queue (no YOLO required)."""
        queue = {"North": 4, "South": 2, "East": 6, "West": 1}
        result = self.det.simulate_detection_from_queue(queue)
        self.assertIn("North", result)
        self.assertIn("South", result)
        self.assertEqual(result["North"].vehicle_count, 4)
        self.assertGreaterEqual(result["North"].noisy_count, 0)
        print(f"  ✅ from_queue stub: North count={result['North'].vehicle_count}, "
              f"noisy={result['North'].noisy_count}, "
              f"density={result['North'].density_veh_per_100m} veh/100m")

    def test_stub_frame(self):
        """Test stub frame detection (no YOLO)."""
        import numpy as np
        fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        result = self.det.detect_frame(fake_frame, frame_index=0)
        self.assertIn("North", result.per_approach)
        self.assertGreaterEqual(result.total_count, 0)
        print(f"  ✅ stub frame: total_count={result.total_count}")

    def test_roi_definitions(self):
        from backend.app.services.detection.vehicle_detector import DEFAULT_ROIS
        self.assertEqual(len(DEFAULT_ROIS), 4)
        for approach in ["North", "South", "East", "West"]:
            self.assertIn(approach, DEFAULT_ROIS)
        print(f"  ✅ ROIs defined: {list(DEFAULT_ROIS.keys())}")


# ---------------------------------------------------------------------------
# SimulationRunner Tests (STUB mode)
# ---------------------------------------------------------------------------
class TestSimulationRunnerStub(unittest.TestCase):
    """Test SimulationRunner in stub mode (no SUMO)."""

    def test_off_peak_stub(self):
        from backend.app.services.simulation.runner import SimulationRunner
        runner = SimulationRunner(scenario="off_peak", controller="fixed_time", max_steps=100)
        results = runner.run()
        self.assertEqual(results.scenario, "off_peak")
        self.assertEqual(results.controller, "fixed_time")
        self.assertIsInstance(results.mean_waiting_time_s, float)
        print(f"  ✅ stub off_peak: mean_wait={results.mean_waiting_time_s}s, "
              f"queue={results.mean_queue_length}")

    def test_all_scenarios_all_controllers(self):
        from backend.app.services.simulation.runner import SimulationRunner
        for scenario in ["off_peak", "peak", "asymmetric"]:
            for controller in ["fixed_time", "actuated", "max_pressure"]:
                runner = SimulationRunner(scenario=scenario, controller=controller, max_steps=100)
                results = runner.run()
                self.assertIsNotNone(results)
                print(f"  ✅ {scenario}/{controller}: "
                      f"wait={results.mean_waiting_time_s}s, q={results.mean_queue_length}")

    def test_invalid_scenario(self):
        from backend.app.services.simulation.runner import SimulationRunner
        with self.assertRaises(ValueError):
            SimulationRunner(scenario="bad_scenario", controller="fixed_time")
        print("  ✅ invalid scenario raises ValueError")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  SignalX — Backend Test Suite")
    print("="*60 + "\n")

    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()

    for cls in [
        TestFixedTimeController,
        TestActuatedController,
        TestMaxPressureController,
        TestMetricLogger,
        TestVehicleDetector,
        TestSimulationRunnerStub,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    if result.wasSuccessful():
        print("\n✅ ALL TESTS PASSED")
        sys.exit(0)
    else:
        print(f"\n❌ {len(result.failures)} failure(s), {len(result.errors)} error(s)")
        sys.exit(1)
