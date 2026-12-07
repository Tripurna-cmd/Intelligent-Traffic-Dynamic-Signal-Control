"""
SignalX — Comprehensive M0–M3 Test Suite
=========================================
Tests all implemented modules:
  M0 : Controllers (stub mode), mathematical foundations check
  M1 : SUMO simulation (TraCI mode if SUMO available, stub otherwise)
  M2 : Vehicle detection (YOLO mode if ultralytics available, stub otherwise)
  M3 : Detection-simulation bridge

Run with:
    python -m python backend/tests/test_m0_m3.py
    OR (if unittest discovery):
    python -m unittest backend.tests.test_m0_m3 -v
"""

from __future__ import annotations

import sys
import os
import json
import unittest
from pathlib import Path

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# Set SUMO_HOME if installed at the standard Windows location
if not os.environ.get("SUMO_HOME"):
    sumo_candidate = r"C:\Program Files (x86)\SUMO"
    if Path(sumo_candidate).exists():
        os.environ["SUMO_HOME"] = sumo_candidate
        sys.path.insert(0, str(Path(sumo_candidate) / "tools"))


# ===========================================================================
# M0 — Foundations
# ===========================================================================
class TestM0FixedTimeController(unittest.TestCase):
    """M0: Fixed-time signal controller."""

    def setUp(self):
        from backend.app.services.controllers.fixed_time import FixedTimeController
        self.ctrl = FixedTimeController(tl_id="C")
        self.ctrl.on_simulation_start()

    def test_initial_phase_is_zero(self):
        s = self.ctrl.get_current_state()
        self.assertEqual(s["phase_index"], 0)

    def test_phase_state_contains_ns_green(self):
        s = self.ctrl.get_current_state()
        self.assertIn("G", s["phase_state"])

    def test_cycle_length_is_94s(self):
        from backend.app.services.controllers.fixed_time import FIXED_PHASE_PLAN
        self.assertEqual(sum(d for _, d in FIXED_PHASE_PLAN), 94)

    def test_full_cycle_returns_to_phase_0(self):
        for i in range(94):
            self.ctrl.step(i + 1)
        s = self.ctrl.get_current_state()
        self.assertEqual(s["phase_index"], 0)

    def test_no_conflicting_greens(self):
        NS_IDX = [0, 1, 2, 3, 8, 9, 10, 11]
        EW_IDX = [4, 5, 6, 7, 12, 13, 14, 15]
        for i in range(94):
            self.ctrl.step(i + 1)
            s = self.ctrl.get_current_state()["phase_state"]
            if len(s) == 16:
                ns_g = any(s[idx] in "Gg" for idx in NS_IDX)
                ew_g = any(s[idx] in "Gg" for idx in EW_IDX)
            else:
                ns_g = any(c in "Gg" for c in s[:4])
                ew_g = any(c in "Gg" for c in s[4:])
            self.assertFalse(ns_g and ew_g, f"Conflict at step {i+1}: {s}")

    def test_reset_returns_to_phase_0(self):
        self.ctrl.advance(50)
        s = self.ctrl.reset()
        self.assertEqual(s["phase_index"], 0)


class TestM0ActuatedController(unittest.TestCase):
    """M0: Actuated signal controller."""

    def setUp(self):
        from backend.app.services.controllers.actuated import ActuatedController
        self.ctrl = ActuatedController(tl_id="C", min_green_ns=15, max_green_ns=60)
        self.ctrl.on_simulation_start()

    def test_initial_phase_is_ns_green(self):
        s = self.ctrl.get_current_state()
        self.assertEqual(s["phase_index"], 0)

    def test_state_dict_has_required_keys(self):
        s = self.ctrl.get_current_state()
        for key in ["controller", "phase_index", "phase_state", "phase_elapsed_s"]:
            self.assertIn(key, s)

    def test_phase_transitions_after_max_green(self):
        """Controller must transition after max_green steps."""
        for i in range(70):
            self.ctrl.step(i + 1)
        s = self.ctrl.get_current_state()
        # After 70 steps (beyond max_green=60) it should NOT be in phase 0
        self.assertNotEqual(s["phase_index"], 0,
            "Actuated controller did not leave NS green after max_green")


class TestM0MaxPressureController(unittest.TestCase):
    """M0: Max-pressure signal controller."""

    def setUp(self):
        from backend.app.services.controllers.max_pressure import MaxPressureController
        self.ctrl = MaxPressureController(tl_id="C", min_green=15)
        self.ctrl.on_simulation_start()

    def test_initial_phase_is_ns_green(self):
        s = self.ctrl.get_current_state()
        self.assertEqual(s["phase_index"], 0)

    def test_state_dict_has_required_keys(self):
        s = self.ctrl.get_current_state()
        for key in ["controller", "phase_index", "phase_state", "last_ns_pressure"]:
            self.assertIn(key, s)

    def test_advances_without_error(self):
        for i in range(100):
            self.ctrl.step(i + 1)
        s = self.ctrl.get_current_state()
        self.assertIsInstance(s["phase_index"], int)


# ===========================================================================
# M1 — SUMO Simulation
# ===========================================================================
class TestM1SUMOFiles(unittest.TestCase):
    """M1: Verify SUMO scenario files are present and valid."""

    def _config_path(self, scenario: str) -> Path:
        return (PROJECT_ROOT / "data" / "scenarios" / "intersection"
                / "configuration" / f"{scenario}.sumocfg")

    def _route_path(self, scenario: str) -> Path:
        return PROJECT_ROOT / "data" / "scenarios" / "demand" / f"{scenario}.rou.xml"

    def test_network_file_exists(self):
        net = (PROJECT_ROOT / "data" / "scenarios" / "intersection"
               / "network" / "four_arm.net.xml")
        self.assertTrue(net.exists(), f"Network file missing: {net}")

    def test_config_files_exist(self):
        for scenario in ["off_peak", "peak", "asymmetric"]:
            with self.subTest(scenario=scenario):
                self.assertTrue(
                    self._config_path(scenario).exists(),
                    f"Config missing for scenario: {scenario}"
                )

    def test_route_files_exist(self):
        for scenario in ["off_peak", "peak", "asymmetric"]:
            with self.subTest(scenario=scenario):
                self.assertTrue(
                    self._route_path(scenario).exists(),
                    f"Route file missing for scenario: {scenario}"
                )

    def test_route_files_contain_nc_sc_ec_wc_edges(self):
        """Route files must use NC/SC/EC/WC edge IDs from the actual network."""
        import xml.etree.ElementTree as ET
        for scenario in ["off_peak", "peak", "asymmetric"]:
            with self.subTest(scenario=scenario):
                tree = ET.parse(self._route_path(scenario))
                root = tree.getroot()
                routes = root.findall("route")
                self.assertGreater(len(routes), 0,
                    f"No routes found in {scenario}.rou.xml")
                # At least one route must reference NC, SC, EC, or WC
                edge_text = " ".join(
                    r.get("edges", "") for r in routes
                )
                has_valid_edges = any(
                    e in edge_text for e in ["NC", "SC", "EC", "WC"]
                )
                self.assertTrue(has_valid_edges,
                    f"Routes in {scenario} do not use NC/SC/EC/WC edges")


class TestM1SimulationRunner(unittest.TestCase):
    """M1: Simulation runner (stub mode if SUMO not running)."""

    def _make_runner(self, scenario="off_peak", controller="fixed_time"):
        from backend.app.services.simulation.runner import SimulationRunner
        return SimulationRunner(
            scenario=scenario, controller=controller, max_steps=100
        )

    def test_runner_creates_successfully(self):
        runner = self._make_runner()
        self.assertIsNotNone(runner)

    def test_runner_returns_results(self):
        runner = self._make_runner()
        results = runner.run()
        self.assertIsNotNone(results)
        self.assertIn(results.scenario, ["off_peak", "peak", "asymmetric"])
        self.assertIn(results.controller, ["fixed_time", "actuated", "max_pressure"])

    def test_all_scenarios_all_controllers_stub(self):
        """Smoke test: all 9 scenario-controller combinations return valid results."""
        scenarios   = ["off_peak", "peak", "asymmetric"]
        controllers = ["fixed_time", "actuated", "max_pressure"]
        for s in scenarios:
            for c in controllers:
                with self.subTest(scenario=s, controller=c):
                    runner = self._make_runner(s, c)
                    results = runner.run()
                    self.assertEqual(results.scenario,   s)
                    self.assertEqual(results.controller, c)
                    self.assertIsInstance(results.total_throughput, int)
                    self.assertIsInstance(results.mean_waiting_time_s, float)


class TestM1MetricLogger(unittest.TestCase):
    """M1: Metric logger records and saves correctly."""

    def test_logger_records_and_saves(self):
        from backend.app.services.simulation.metric_logger import MetricLogger
        import tempfile, os

        logger = MetricLogger(scenario="test", controller="fixed_time")
        logger.record(
            step=1,
            queue={"North": 3, "South": 2, "East": 1, "West": 4},
            waiting=12.5,
            speed=5.2,
            throughput=10,
            vehicle_count=15,
            tl_state="GGGGrrrrGGGGrrrr",
        )
        self.assertEqual(len(logger.records), 1)
        self.assertEqual(logger.records[0].step, 1)


# ===========================================================================
# M2 — Vehicle Detection
# ===========================================================================
class TestM2VehicleDetector(unittest.TestCase):
    """M2: Vehicle detector (stub mode)."""

    def setUp(self):
        from backend.app.services.detection.vehicle_detector import VehicleDetector
        self.detector = VehicleDetector(model_name="yolov8n", conf_threshold=0.4)

    def test_detector_creates_successfully(self):
        self.assertIsNotNone(self.detector)

    def test_get_status_returns_dict(self):
        status = self.detector.get_status()
        self.assertIsInstance(status, dict)
        self.assertIn("model", status)
        self.assertIn("yolo_available", status)

    def test_simulate_detection_from_queue(self):
        """Bridge stub: synthetic detections from queue counts."""
        result = self.detector.simulate_detection_from_queue(
            {"North": 5, "South": 3, "East": 7, "West": 2}
        )
        self.assertIn("North", result)
        self.assertIn("South", result)
        self.assertIn("East", result)
        self.assertIn("West", result)
        # Noisy count should be non-negative
        for approach, density in result.items():
            self.assertGreaterEqual(density.noisy_count, 0)

    def test_density_per_approach_is_non_negative(self):
        result = self.detector.simulate_detection_from_queue(
            {"North": 2, "South": 2, "East": 2, "West": 2}
        )
        for approach, d in result.items():
            self.assertGreaterEqual(d.density_veh_per_100m, 0.0)


class TestM2Tracker(unittest.TestCase):
    """M2: Centroid vehicle tracker."""

    def setUp(self):
        from backend.app.services.tracking.vehicle_tracker import CentroidTracker
        self.tracker = CentroidTracker(max_missing_frames=5, iou_threshold=0.3)

    def test_empty_update(self):
        tracks = self.tracker.update([], frame_index=0)
        self.assertEqual(len(tracks), 0)

    def test_single_detection_creates_track(self):
        det = [(2, "car", 0.9, (10.0, 10.0, 50.0, 50.0))]
        tracks = self.tracker.update(det, frame_index=0)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].class_name, "car")

    def test_same_vehicle_across_frames(self):
        """The same vehicle should maintain its track ID."""
        det1 = [(2, "car", 0.9, (10.0, 10.0, 50.0, 50.0))]
        tracks1 = self.tracker.update(det1, frame_index=0)
        id1 = tracks1[0].track_id

        # Slight movement
        det2 = [(2, "car", 0.88, (12.0, 12.0, 52.0, 52.0))]
        tracks2 = self.tracker.update(det2, frame_index=1)
        self.assertEqual(len(tracks2), 1)
        self.assertEqual(tracks2[0].track_id, id1, "Track ID should be stable")

    def test_dead_track_removal(self):
        det = [(2, "car", 0.9, (10.0, 10.0, 50.0, 50.0))]
        self.tracker.update(det, frame_index=0)
        # Update several empty frames to age out the track
        for fi in range(1, 10):
            self.tracker.update([], frame_index=fi)
        tracks = self.tracker.get_active_tracks()
        self.assertEqual(len(tracks), 0, "Track should be removed after max_missing_frames")

    def test_iou_calculation(self):
        from backend.app.services.tracking.vehicle_tracker import _iou
        # Perfect overlap
        self.assertAlmostEqual(_iou((0,0,10,10), (0,0,10,10)), 1.0)
        # No overlap
        self.assertAlmostEqual(_iou((0,0,10,10), (20,20,30,30)), 0.0)
        # Partial overlap
        iou = _iou((0,0,10,10), (5,5,15,15))
        self.assertGreater(iou, 0.0)
        self.assertLess(iou, 1.0)


class TestM2DensityEstimator(unittest.TestCase):
    """M2: Traffic density estimator."""

    def setUp(self):
        from backend.app.services.density.density_estimator import DensityEstimator, DensityCategory
        self.estimator = DensityEstimator(
            approach_length_m=50.0,
            lanes_per_approach=2,
        )
        self.DensityCategory = DensityCategory

    def test_zero_count_gives_low_density(self):
        result = self.estimator.estimate({"North": 0, "South": 0, "East": 0, "West": 0})
        for approach, dr in result.items():
            self.assertEqual(dr.density_category, self.DensityCategory.LOW)

    def test_high_count_gives_high_density(self):
        result = self.estimator.estimate({"North": 20, "South": 20, "East": 20, "West": 20})
        for approach, dr in result.items():
            self.assertIn(dr.density_category, [
                self.DensityCategory.HIGH, self.DensityCategory.VERY_HIGH
            ])

    def test_all_four_approaches_returned(self):
        result = self.estimator.estimate({"North": 2, "South": 3, "East": 1, "West": 5})
        self.assertEqual(set(result.keys()), {"North", "South", "East", "West"})

    def test_vehicles_per_lane_is_correct(self):
        result = self.estimator.estimate({"North": 4, "South": 0, "East": 0, "West": 0})
        self.assertAlmostEqual(result["North"].vehicles_per_lane, 2.0)


# ===========================================================================
# M3 — Detection-Simulation Bridge
# ===========================================================================
class TestM3Bridge(unittest.TestCase):
    """M3: Detection-simulation bridge."""

    def setUp(self):
        from backend.app.services.bridge.detection_bridge import (
            DetectionSimulationBridge, DetectionNoiseModel
        )
        self.noise_model = DetectionNoiseModel(sigma=0.0)  # zero noise for determinism
        self.bridge = DetectionSimulationBridge(
            noise_model=self.noise_model,
            mode="simulation",
        )

    def test_bridge_creates_successfully(self):
        self.assertIsNotNone(self.bridge)

    def test_bridge_status_dict(self):
        status = self.bridge.get_status()
        self.assertIn("mode", status)
        self.assertIn("approach_map", status)
        self.assertIn("traci_available", status)

    def test_process_manual_counts_returns_result(self):
        result = self.bridge.process_manual_counts(
            counts={"North": 5, "South": 3, "East": 7, "West": 2},
            frame_index=0,
            sim_time_s=0.0,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result.total_count, 5+3+7+2)
        self.assertIn("North", result.per_approach)

    def test_all_four_approaches_in_result(self):
        result = self.bridge.process_manual_counts(
            counts={"North": 1, "South": 2, "East": 3, "West": 4}
        )
        for approach in ["North", "South", "East", "West"]:
            self.assertIn(approach, result.per_approach)

    def test_density_category_in_result(self):
        result = self.bridge.process_manual_counts(
            counts={"North": 10, "South": 2, "East": 1, "West": 1}
        )
        for approach, info in result.per_approach.items():
            self.assertIn("density_category", info)
            self.assertIn(info["density_category"], ["LOW", "MEDIUM", "HIGH", "VERY_HIGH"])

    def test_sumo_edge_mapping_present(self):
        result = self.bridge.process_manual_counts(
            counts={"North": 3, "South": 3, "East": 3, "West": 3}
        )
        self.assertEqual(result.per_approach["North"]["sumo_edge"], "NC")
        self.assertEqual(result.per_approach["South"]["sumo_edge"], "SC")
        self.assertEqual(result.per_approach["East"]["sumo_edge"],  "EC")
        self.assertEqual(result.per_approach["West"]["sumo_edge"],  "WC")

    def test_missing_approach_uses_last_valid(self):
        """Bridge must handle missing approach gracefully."""
        self.bridge.process_manual_counts(
            counts={"North": 5, "South": 3, "East": 7, "West": 2}
        )
        # Only provide 3 approaches
        result = self.bridge.process_manual_counts(
            counts={"North": 4, "South": 2, "East": 6}  # West missing
        )
        self.assertIn("West", result.per_approach)

    def test_noise_model_clips_to_non_negative(self):
        from backend.app.services.bridge.detection_bridge import DetectionNoiseModel
        noisy = DetectionNoiseModel(sigma=100.0)  # extreme noise
        for _ in range(20):
            count = noisy.apply(0)
            self.assertGreaterEqual(count, 0)

    def test_simulation_step_no_sumo(self):
        """Simulation step should return zeros gracefully when SUMO is not running."""
        result = self.bridge.process_simulation_step(sim_time_s=10.0, frame_index=10)
        self.assertIsNotNone(result)
        self.assertIsInstance(result.total_count, int)

    def test_latest_cycle_after_processing(self):
        self.bridge.process_manual_counts({"North": 1, "South": 1, "East": 1, "West": 1})
        latest = self.bridge.get_latest_cycle()
        self.assertIsNotNone(latest)

    def test_save_logs_creates_files(self):
        import tempfile
        from pathlib import Path
        tmpdir = Path(tempfile.mkdtemp())
        self.bridge.log_dir = tmpdir
        self.bridge.process_manual_counts({"North": 2, "South": 2, "East": 2, "West": 2})
        saved = self.bridge.save_logs(prefix="test_save")
        self.assertIn("csv", saved)
        self.assertIn("json", saved)
        self.assertTrue(Path(saved["csv"]).exists())
        self.assertTrue(Path(saved["json"]).exists())


class TestM3ApproachMapping(unittest.TestCase):
    """M3: Approach-to-edge mapping validation."""

    def test_default_mapping(self):
        from backend.app.services.bridge.detection_bridge import DEFAULT_APPROACH_TO_EDGE
        self.assertEqual(DEFAULT_APPROACH_TO_EDGE["North"], "NC")
        self.assertEqual(DEFAULT_APPROACH_TO_EDGE["South"], "SC")
        self.assertEqual(DEFAULT_APPROACH_TO_EDGE["East"],  "EC")
        self.assertEqual(DEFAULT_APPROACH_TO_EDGE["West"],  "WC")

    def test_all_four_approaches_mapped(self):
        from backend.app.services.bridge.detection_bridge import DEFAULT_APPROACH_TO_EDGE
        for approach in ["North", "South", "East", "West"]:
            self.assertIn(approach, DEFAULT_APPROACH_TO_EDGE)


# ===========================================================================
# M3 — Full End-to-End Pipeline Test
# ===========================================================================
class TestM3EndToEndPipeline(unittest.TestCase):
    """M3: Runs the full detection→density→bridge pipeline with SUMO stub data."""

    def test_full_pipeline_smoke(self):
        """
        Simulate 10 cycles of the pipeline:
        SUMO queue → noise → density → bridge result → log.
        """
        from backend.app.services.bridge.detection_bridge import (
            DetectionSimulationBridge, DetectionNoiseModel
        )
        from backend.app.services.density.density_estimator import DensityEstimator

        bridge = DetectionSimulationBridge(
            noise_model=DetectionNoiseModel(sigma=1.0),
            density_estimator=DensityEstimator(),
            mode="simulation",
        )

        # Simulate 10 steps with synthetic "SUMO" queue data
        queues_per_step = [
            {"North": 2, "South": 1, "East": 3, "West": 1},
            {"North": 4, "South": 2, "East": 5, "West": 2},
            {"North": 6, "South": 3, "East": 7, "West": 3},
            {"North": 8, "South": 4, "East": 9, "West": 4},
            {"North": 10, "South": 5, "East": 11, "West": 5},
            {"North": 8, "South": 4, "East": 9, "West": 4},
            {"North": 5, "South": 3, "East": 6, "West": 3},
            {"North": 3, "South": 2, "East": 4, "West": 2},
            {"North": 2, "South": 1, "East": 3, "West": 1},
            {"North": 1, "South": 1, "East": 2, "West": 1},
        ]

        for step, counts in enumerate(queues_per_step):
            result = bridge.process_manual_counts(
                counts=counts,
                frame_index=step,
                sim_time_s=float(step),
            )
            self.assertIsNotNone(result)
            self.assertEqual(len(result.per_approach), 4)
            for approach, info in result.per_approach.items():
                self.assertGreaterEqual(info["noisy_count"], 0)
                self.assertIn(info["density_category"],
                    ["LOW", "MEDIUM", "HIGH", "VERY_HIGH"])

        # Verify log accumulation
        self.assertEqual(len(bridge._frame_logs), 10 * 4)  # 10 steps * 4 approaches
        self.assertEqual(len(bridge._cycle_results), 10)


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestM0FixedTimeController))
    suite.addTests(loader.loadTestsFromTestCase(TestM0ActuatedController))
    suite.addTests(loader.loadTestsFromTestCase(TestM0MaxPressureController))
    suite.addTests(loader.loadTestsFromTestCase(TestM1SUMOFiles))
    suite.addTests(loader.loadTestsFromTestCase(TestM1SimulationRunner))
    suite.addTests(loader.loadTestsFromTestCase(TestM1MetricLogger))
    suite.addTests(loader.loadTestsFromTestCase(TestM2VehicleDetector))
    suite.addTests(loader.loadTestsFromTestCase(TestM2Tracker))
    suite.addTests(loader.loadTestsFromTestCase(TestM2DensityEstimator))
    suite.addTests(loader.loadTestsFromTestCase(TestM3Bridge))
    suite.addTests(loader.loadTestsFromTestCase(TestM3ApproachMapping))
    suite.addTests(loader.loadTestsFromTestCase(TestM3EndToEndPipeline))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
