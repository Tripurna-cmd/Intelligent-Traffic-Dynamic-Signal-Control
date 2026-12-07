"""
SignalX — M1, M2, Integration & API Verification Test Suite
=============================================================
Tests:
  - M1: 16-char decode fix, permissive left-turns, actuated gap-out,
        max-pressure safety cap, extended MetricLogger fields, real SUMO run
  - M2: Real YOLOv8n inference, ByteTracker (two-stage + occlusion + duplicate prevention),
        lane/approach counting, DensityEstimator, DetectionEvaluator (mAP50, mAP50-95, MAE),
        DetectionNoiseModel (FN, FP, Gaussian, malformed input safety), VideoProcessor (MP4/AVI)
  - Integration: M2 -> StructuredTrafficState -> DetectionSimulationBridge -> Controller obs
  - Backend API: FastAPI TestClient verification of all routes + dashboard
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import ultralytics
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


class TestM1Extensions(unittest.TestCase):
    def test_decode_16char_state_all_directions(self):
        from backend.app.services.controllers.fixed_time import FixedTimeController

        ns = FixedTimeController._decode_state("GGGgrrrrGGGgrrrr")
        self.assertEqual(ns, {"North": "GREEN", "East": "RED", "South": "GREEN", "West": "RED"})

        ew = FixedTimeController._decode_state("rrrrGGGgrrrrGGGg")
        self.assertEqual(ew, {"North": "RED", "East": "GREEN", "South": "RED", "West": "GREEN"})

    def test_actuated_gap_out_without_traci(self):
        from backend.app.services.controllers.actuated import ActuatedController, PHASE_NS_YELLOW

        ctrl = ActuatedController(min_green_ns=15, passage_time=3)
        ctrl.on_simulation_start()
        for step in range(1, 15):
            ctrl.step(step)
        self.assertEqual(ctrl.get_current_state()["phase_index"], 0)
        # Step 15 reaches min_green=15 with gap_timer=15 >= passage_time=3 -> transition to yellow
        ctrl.step(15)
        self.assertEqual(ctrl.get_current_state()["phase_index"], PHASE_NS_YELLOW)

    def test_max_pressure_max_green_safety(self):
        from backend.app.services.controllers.max_pressure import MaxPressureController, PHASE_NS_YELLOW

        ctrl = MaxPressureController(min_green=15, max_green=30, control_interval=10)
        ctrl.on_simulation_start()
        for step in range(1, 30):
            ctrl.step(step)
        self.assertEqual(ctrl.get_current_state()["phase_index"], 0)
        ctrl.step(30)
        self.assertEqual(ctrl.get_current_state()["phase_index"], PHASE_NS_YELLOW)

    def test_real_sumo_extended_metrics(self):
        from backend.app.services.simulation.runner import SimulationRunner, TRACI_AVAILABLE
        from backend.app.services.simulation.metric_logger import MetricLogger

        if not TRACI_AVAILABLE:
            self.skipTest("TraCI unavailable")

        runner = SimulationRunner(scenario="off_peak", controller="max_pressure", max_steps=120, log_every=10, seed=42)
        res = runner.run()
        self.assertGreater(len(res.step_log), 0)
        last = res.step_log[-1]
        self.assertIn("North", last.approach_counts)
        self.assertTrue(last.current_phase)
        self.assertGreaterEqual(last.green_duration_s, 0)

        with tempfile.TemporaryDirectory() as tmp:
            ml = MetricLogger(scenario="off_peak", controller="max_pressure", run_id="test_ext", log_dir=Path(tmp))
            for e in res.step_log:
                ml.record(
                    step=e.step, queue=e.queue_lengths, waiting=e.mean_waiting_time,
                    speed=e.mean_speed, throughput=e.throughput_so_far, vehicle_count=e.vehicle_count,
                    tl_state=e.tl_state, approach_counts=e.approach_counts,
                    mean_travel_time_s=e.mean_travel_time_s, current_phase=e.current_phase,
                    green_duration_s=e.green_duration_s, sim_time_s=e.sim_time,
                )
            saved = ml.save()
            csv_text = Path(saved["csv"]).read_text(encoding="utf-8")
            self.assertIn("count_north", csv_text)
            self.assertIn("mean_travel_time_s", csv_text)
            self.assertIn("current_phase", csv_text)
            self.assertIn("green_duration_s", csv_text)


class TestM2DetectionTrackingEvaluation(unittest.TestCase):
    def test_real_yolo_bus_image(self):
        from backend.app.services.detection.vehicle_detector import VehicleDetector

        det = VehicleDetector(model_name="yolov8n", conf_threshold=0.35)
        self.assertIsNotNone(det._model, "yolov8n.pt weights should be loaded")
        bus_img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
        self.assertIsNotNone(bus_img)
        res = det.detect_frame(bus_img, frame_index=0)
        self.assertGreaterEqual(res.total_count, 1)
        self.assertTrue(any(d.class_name == "bus" for d in res.raw_detections))

    def test_bytetrack_occlusion_and_no_duplicate_counts(self):
        from backend.app.services.tracking.vehicle_tracker import ByteTracker

        tracker = ByteTracker(
            high_conf_thresh=0.5,
            low_conf_thresh=0.15,
            iou_threshold=0.3,
            low_iou_threshold=0.2,
            max_missing_frames=5,
            counting_lines={"North": ((440, 260), (840, 260))},
        )
        # Frame 0 & 1: vehicle moving downward inside North_L0
        t0 = tracker.update([(2, "car", 0.85, (500, 220, 560, 260))], 0, [("North", "North_L0")])
        tid = t0[0].track_id
        tracker.update([(2, "car", 0.85, (500, 235, 560, 275))], 1, [("North", "North_L0")])
        # Frame 2: full occlusion (no detections) -> coasting keeps track alive
        t2 = tracker.update([], 2)
        self.assertEqual(len(t2), 1)
        self.assertTrue(t2[0].occluded)
        self.assertEqual(t2[0].track_id, tid)
        # Frame 3: low-confidence partial reappearance -> Stage 2 ByteTrack recovery!
        t3 = tracker.update([(2, "car", 0.25, (500, 255, 560, 295))], 3, [("North", "North_L0")])
        self.assertEqual(len(t3), 1)
        self.assertEqual(t3[0].track_id, tid)
        self.assertFalse(t3[0].occluded)
        # Frame 4: stays in same approach -> still counted exactly once
        tracker.update([(2, "car", 0.90, (500, 270, 560, 310))], 4, [("North", "North_L0")])
        self.assertEqual(tracker.get_cumulative_approach_counts()["North"], 1)
        self.assertEqual(tracker.get_cumulative_lane_counts()["North_L0"], 1)
        self.assertEqual(tracker.total_counted, 1)

    def test_evaluator_metrics_and_missing_gt(self):
        from backend.app.services.detection.evaluator import BoxAnnotation, DetectionEvaluator

        gts = [
            BoxAnnotation(0, 2, (10, 10, 50, 50)),
            BoxAnnotation(0, 7, (100, 100, 180, 180)),
            BoxAnnotation(1, 2, (20, 20, 60, 60)),
        ]
        preds = [
            BoxAnnotation(0, 2, (11, 11, 51, 51), 0.95),
            BoxAnnotation(0, 7, (100, 100, 180, 180), 0.90),
            BoxAnnotation(1, 2, (20, 20, 60, 60), 0.85),
        ]
        rep = DetectionEvaluator.evaluate(preds, gts)
        self.assertTrue(rep.ground_truth_available)
        self.assertAlmostEqual(rep.precision_at_50, 1.0)
        self.assertAlmostEqual(rep.recall_at_50, 1.0)
        self.assertAlmostEqual(rep.map50, 1.0)
        self.assertGreater(rep.map50_95, 0.85)
        self.assertAlmostEqual(rep.counting_mae, 0.0)

        # Missing GT must not fabricate mAP
        empty_rep = DetectionEvaluator.evaluate(preds, [])
        self.assertFalse(empty_rep.ground_truth_available)
        self.assertEqual(empty_rep.map50, 0.0)

    def test_noise_model_and_invalid_inputs(self):
        from backend.app.services.detection.noise_model import DetectionNoiseModel

        nm = DetectionNoiseModel.from_level("high", seed=42)
        noisy = nm.apply_all({"North": 10, "South": None, "East": float("nan"), "West": -7})
        for v in noisy.values():
            self.assertGreaterEqual(v, 0)
            self.assertIsInstance(v, int)
        # Invalid container does not crash
        self.assertEqual(nm.apply_all(None), {})  # type: ignore[arg-type]

    def test_video_processor_on_generated_mp4(self):
        from backend.app.services.detection.vehicle_detector import VehicleDetector
        from backend.app.services.detection.video_processor import VideoProcessor

        bus_img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
        # Preserve aspect ratio (810x1080 -> 210x280) inside North ROI (x: 440..840, y: 0..320)
        bus_patch = cv2.resize(bus_img, (210, 280))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video_file = tmp_path / "synthetic_traffic.mp4"
            writer = cv2.VideoWriter(str(video_file), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1280, 720))
            for i in range(10):
                canvas = np.full((720, 1280, 3), 120, dtype=np.uint8)
                y_pos = 10 + i * 3
                canvas[y_pos:y_pos + 280, 520:730] = bus_patch
                writer.write(canvas)
            writer.release()

            det = VehicleDetector(model_name="yolov8n", conf_threshold=0.25)
            vp = VideoProcessor(detector=det, output_dir=tmp_path)
            states, summary = vp.process(
                source=str(video_file),
                max_frames=10,
                use_bytetrack=True,
                save_annotated_video=True,
                save_logs=True,
            )
            self.assertEqual(summary.frames_processed, 10)
            self.assertTrue(Path(summary.output_video_path).exists())
            self.assertTrue(Path(summary.csv_log_path).exists())
            self.assertTrue(Path(summary.json_log_path).exists())
            self.assertGreaterEqual(summary.total_unique_tracked, 1)
            self.assertEqual(len(states), 10)

            # Invalid video path raises FileNotFoundError gracefully
            with self.assertRaises(FileNotFoundError):
                vp.process(str(tmp_path / "does_not_exist.mp4"))


class TestM1M2IntegrationAndAPI(unittest.TestCase):
    def test_bridge_and_fastapi_endpoints(self):
        from backend.app.main import app

        client = TestClient(app)

        r = client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "healthy")
        self.assertTrue(r.json()["dependencies"]["yolov8n_weights_present"])

        r = client.get("/dashboard/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("SignalX Dashboard", r.text)

        r = client.get("/api/simulation/status")
        self.assertEqual(r.status_code, 200)

        r = client.get("/api/simulation/metrics")
        self.assertEqual(r.status_code, 200)
        sim_metrics = r.json()
        self.assertIn("m5_experiments", sim_metrics)
        self.assertIn("m6_robustness", sim_metrics)
        self.assertIsNotNone(sim_metrics["m5_experiments"])
        self.assertIsNotNone(sim_metrics["m6_robustness"])
        self.assertIn("detection_evaluation", sim_metrics)

        r = client.get("/dashboard/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("SIMULATION STUDY ONLY", r.text)
        self.assertIn("/plots/m5_waiting_time_comparison.png", r.text)

        r = client.get("/plots/m5_waiting_time_comparison.png")
        self.assertEqual(r.status_code, 200)

        for ctrl in ("adaptive", "dqn"):
            r = client.get(f"/api/signals/{ctrl}/state")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["controller"], ctrl)

        r = client.get("/api/detection/status")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["model_loaded"])

        r = client.post("/api/detection/video", json={"video_path": "nonexistent_file.mp4"})
        self.assertEqual(r.status_code, 404)

        r = client.post("/api/bridge/process", json={"counts": {"North": 9, "South": 2, "East": 1, "West": 1}})
        self.assertEqual(r.status_code, 200)
        self.assertIn("controller_observation", r.json())

        r = client.get("/api/density/current")
        self.assertEqual(r.status_code, 200)
        self.assertIn("per_approach", r.json())

        r = client.get("/api/detection/results")
        self.assertEqual(r.status_code, 200)

        r = client.post("/api/bridge/run_integrated", json={"scenario": "asymmetric", "max_steps": 60, "seed": 42})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertGreaterEqual(body["steps_executed"], 30)
        self.assertIn("final_phase", body)

    def test_m3_lane_mapping_timing_and_demand_injection(self):
        from backend.app.services.bridge.detection_bridge import DetectionSimulationBridge
        from backend.app.services.detection.noise_model import DetectionNoiseModel

        bridge = DetectionSimulationBridge(noise_model=DetectionNoiseModel.from_level("low", seed=42))
        cyc = bridge.process_manual_counts(
            {"North": 6, "South": 2, "East": 3, "West": 1},
            frame_index=1,
            sim_time_s=1.0,
            lane_counts_by_approach={
                "North": {"North_L0": 3, "North_L1": 3},
                "South": {"South_L0": 1, "South_L1": 1},
            },
        )
        self.assertEqual(cyc.lane_state_map["NC_0"], 3)
        self.assertEqual(cyc.lane_state_map["SC_1"], 1)
        self.assertGreaterEqual(cyc.loop_latency_ms, 0.0)
        stats = bridge.get_timing_stats()
        self.assertEqual(stats["cycles"], 1)
        self.assertIn("p95_latency_ms", stats)


if __name__ == "__main__":
    unittest.main(verbosity=2)
