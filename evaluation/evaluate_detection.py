"""
SignalX — M2 Vehicle Detection, Tracking & Noise Evaluation Script
===================================================================
Evaluates Module M2 components and generates `evaluation/detection_evaluation.json`:
  1. Checks `data/videos/` for any real traffic videos or ground-truth labels
     (YOLO TXT / COCO / UA-DETRAC). Explicitly reports when real GT is absent.
  2. Runs real YOLOv8n inference on Ultralytics `bus.jpg` (verification check).
  3. Runs `VideoProcessor` (YOLO + ByteTracker + DensityEstimator) on a temporary
     synthesized MP4 sequence derived from `bus.jpg` to measure frame processing,
     tracking stability, and counting consistency.
  4. Runs a noise-level ablation (`none`, `low`, `medium`, `high`) using
     `DetectionNoiseModel` and `DetectionEvaluator.evaluate_counting()` to quantify
     counting MAE under different perception noise profiles.
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import ultralytics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.detection.evaluator import DetectionEvaluator
from backend.app.services.detection.noise_model import DetectionNoiseModel
from backend.app.services.detection.vehicle_detector import VehicleDetector
from backend.app.services.detection.video_processor import VideoProcessor

EVAL_DIR = PROJECT_ROOT / "evaluation"
VIDEOS_DIR = PROJECT_ROOT / "data" / "videos"


def main() -> None:
    print("\n" + "=" * 64)
    print("  SignalX — M2 Detection & Noise Evaluation")
    print("=" * 64)

    dataset_info = DetectionEvaluator.inspect_dataset_availability(VIDEOS_DIR)
    detector = VehicleDetector(model_name="yolov8n", conf_threshold=0.25, device="cpu")

    # 1. Real YOLOv8n image inference check
    bus_path = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    bus_img = cv2.imread(str(bus_path))
    bus_res = detector.detect_frame(bus_img, frame_index=0)
    bus_check = {
        "image": str(bus_path.name),
        "model_loaded": detector._model is not None,
        "detections_found": bus_res.total_count,
        "classes_detected": [d.class_name for d in bus_res.raw_detections],
    }

    # 2. Synthesized MP4 video pipeline check (not a substitute for real CCTV benchmark)
    bus_patch = cv2.resize(bus_img, (210, 280))
    with tempfile.TemporaryDirectory() as tmp:
        mp4_path = Path(tmp) / "eval_probe.mp4"
        writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1280, 720))
        for i in range(10):
            canvas = np.full((720, 1280, 3), 120, dtype=np.uint8)
            y_pos = 10 + i * 3
            canvas[y_pos:y_pos + 280, 520:730] = bus_patch
            writer.write(canvas)
        writer.release()

        vp = VideoProcessor(detector=detector, output_dir=Path(tmp))
        states, summary = vp.process(
            source=str(mp4_path),
            max_frames=10,
            use_bytetrack=True,
            save_annotated_video=False,
            save_logs=False,
        )
        video_check = {
            "source_type": "synthesized_bus_mp4_probe",
            "frames_processed": summary.frames_processed,
            "total_unique_tracked": summary.total_unique_tracked,
            "cumulative_approach_counts": summary.cumulative_approach_counts,
            "per_frame_north_counts": [s.per_approach["North"].vehicle_count for s in states],
        }

    # 3. Noise-level counting MAE ablation across synthetic ground-truth counts
    gt_counts = [4, 6, 8, 5, 10, 12, 7, 3, 9, 11] * 5  # 50 sample frames
    noise_ablation = {}
    for level in ["none", "low", "medium", "high"]:
        nm = DetectionNoiseModel.from_level(level, seed=42)
        noisy_preds = [nm.apply(c) for c in gt_counts]
        noise_ablation[level] = DetectionEvaluator.evaluate_counting(noisy_preds, gt_counts)

    # 4. Missing real-world GT report (never fabricated)
    empty_gt_report = asdict(DetectionEvaluator.evaluate([], []))

    report = {
        "real_dataset_status": dataset_info,
        "yolo_bus_check": bus_check,
        "synthesized_video_probe": video_check,
        "noise_counting_ablation": noise_ablation,
        "real_benchmark_map_status": empty_gt_report,
    }

    out_path = EVAL_DIR / "detection_evaluation.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"  Real dataset present : {dataset_info['available']}")
    print(f"  YOLOv8n bus.jpg dets : {bus_check['detections_found']} ({bus_check['classes_detected']})")
    print(f"  Synth MP4 tracked    : {video_check['total_unique_tracked']} unique over {video_check['frames_processed']} frames")
    for lvl, stats in noise_ablation.items():
        print(f"  Noise [{lvl:<6}]       : MAE={stats['mae']:.3f}, RMSE={stats['rmse']:.3f}, MeanErr={stats['mean_error']:+.3f}")
    print(f"  Saved report         : {out_path}")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    main()
