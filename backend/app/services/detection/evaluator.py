"""
SignalX — Detection & Counting Evaluation Pipeline (M2.4)
=========================================================
Computes standard object detection and counting metrics:
  - Precision, Recall, F1 at IoU=0.50
  - Per-class Average Precision (AP)
  - mAP@0.50 (mAP50) and mAP@0.50:0.95 (mAP50-95)
  - Counting Error (pred - gt), Counting MAE, RMSE

Supports:
  - YOLO TXT ground-truth label directories (class cx cy w h normalized)
  - In-memory prediction vs ground-truth frame lists
  - Explicit ground-truth availability check (never fabricates benchmark numbers)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class BoxAnnotation:
    """Bounding box for evaluation (either ground-truth or prediction)."""
    frame_index: int
    class_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float = 1.0


@dataclass
class DetectionEvalReport:
    """Complete M2.4 detection + counting evaluation summary."""
    precision_at_50: float
    recall_at_50: float
    f1_at_50: float
    map50: float
    map50_95: float
    per_class_ap50: Dict[int, float]
    true_positives_50: int
    false_positives_50: int
    false_negatives_50: int
    counting_mae: float
    counting_rmse: float
    mean_counting_error: float
    frames_evaluated: int
    ground_truth_available: bool
    note: str = ""


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute all-point interpolated Average Precision (COCO/VOC2010 standard)."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


class DetectionEvaluator:
    """Evaluates vehicle detections and frame/approach counts against ground truth."""

    VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    @staticmethod
    def evaluate_counting(
        pred_counts: Sequence[int],
        gt_counts: Sequence[int],
    ) -> Dict[str, float]:
        """Compute MAE, RMSE, and mean signed error between predicted and GT counts."""
        if len(pred_counts) != len(gt_counts):
            raise ValueError("pred_counts and gt_counts must have identical lengths.")
        if len(pred_counts) == 0:
            return {"mae": 0.0, "rmse": 0.0, "mean_error": 0.0, "total_abs_error": 0.0}

        pred = np.asarray(pred_counts, dtype=float)
        gt = np.asarray(gt_counts, dtype=float)
        diff = pred - gt
        abs_diff = np.abs(diff)
        return {
            "mae": round(float(np.mean(abs_diff)), 4),
            "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
            "mean_error": round(float(np.mean(diff)), 4),
            "total_abs_error": round(float(np.sum(abs_diff)), 4),
        }

    @classmethod
    def evaluate_at_iou(
        cls,
        predictions: List[BoxAnnotation],
        ground_truths: List[BoxAnnotation],
        iou_threshold: float = 0.50,
    ) -> Tuple[float, float, int, int, int, Dict[int, float]]:
        """
        Evaluate precision, recall, TP, FP, FN, and per-class AP at a single IoU threshold.
        """
        gt_by_class_frame: Dict[Tuple[int, int], List[BoxAnnotation]] = {}
        classes_present = set()
        for gt in ground_truths:
            classes_present.add(gt.class_id)
            gt_by_class_frame.setdefault((gt.class_id, gt.frame_index), []).append(gt)
        for pred in predictions:
            classes_present.add(pred.class_id)

        per_class_ap: Dict[int, float] = {}
        total_tp = 0
        total_fp = 0
        total_gt = len(ground_truths)

        for cls_id in sorted(classes_present):
            cls_preds = sorted(
                [p for p in predictions if p.class_id == cls_id],
                key=lambda x: x.confidence,
                reverse=True,
            )
            cls_gt_count = sum(
                len(v) for (c, _), v in gt_by_class_frame.items() if c == cls_id
            )
            if cls_gt_count == 0:
                if cls_preds:
                    per_class_ap[cls_id] = 0.0
                    total_fp += len(cls_preds)
                continue

            matched_gt: Dict[Tuple[int, int], set] = {}
            tp_arr = np.zeros(len(cls_preds), dtype=float)
            fp_arr = np.zeros(len(cls_preds), dtype=float)

            for idx, pred in enumerate(cls_preds):
                key = (cls_id, pred.frame_index)
                gts = gt_by_class_frame.get(key, [])
                best_iou = 0.0
                best_gi = -1
                used = matched_gt.setdefault(key, set())
                for gi, gt in enumerate(gts):
                    if gi in used:
                        continue
                    iou_val = compute_iou(pred.bbox_xyxy, gt.bbox_xyxy)
                    if iou_val > best_iou:
                        best_iou = iou_val
                        best_gi = gi
                if best_iou >= iou_threshold and best_gi >= 0:
                    used.add(best_gi)
                    tp_arr[idx] = 1.0
                else:
                    fp_arr[idx] = 1.0

            tp_cum = np.cumsum(tp_arr)
            fp_cum = np.cumsum(fp_arr)
            recalls = tp_cum / max(cls_gt_count, 1)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            per_class_ap[cls_id] = round(_compute_ap(recalls, precisions), 4)
            total_tp += int(tp_arr.sum())
            total_fp += int(fp_arr.sum())

        total_fn = max(0, total_gt - total_tp)
        precision = total_tp / max(total_tp + total_fp, 1) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / max(total_gt, 1) if total_gt > 0 else 0.0
        return precision, recall, total_tp, total_fp, total_fn, per_class_ap

    @classmethod
    def evaluate(
        cls,
        predictions: List[BoxAnnotation],
        ground_truths: List[BoxAnnotation],
        pred_counts_per_frame: Optional[Sequence[int]] = None,
        gt_counts_per_frame: Optional[Sequence[int]] = None,
        note: str = "",
    ) -> DetectionEvalReport:
        """Compute full COCO-style mAP50, mAP50-95, Precision, Recall, and Counting MAE."""
        frames = sorted({g.frame_index for g in ground_truths} | {p.frame_index for p in predictions})
        if not ground_truths:
            return DetectionEvalReport(
                precision_at_50=0.0,
                recall_at_50=0.0,
                f1_at_50=0.0,
                map50=0.0,
                map50_95=0.0,
                per_class_ap50={},
                true_positives_50=0,
                false_positives_50=len(predictions),
                false_negatives_50=0,
                counting_mae=0.0,
                counting_rmse=0.0,
                mean_counting_error=0.0,
                frames_evaluated=len(frames),
                ground_truth_available=False,
                note=note or "No ground-truth annotations provided; mAP/Precision/Recall require labelled annotations (YOLO TXT or COCO JSON).",
            )

        p50, r50, tp50, fp50, fn50, ap50_map = cls.evaluate_at_iou(predictions, ground_truths, 0.50)
        f1_50 = (2 * p50 * r50 / (p50 + r50)) if (p50 + r50) > 0 else 0.0

        # Evaluate across IoU thresholds 0.50:0.05:0.95
        iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
        map_per_thresh: List[float] = []
        gt_classes = {g.class_id for g in ground_truths}
        for thr in iou_thresholds:
            _, _, _, _, _, ap_dict = cls.evaluate_at_iou(predictions, ground_truths, thr)
            vals = [ap_dict.get(c, 0.0) for c in gt_classes]
            map_per_thresh.append(float(np.mean(vals)) if vals else 0.0)

        map50 = map_per_thresh[0]
        map50_95 = float(np.mean(map_per_thresh)) if map_per_thresh else 0.0

        if pred_counts_per_frame is None or gt_counts_per_frame is None:
            pred_counts_per_frame = [sum(1 for p in predictions if p.frame_index == f) for f in frames]
            gt_counts_per_frame = [sum(1 for g in ground_truths if g.frame_index == f) for f in frames]

        count_stats = cls.evaluate_counting(pred_counts_per_frame, gt_counts_per_frame)

        return DetectionEvalReport(
            precision_at_50=round(p50, 4),
            recall_at_50=round(r50, 4),
            f1_at_50=round(f1_50, 4),
            map50=round(map50, 4),
            map50_95=round(map50_95, 4),
            per_class_ap50=ap50_map,
            true_positives_50=tp50,
            false_positives_50=fp50,
            false_negatives_50=fn50,
            counting_mae=count_stats["mae"],
            counting_rmse=count_stats["rmse"],
            mean_counting_error=count_stats["mean_error"],
            frames_evaluated=len(frames),
            ground_truth_available=True,
            note=note,
        )

    @staticmethod
    def load_yolo_labels(
        labels_dir: str | Path,
        img_width: int = 1280,
        img_height: int = 720,
    ) -> List[BoxAnnotation]:
        """
        Load YOLO-format `.txt` annotations (`class_id cx cy w h` normalized in [0,1]).
        Expects files sorted lexicographically (e.g., frame_0000.txt -> frame_index=0).
        """
        path = Path(labels_dir)
        if not path.exists():
            raise FileNotFoundError(f"YOLO labels directory not found: {labels_dir}")
        annotations: List[BoxAnnotation] = []
        for frame_idx, txt_file in enumerate(sorted(path.glob("*.txt"))):
            with open(txt_file, encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    cx, cy, w, h = [float(v) for v in parts[1:5]]
                    x1 = (cx - w / 2.0) * img_width
                    y1 = (cy - h / 2.0) * img_height
                    x2 = (cx + w / 2.0) * img_width
                    y2 = (cy + h / 2.0) * img_height
                    annotations.append(BoxAnnotation(
                        frame_index=frame_idx,
                        class_id=cls_id,
                        bbox_xyxy=(x1, y1, x2, y2),
                        confidence=1.0,
                    ))
        return annotations

    @staticmethod
    def inspect_dataset_availability(dataset_dir: str | Path) -> dict:
        """Report whether a real benchmark dataset (e.g. UA-DETRAC) is present locally."""
        p = Path(dataset_dir)
        if not p.exists():
            return {
                "available": False,
                "path": str(p),
                "required_formats": [
                    "YOLO TXT: <frame>.txt with 'class_id cx cy w h' normalized [0..1]",
                    "COCO JSON / UA-DETRAC XML converted to BoxAnnotation",
                ],
                "limitation": "Ground-truth benchmark dataset (e.g., UA-DETRAC) is not present locally.",
            }
        label_files = list(p.rglob("*.txt")) + list(p.rglob("*.xml")) + list(p.rglob("*.json"))
        video_files = list(p.rglob("*.mp4")) + list(p.rglob("*.avi"))
        return {
            "available": len(label_files) > 0,
            "path": str(p),
            "label_files_found": len(label_files),
            "video_files_found": len(video_files),
            "required_formats": [
                "YOLO TXT: <frame>.txt with 'class_id cx cy w h' normalized [0..1]",
                "COCO JSON / UA-DETRAC XML converted to BoxAnnotation",
            ],
        }
