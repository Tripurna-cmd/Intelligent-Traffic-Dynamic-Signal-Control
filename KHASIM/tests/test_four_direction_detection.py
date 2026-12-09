
import cv2
import numpy as np
import json
import csv
import time
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = (
    PROJECT_ROOT / "datasets" / "songdo_traffic" / "videos"
)

ROI_PATH = (
    PROJECT_ROOT / "outputs"
    / "intersection_roi" / "roi_config.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "four_direction_detection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Detection settings
CONFIDENCE = 0.25
IMAGE_SIZE = 1280
FRAME_SKIP = 5
DISPLAY_WIDTH = 1280

# COCO vehicle classes
VEHICLE_CLASSES = [2, 3, 5, 7]

COLORS = {
    "North": (255, 100, 30),
    "South": (50, 220, 50),
    "East": (0, 165, 255),
    "West": (220, 50, 180)
}

# Load ROI configuration
with open(ROI_PATH, "r") as file:
    config = json.load(file)

VIDEO_PATH = VIDEO_DIR / config["video"]

ROIS = {
    direction: np.array(points, dtype=np.int32)
    for direction, points in config["regions"].items()
}


def get_vehicle_direction(cx, cy):

    for direction, polygon in ROIS.items():

        inside = cv2.pointPolygonTest(
            polygon,
            (float(cx), float(cy)),
            False
        )

        if inside >= 0:
            return direction

    return None


def draw_regions(frame):

    overlay = frame.copy()

    for direction, polygon in ROIS.items():

        cv2.fillPoly(
            overlay,
            [polygon],
            COLORS[direction]
        )

    frame = cv2.addWeighted(
        overlay, 0.15,
        frame, 0.85,
        0
    )

    for direction, polygon in ROIS.items():

        cv2.polylines(
            frame,
            [polygon],
            True,
            COLORS[direction],
            4
        )

    return frame


def draw_dashboard(frame, counts, fps):

    height, width = frame.shape[:2]

    panel = np.zeros(
        (height, 350, 3),
        dtype=np.uint8
    )

    panel[:] = (22, 22, 22)

    cv2.putText(
        panel, "TRAFFIC MONITOR",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (255, 255, 255), 2
    )

    y = 130

    for direction, count in counts.items():

        color = COLORS[direction]

        cv2.rectangle(
            panel,
            (15, y - 45),
            (335, y + 35),
            (45, 45, 45),
            -1
        )

        cv2.putText(
            panel,
            f"{direction}: {count}",
            (30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, color, 2
        )

        y += 110

    total = sum(counts.values())

    cv2.putText(
        panel,
        f"Total: {total}",
        (20, y + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (255, 255, 255), 2
    )

    cv2.putText(
        panel,
        f"Processing FPS: {fps:.1f}",
        (20, y + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (180, 180, 180), 2
    )

    cv2.putText(
        panel,
        "Press Q to exit",
        (20, height - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (200, 200, 200), 1
    )

    return np.hstack((frame, panel))


def main():

    print("=" * 60)
    print("FOUR-DIRECTION VEHICLE DETECTION")
    print("=" * 60)

    print("Loading YOLO11 Nano model...")

    model = YOLO("yolo11n.pt")

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width != config["width"] or height != config["height"]:
        cap.release()
        raise ValueError("Video and ROI dimensions do not match")

    print(f"Video: {VIDEO_PATH.name}")
    print(f"Source FPS: {source_fps:.2f}")
    print(f"Resolution: {width} x {height}")
    print(f"Frame skip: {FRAME_SKIP}")
    print("Device: CPU")

    frame_number = 0
    processed_frames = 0
    last_output = None

    csv_path = OUTPUT_DIR / "direction_counts.csv"

    try:

        with open(csv_path, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "Frame",
                "Time_seconds",
                "North",
                "South",
                "East",
                "West",
                "Total"
            ])

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                frame_number += 1

                if frame_number % FRAME_SKIP != 0:
                    continue

                start_time = time.perf_counter()

                counts = {
                    "North": 0,
                    "South": 0,
                    "East": 0,
                    "West": 0
                }

                results = model.predict(
                    frame,
                    imgsz=IMAGE_SIZE,
                    conf=CONFIDENCE,
                    classes=VEHICLE_CLASSES,
                    device="cpu",
                    verbose=False
                )

                annotated = draw_regions(frame)

                for result in results:

                    for box in result.boxes:

                        x1, y1, x2, y2 = map(
                            int,
                            box.xyxy[0].tolist()
                        )

                        class_id = int(box.cls.item())
                        confidence = float(box.conf.item())

                        cx = (x1 + x2) // 2
                        cy = (y1 + y2) // 2

                        direction = get_vehicle_direction(
                            cx, cy
                        )

                        # Ignore vehicles outside incoming ROIs
                        if direction is None:
                            continue

                        counts[direction] += 1

                        color = COLORS[direction]

                        label = (
                            f"{model.names[class_id]} "
                            f"{confidence:.2f}"
                        )

                        cv2.rectangle(
                            annotated,
                            (x1, y1),
                            (x2, y2),
                            color,
                            3
                        )

                        cv2.circle(
                            annotated,
                            (cx, cy),
                            4,
                            color,
                            -1
                        )

                        cv2.putText(
                            annotated,
                            label,
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2
                        )

                processed_frames += 1

                elapsed = time.perf_counter() - start_time
                processing_fps = 1 / max(elapsed, 0.001)

                total = sum(counts.values())

                video_time = (
                    (frame_number - 1) / source_fps
                    if source_fps > 0 else 0
                )

                writer.writerow([
                    frame_number,
                    round(video_time, 2),
                    counts["North"],
                    counts["South"],
                    counts["East"],
                    counts["West"],
                    total
                ])

                print(
                    f"Frame {frame_number:05d} | "
                    f"N: {counts['North']:02d} | "
                    f"S: {counts['South']:02d} | "
                    f"E: {counts['East']:02d} | "
                    f"W: {counts['West']:02d} | "
                    f"Total: {total:02d} | "
                    f"FPS: {processing_fps:.2f}"
                )

                display_height = int(
                    height * DISPLAY_WIDTH / width
                )

                display = cv2.resize(
                    annotated,
                    (DISPLAY_WIDTH, display_height)
                )

                display = draw_dashboard(
                    display,
                    counts,
                    processing_fps
                )

                last_output = display

                cv2.namedWindow(
                    "Four Direction Vehicle Detection",
                    cv2.WINDOW_NORMAL
                )

                cv2.imshow(
                    "Four Direction Vehicle Detection",
                    display
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        if last_output is not None:

            cv2.imwrite(
                str(OUTPUT_DIR / "detection_result.jpg"),
                last_output
            )

    print("\n" + "=" * 60)
    print("FOUR-DIRECTION DETECTION COMPLETED")
    print(f"Processed frames: {processed_frames}")
    print(f"CSV report: {csv_path}")
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
