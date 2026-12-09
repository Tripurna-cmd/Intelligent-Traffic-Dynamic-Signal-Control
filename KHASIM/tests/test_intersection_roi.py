
import cv2
import numpy as np
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "songdo_traffic"
    / "videos"
    / "S_D10_2022-10-07_PM5_60s.mp4"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "intersection_roi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Reference image coordinates
REFERENCE_WIDTH = 1649
REFERENCE_HEIGHT = 928

# Incoming traffic lane polygons
REFERENCE_ROIS = {
    "North": [
        (720, 0),
        (841, 0),
        (841, 219),
        (721, 202)
    ],

    "South": [
        (820, 752),
        (912, 752),
        (912, 927),
        (820, 927)
    ],

    "East": [
        (1038, 337),
        (1648, 340),
        (1648, 488),
        (1038, 488)
    ],

    "West": [
        (0, 489),
        (589, 489),
        (584, 615),
        (0, 615)
    ]
}

# OpenCV BGR colors
COLORS = {
    "North": (255, 100, 30),
    "South": (50, 220, 50),
    "East": (0, 165, 255),
    "West": (220, 50, 180)
}


def get_scaled_rois(width, height):

    rois = {}

    for direction, points in REFERENCE_ROIS.items():

        scaled = [
            (
                int(x / REFERENCE_WIDTH * width),
                int(y / REFERENCE_HEIGHT * height)
            )
            for x, y in points
        ]

        rois[direction] = np.array(
            scaled,
            dtype=np.int32
        )

    return rois


def draw_rois(frame, rois):

    overlay = frame.copy()

    for direction, polygon in rois.items():

        color = COLORS[direction]

        cv2.fillPoly(
            overlay,
            [polygon],
            color
        )

    result = cv2.addWeighted(
        overlay, 0.25,
        frame, 0.75,
        0
    )

    for direction, polygon in rois.items():

        color = COLORS[direction]

        cv2.polylines(
            result,
            [polygon],
            True,
            color,
            4
        )

        center = polygon.mean(axis=0).astype(int)

        cv2.putText(
            result,
            direction.upper(),
            (center[0] - 50, center[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            3
        )

    return result


def main():

    print("=" * 60)
    print("FOUR-DIRECTION INTERSECTION ROI TEST")
    print("=" * 60)

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print("ERROR: Unable to open video.")
        return

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    # Use the same middle frame as our previous test
    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        total_frames // 2
    )

    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("ERROR: Unable to read frame.")
        return

    height, width = frame.shape[:2]

    print(f"Video: {VIDEO_PATH.name}")
    print(f"Resolution: {width} x {height}")

    rois = get_scaled_rois(width, height)

    for direction, polygon in rois.items():

        print(f"\n{direction.upper()} ROI:")

        print(polygon.tolist())

    result = draw_rois(frame, rois)

    # Save ROI configuration
    config = {
        "video": VIDEO_PATH.name,
        "width": width,
        "height": height,
        "regions": {
            direction: polygon.tolist()
            for direction, polygon in rois.items()
        }
    }

    config_path = OUTPUT_DIR / "roi_config.json"

    with open(config_path, "w") as file:
        json.dump(config, file, indent=4)

    # Save annotated image
    image_path = OUTPUT_DIR / "four_direction_roi.jpg"

    cv2.imwrite(str(image_path), result)

    print("\nROI configuration saved:")
    print(config_path)

    print("\nROI image saved:")
    print(image_path)

    # Resize for laptop display
    display_width = 1280
    display_height = int(
        height * display_width / width
    )

    display = cv2.resize(
        result,
        (display_width, display_height)
    )

    cv2.imshow(
        "Four Direction Intersection ROI",
        display
    )

    print("\nPress any key to close the window.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\nROI TEST COMPLETED")


if __name__ == "__main__":
    main()
