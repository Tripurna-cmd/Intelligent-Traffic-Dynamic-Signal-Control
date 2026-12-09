"""Test four-direction vehicle tracking on Songdo intersection video."""

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import OUTPUT_DIR
from tests.test_intersection_roi import assign_direction, build_pixel_rois, draw_rois
from vision.vehicle_tracker import VehicleTracker

VIDEO_DIR = ROOT / "datasets" / "songdo_traffic" / "videos"
SCREENSHOT_DIR = OUTPUT_DIR / "screenshots"
MAX_FRAMES = 150


def main() -> None:
    videos = sorted(VIDEO_DIR.glob("*.mp4"))
    if not videos:
        print(f"No .mp4 files found in {VIDEO_DIR}. Run download_songdo.py first.")
        return

    video_path = videos[0]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    tracker = VehicleTracker()
    rois = None
    unique_by_direction: dict[str, set[int]] = {
        "North": set(),
        "South": set(),
        "East": set(),
        "West": set(),
    }
    last_annotated = None

    try:
        for frame_idx in range(1, MAX_FRAMES + 1):
            success, frame = cap.read()
            if not success or frame is None:
                break

            if rois is None:
                height, width = frame.shape[:2]
                rois = build_pixel_rois(width, height)

            tracks, _ = tracker.track(frame)
            active_counts = {"North": 0, "South": 0, "East": 0, "West": 0}

            for track in tracks:
                direction = assign_direction(track["center"], rois)
                if direction is not None:
                    active_counts[direction] += 1
                    unique_by_direction[direction].add(track["track_id"])

            annotated = draw_rois(frame.copy(), rois)
            annotated = tracker.draw_tracks(annotated, tracks)
            last_annotated = annotated

            if frame_idx == 1 or frame_idx % 25 == 0:
                print(
                    f"Frame {frame_idx:3d} | Active: {len(tracks):2d} | "
                    f"Unique Total: {tracker.get_unique_count():3d} | "
                    f"N:{active_counts['North']:2d} "
                    f"S:{active_counts['South']:2d} "
                    f"E:{active_counts['East']:2d} "
                    f"W:{active_counts['West']:2d}"
                )

        print("\nUnique tracked vehicles per approach:")
        for direction, track_ids in unique_by_direction.items():
            print(f"  {direction}: {len(track_ids)}")

        if last_annotated is not None:
            SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
            out_path = SCREENSHOT_DIR / f"{video_path.stem}_four_dir_tracking.jpg"
            cv2.imwrite(str(out_path), last_annotated)
            print(f"Tracking preview saved to: {out_path}")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
