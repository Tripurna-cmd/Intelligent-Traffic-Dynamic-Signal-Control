"""Vehicle tracking tests."""

import cv2
import time

from config.settings import (
    VIDEO_SOURCES,
    OUTPUT_DIR,
    FRAME_WIDTH,
    FRAME_HEIGHT
)

from vision.vehicle_tracker import VehicleTracker


def main():

    video_path = VIDEO_SOURCES["North"]

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("ERROR: Cannot open video.")
        return

    tracker = VehicleTracker()

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps <= 0:
        source_fps = 10

    output_folder = OUTPUT_DIR / "processed_videos"

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_folder / "north_tracked.mp4"

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        source_fps,
        (FRAME_WIDTH, FRAME_HEIGHT)
    )

    if not writer.isOpened():
        cap.release()
        print("ERROR: Cannot create output video.")
        return

    frame_count = 0

    print("=" * 55)
    print("INTELLIGENT TRAFFIC CONTROL SYSTEM")
    print("BYTETRACK VEHICLE TRACKING")
    print("=" * 55)

    print("Press Q to exit.")

    try:

        while True:

            start_time = time.perf_counter()

            success, frame = cap.read()

            if not success:
                print("Video completed.")
                break

            frame_count += 1

            frame = cv2.resize(
                frame,
                (FRAME_WIDTH, FRAME_HEIGHT)
            )

            tracks, counts = tracker.track(frame)

            frame = tracker.draw_tracks(
                frame,
                tracks
            )

            active_vehicles = len(tracks)

            unique_vehicles = tracker.get_unique_count()

            elapsed = time.perf_counter() - start_time

            processing_fps = 1 / max(elapsed, 0.000001)

            # Monitoring HUD
            cv2.rectangle(
                frame,
                (10, 10),
                (360, 240),
                (15, 15, 15),
                -1
            )

            lines = [
                "TRAFFIC AI | BYTETRACK",
                f"Active Vehicles: {active_vehicles}",
                f"Unique Track IDs: {unique_vehicles}",
                f"Cars: {counts['Car']}",
                f"Motorcycles: {counts['Motorcycle']}",
                f"Buses: {counts['Bus']}",
                f"Trucks: {counts['Truck']}",
                f"Processing FPS: {processing_fps:.1f}",
                f"Frame: {frame_count}"
            ]

            for index, text in enumerate(lines):

                cv2.putText(
                    frame,
                    text,
                    (20, 32 + index * 23),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0) if index == 0
                    else (255, 255, 255),
                    1
                )

            writer.write(frame)

            cv2.imshow(
                "Traffic AI - ByteTrack Tracking",
                frame
            )

            print(
                f"Frame {frame_count} | "
                f"Active: {active_vehicles} | "
                f"Unique IDs: {unique_vehicles} | "
                f"FPS: {processing_fps:.1f}"
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print("\n" + "=" * 55)
    print("VEHICLE TRACKING COMPLETED")
    print("Frames processed:", frame_count)
    print("Unique track IDs:", tracker.get_unique_count())
    print("Output saved:", output_path)
    print("=" * 55)


if __name__ == "__main__":
    main()
