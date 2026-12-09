"""Vehicle counting tests."""

import cv2
import time

from config.settings import (
    VIDEO_SOURCES,
    OUTPUT_DIR,
    FRAME_WIDTH,
    FRAME_HEIGHT
)

from vision.vehicle_tracker import VehicleTracker

from traffic_analysis.vehicle_counter import VehicleCounter


def main():

    video_path = VIDEO_SOURCES["North"]

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("ERROR: Cannot open traffic video.")
        return

    tracker = VehicleTracker()

    counter = VehicleCounter(line_y=300)

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps <= 0:
        source_fps = 10

    output_folder = OUTPUT_DIR / "processed_videos"

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_folder / "north_counted.mp4"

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
    print("VEHICLE COUNTING AND FLOW ANALYSIS")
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

            stats = counter.update(tracks)

            frame = tracker.draw_tracks(
                frame,
                tracks
            )

            frame = counter.draw_line(frame)

            video_elapsed = frame_count / source_fps

            flow_rate = counter.get_flow_rate(
                video_elapsed
            )

            elapsed = time.perf_counter() - start_time

            processing_fps = 1 / max(
                elapsed, 0.000001
            )

            cv2.rectangle(
                frame,
                (10, 10),
                (350, 270),
                (15, 15, 15),
                -1
            )

            lines = [
                "TRAFFIC AI | VEHICLE COUNTING",
                f"Active Vehicles: {len(tracks)}",
                f"Total Crossed: {stats['total']}",
                f"Upward: {stats['up']}",
                f"Downward: {stats['down']}",
                f"Cars: {stats['classes']['Car']}",
                f"Motorcycles: {stats['classes']['Motorcycle']}",
                f"Buses: {stats['classes']['Bus']}",
                f"Trucks: {stats['classes']['Truck']}",
                f"Flow: {flow_rate:.1f} vehicles/min",
                f"FPS: {processing_fps:.1f}"
            ]

            for index, text in enumerate(lines):

                cv2.putText(
                    frame,
                    text,
                    (20, 30 + index * 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (0, 255, 0) if index == 0
                    else (255, 255, 255),
                    1
                )

            writer.write(frame)

            cv2.imshow(
                "Traffic AI - Vehicle Counting",
                frame
            )

            print(
                f"Frame {frame_count} | "
                f"Active: {len(tracks)} | "
                f"Crossed: {stats['total']} | "
                f"Flow: {flow_rate:.1f} veh/min"
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    final_stats = counter.get_statistics()

    duration = frame_count / source_fps

    print("\n" + "=" * 55)
    print("VEHICLE COUNTING COMPLETED")
    print("=" * 55)

    print("Frames processed:", frame_count)
    print("Video duration:", round(duration, 2))
    print("Unique track IDs:", tracker.get_unique_count())

    print("Total crossed:", final_stats["total"])
    print("Upward:", final_stats["up"])
    print("Downward:", final_stats["down"])

    for vehicle_type, count in final_stats["classes"].items():
        print(f"{vehicle_type}: {count}")

    print(
        "Traffic flow:",
        round(counter.get_flow_rate(duration), 2),
        "vehicles/min"
    )

    print("Output saved:", output_path)


if __name__ == "__main__":
    main()
