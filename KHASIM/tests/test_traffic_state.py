
import cv2
import csv
import time

from config.settings import (
    VIDEO_SOURCES,
    OUTPUT_DIR,
    FRAME_WIDTH,
    FRAME_HEIGHT
)

from vision.vehicle_tracker import VehicleTracker

from traffic_analysis.vehicle_counter import VehicleCounter

from traffic_analysis.traffic_state import TrafficStateAnalyzer


def main():

    video_path = VIDEO_SOURCES["North"]

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("ERROR: Cannot open video.")
        return

    tracker = VehicleTracker()

    counter = VehicleCounter(line_y=300)

    analyzer = TrafficStateAnalyzer(
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT
    )

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps <= 0:
        source_fps = 10

    video_folder = OUTPUT_DIR / "processed_videos"
    report_folder = OUTPUT_DIR / "reports"

    video_folder.mkdir(
        parents=True, exist_ok=True
    )

    report_folder.mkdir(
        parents=True, exist_ok=True
    )

    output_path = video_folder / "north_analyzed.mp4"

    csv_path = report_folder / "north_traffic_state.csv"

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
    history = []

    congestion_colors = {
        "LOW": (0, 255, 0),
        "MEDIUM": (0, 255, 255),
        "HIGH": (0, 165, 255),
        "SEVERE": (0, 0, 255)
    }

    print("=" * 55)
    print("INTELLIGENT TRAFFIC CONTROL SYSTEM")
    print("TRAFFIC STATE ANALYSIS")
    print("=" * 55)

    print("Press Q to exit.")

    try:

        while True:

            start_time = time.perf_counter()

            success, frame = cap.read()

            if not success:
                break

            frame_count += 1

            timestamp = (
                frame_count - 1
            ) / source_fps

            frame = cv2.resize(
                frame,
                (FRAME_WIDTH, FRAME_HEIGHT)
            )

            tracks, counts = tracker.track(frame)

            crossing_stats = counter.update(tracks)

            state = analyzer.analyze(
                tracks, timestamp
            )

            state_vector = analyzer.get_state_vector(
                state
            )

            history.append({
                "frame": frame_count,
                "timestamp": round(timestamp, 2),
                **state,
                "total_crossed": crossing_stats["total"]
            })

            frame = tracker.draw_tracks(
                frame, tracks
            )

            frame = counter.draw_line(frame)

            elapsed = time.perf_counter() - start_time

            fps = 1 / max(elapsed, 0.000001)

            cv2.rectangle(
                frame,
                (10, 10),
                (365, 265),
                (15, 15, 15),
                -1
            )

            lines = [
                "TRAFFIC AI | STATE ANALYSIS",
                f"Vehicles: {state['vehicle_count']}",
                f"PCU: {state['pcu']}",
                f"Occupancy: {state['density']}%",
                f"Queue Estimate: {state['queue_length']}",
                f"Avg Stop Time: {state['average_waiting_time']}s",
                f"Congestion: {state['congestion']}",
                f"Total Crossed: {crossing_stats['total']}",
                f"Processing FPS: {fps:.1f}"
            ]

            for index, text in enumerate(lines):

                color = (255, 255, 255)

                if index == 0:
                    color = (0, 255, 0)

                elif index == 6:
                    color = congestion_colors[
                        state["congestion"]
                    ]

                cv2.putText(
                    frame,
                    text,
                    (20, 32 + index * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    1
                )

            writer.write(frame)

            cv2.imshow(
                "Traffic AI - State Analysis",
                frame
            )

            print(
                f"Frame {frame_count} | "
                f"Vehicles: {state['vehicle_count']} | "
                f"PCU: {state['pcu']} | "
                f"Density: {state['density']}% | "
                f"Queue: {state['queue_length']} | "
                f"Wait: {state['average_waiting_time']}s | "
                f"{state['congestion']}"
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    if not history:
        print("No frames processed.")
        return

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        csv_writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        csv_writer.writeheader()
        csv_writer.writerows(history)

    print("\n" + "=" * 55)
    print("TRAFFIC STATE ANALYSIS COMPLETED")
    print("=" * 55)

    print("Frames processed:", frame_count)

    print("Final state vector:", state_vector)

    print(
        "Maximum PCU:",
        max(row["pcu"] for row in history)
    )

    print(
        "Maximum queue estimate:",
        max(row["queue_length"] for row in history)
    )

    print(
        "Average visible vehicles:",
        round(
            sum(
                row["vehicle_count"]
                for row in history
            ) / len(history),
            2
        )
    )

    print("Video saved:", output_path)
    print("CSV report saved:", csv_path)


if __name__ == "__main__":
    main()
