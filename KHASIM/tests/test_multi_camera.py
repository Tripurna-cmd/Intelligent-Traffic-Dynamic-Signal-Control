
import cv2
import numpy as np
import csv
import time

from config.settings import DIRECTIONS, OUTPUT_DIR
from vision.camera_manager import CameraManager
from traffic_analysis.intersection_state import IntersectionState


def draw_hud(frame, direction, state):

    cv2.rectangle(
        frame, (10, 10), (330, 180),
        (15, 15, 15), -1
    )

    lines = [
        f"{direction.upper()} CAMERA",
        f"Vehicles: {state['vehicle_count']}",
        f"PCU: {state['pcu']}",
        f"Occupancy: {state['density']}%",
        f"Queue: {state['queue_length']}",
        f"Wait: {state['average_waiting_time']}s",
        f"Congestion: {state['congestion']}"
    ]

    for index, text in enumerate(lines):

        cv2.putText(
            frame,
            text,
            (20, 30 + index * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0) if index == 0
            else (255, 255, 255),
            1
        )

    return frame


def main():

    camera_manager = CameraManager()
    writer = None
    history = []
    frame_number = 0

    try:

        active_cameras = camera_manager.initialize()

        if active_cameras != 4:
            print("ERROR: Four valid cameras are required.")
            return

        if len(set(camera_manager.fps.values())) != 1:
            print("ERROR: Camera FPS values must match.")
            return

        intersection = IntersectionState()

        video_folder = OUTPUT_DIR / "processed_videos"
        report_folder = OUTPUT_DIR / "reports"

        video_folder.mkdir(parents=True, exist_ok=True)
        report_folder.mkdir(parents=True, exist_ok=True)

        output_path = video_folder / "intersection_monitor.mp4"
        csv_path = report_folder / "intersection_state.csv"

        source_fps = camera_manager.fps["North"]

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            source_fps,
            (1280, 780)
        )

        if not writer.isOpened():
            print("ERROR: Cannot create output video.")
            return

        print("=" * 55)
        print("INTELLIGENT TRAFFIC CONTROL SYSTEM")
        print("FOUR CAMERA INTERSECTION MONITOR")
        print("=" * 55)
        print("Press Q to exit.")

        while True:

            start_time = time.perf_counter()

            frames = camera_manager.read_frames()

            if any(
                frames.get(d) is None
                for d in DIRECTIONS
            ):
                print("End of a camera video.")
                break

            frame_number += 1

            processed = {}

            for direction in DIRECTIONS:

                timestamp = camera_manager.get_timestamp(
                    direction
                )

                frame, state = intersection.process(
                    direction,
                    frames[direction],
                    timestamp
                )

                frame = draw_hud(
                    frame, direction, state
                )

                processed[direction] = cv2.resize(
                    frame, (640, 360)
                )

            top = np.hstack([
                processed["North"],
                processed["South"]
            ])

            bottom = np.hstack([
                processed["East"],
                processed["West"]
            ])

            dashboard = np.vstack([top, bottom])

            summary = intersection.get_summary()

            state_vector = intersection.get_combined_state()

            elapsed = time.perf_counter() - start_time
            fps = 1 / max(elapsed, 0.000001)

            header = np.zeros(
                (60, 1280, 3),
                dtype=np.uint8
            )

            cv2.putText(
                header,
                "INTELLIGENT TRAFFIC CONTROL SYSTEM",
                (20, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            summary_text = (
                f"Vehicles: {summary['total_vehicles']} | "
                f"PCU: {summary['total_pcu']} | "
                f"Queue: {summary['total_queue']} | "
                f"Crossed: {summary['total_crossed']} | "
                f"Batch FPS: {fps:.1f}"
            )

            cv2.putText(
                header,
                summary_text,
                (20, 47),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            dashboard = np.vstack([
                header, dashboard
            ])

            record = {
                "frame": frame_number,
                "timestamp": round(
                    (frame_number - 1) / source_fps, 2
                ),
                **summary
            }

            for direction in DIRECTIONS:

                for key, value in intersection.states[
                    direction
                ].items():

                    record[
                        f"{direction.lower()}_{key}"
                    ] = value

            history.append(record)

            writer.write(dashboard)

            cv2.imshow(
                "Traffic AI - Intersection Monitor",
                dashboard
            )

            print(
                f"Frame {frame_number} | "
                f"North: {intersection.states['North']['vehicle_count']} | "
                f"South: {intersection.states['South']['vehicle_count']} | "
                f"East: {intersection.states['East']['vehicle_count']} | "
                f"West: {intersection.states['West']['vehicle_count']} | "
                f"Total: {summary['total_vehicles']}"
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera_manager.release()

        if writer is not None:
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
    print("MULTI CAMERA TEST COMPLETED")
    print("=" * 55)

    print("Frame batches processed:", frame_number)
    print("State vector size:", len(state_vector))
    print("Final state vector:", state_vector)
    print("Video saved:", output_path)
    print("CSV saved:", csv_path)


if __name__ == "__main__":
    main()
