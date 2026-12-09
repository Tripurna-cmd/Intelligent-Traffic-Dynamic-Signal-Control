"""Vehicle detection tests."""

import cv2
import time

from config.settings import (
    VIDEO_SOURCES,
    OUTPUT_DIR,
    FRAME_WIDTH,
    FRAME_HEIGHT
)

from vision.vehicle_detector import VehicleDetector


def main():

    video_path = VIDEO_SOURCES["North"]

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("ERROR: Cannot open traffic video.")
        return

    detector = VehicleDetector()

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps <= 0:
        source_fps = 10

    output_folder = OUTPUT_DIR / "processed_videos"

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_folder / "north_detected.mp4"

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
    print("YOLO11 VEHICLE DETECTION")
    print("=" * 55)

    print("Video:", video_path.name)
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

            detections, counts = detector.detect(frame)

            frame = detector.draw_detections(
                frame,
                detections
            )

            total_vehicles = sum(counts.values())

            elapsed = time.perf_counter() - start_time

            processing_fps = 1 / max(elapsed, 0.000001)

            # Traffic monitoring HUD
            cv2.rectangle(
                frame,
                (10, 10),
                (330, 205),
                (15, 15, 15),
                -1
            )

            lines = [
                "TRAFFIC AI | NORTH",
                f"Total Vehicles: {total_vehicles}",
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
                    (20, 30 + index * 23),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0) if index == 0
                    else (255, 255, 255),
                    1
                )

            writer.write(frame)

            cv2.imshow(
                "Traffic AI - Vehicle Detection",
                frame
            )

            print(
                f"Frame {frame_count} | "
                f"Vehicles: {total_vehicles} | "
                f"FPS: {processing_fps:.1f}"
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print("\n" + "=" * 55)
    print("VEHICLE DETECTION COMPLETED")
    print("Frames processed:", frame_count)
    print("Output saved:", output_path)
    print("=" * 55)


if __name__ == "__main__":
    main()
