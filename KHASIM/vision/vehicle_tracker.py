"""Multi-object vehicle tracking."""

import cv2

from ultralytics import YOLO

from config.settings import (
    YOLO_MODEL,
    DEVICE,
    IMAGE_SIZE,
    VEHICLE_CLASSES,
    VEHICLE_COLORS
)


class VehicleTracker:

    def __init__(self):

        print("Initializing ByteTrack vehicle tracker...")

        self.model = YOLO(str(YOLO_MODEL))
        self.unique_ids = set()

        print("Vehicle tracker initialized.")

    def track(self, frame):

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            device=DEVICE,
            imgsz=IMAGE_SIZE,
            conf=0.25,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False
        )

        tracks = []

        counts = {
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0
        }

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                if box.id is None:
                    continue

                track_id = int(box.id.item())
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

                vehicle_type = VEHICLE_CLASSES.get(
                    class_id, "Unknown"
                )

                if vehicle_type == "Unknown":
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                self.unique_ids.add(track_id)

                counts[vehicle_type] += 1

                tracks.append({
                    "track_id": track_id,
                    "class_id": class_id,
                    "vehicle_type": vehicle_type,
                    "confidence": confidence,
                    "bbox": (x1, y1, x2, y2),
                    "center": (center_x, center_y)
                })

        return tracks, counts

    def draw_tracks(self, frame, tracks):

        for vehicle in tracks:

            x1, y1, x2, y2 = vehicle["bbox"]

            track_id = vehicle["track_id"]

            vehicle_type = vehicle["vehicle_type"]

            color = VEHICLE_COLORS.get(
                vehicle_type,
                (255, 255, 255)
            )

            label = f"{vehicle_type} ID:{track_id}"

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(15, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

            cv2.circle(
                frame,
                vehicle["center"],
                4,
                color,
                -1
            )

        return frame

    def get_unique_count(self):

        return len(self.unique_ids)
