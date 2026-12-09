"""YOLO-based vehicle detection."""

import cv2

from ultralytics import YOLO

from config.settings import (
    YOLO_MODEL,
    DEVICE,
    IMAGE_SIZE,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    VEHICLE_CLASSES,
    VEHICLE_COLORS
)


class VehicleDetector:

    def __init__(self):

        print("Loading YOLO11 vehicle detector...")

        self.model = YOLO(str(YOLO_MODEL))

        print("Vehicle detector initialized.")

    def detect(self, frame):

        results = self.model.predict(
            source=frame,
            device=DEVICE,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False
        )

        detections = []

        counts = {
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0
        }

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls.item())

                confidence = float(box.conf.item())

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                vehicle_type = VEHICLE_CLASSES.get(
                    class_id, "Unknown"
                )

                if vehicle_type == "Unknown":
                    continue

                counts[vehicle_type] += 1

                detections.append({
                    "class_id": class_id,
                    "vehicle_type": vehicle_type,
                    "confidence": confidence,
                    "bbox": (x1, y1, x2, y2)
                })

        return detections, counts

    def draw_detections(self, frame, detections):

        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]

            vehicle_type = detection["vehicle_type"]

            confidence = detection["confidence"]

            color = VEHICLE_COLORS.get(
                vehicle_type,
                (255, 255, 255)
            )

            label = f"{vehicle_type} {confidence:.2f}"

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

        return frame
