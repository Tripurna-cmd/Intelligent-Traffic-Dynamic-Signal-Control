
import cv2


class VehicleCounter:

    def __init__(self, line_y=300):

        self.line_y = line_y

        self.previous_positions = {}
        self.counted_ids = set()

        self.total_count = 0
        self.up_count = 0
        self.down_count = 0

        self.class_counts = {
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0
        }

    def update(self, tracks):

        for vehicle in tracks:

            track_id = vehicle["track_id"]
            vehicle_type = vehicle["vehicle_type"]

            center_x, center_y = vehicle["center"]

            previous_y = self.previous_positions.get(
                track_id
            )

            if previous_y is not None:

                crossed_down = (
                    previous_y < self.line_y
                    and center_y >= self.line_y
                )

                crossed_up = (
                    previous_y >= self.line_y
                    and center_y < self.line_y
                )

                if (
                    track_id not in self.counted_ids
                    and (crossed_down or crossed_up)
                ):

                    self.counted_ids.add(track_id)

                    self.total_count += 1

                    if crossed_down:
                        self.down_count += 1

                    if crossed_up:
                        self.up_count += 1

                    if vehicle_type in self.class_counts:
                        self.class_counts[vehicle_type] += 1

                    print(
                        f"[COUNTED] {vehicle_type} "
                        f"ID:{track_id} | "
                        f"Total: {self.total_count}"
                    )

            self.previous_positions[track_id] = center_y

        return self.get_statistics()

    def get_statistics(self):

        return {
            "total": self.total_count,
            "up": self.up_count,
            "down": self.down_count,
            "classes": self.class_counts.copy()
        }

    def draw_line(self, frame):

        width = frame.shape[1]

        cv2.line(
            frame,
            (0, self.line_y),
            (width - 1, self.line_y),
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "VIRTUAL COUNTING LINE",
            (10, self.line_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        return frame

    def get_flow_rate(self, elapsed_seconds):

        if elapsed_seconds <= 0:
            return 0.0

        return (
            self.total_count / elapsed_seconds
        ) * 60
