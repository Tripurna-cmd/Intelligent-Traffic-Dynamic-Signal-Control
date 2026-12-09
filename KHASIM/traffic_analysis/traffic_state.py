
import math


class TrafficStateAnalyzer:

    PCU_WEIGHTS = {
        "Car": 1.0,
        "Motorcycle": 0.5,
        "Bus": 3.0,
        "Truck": 3.0
    }

    def __init__(
        self,
        frame_width=960,
        frame_height=540,
        stopped_speed=15.0,
        stop_duration=1.0
    ):

        self.frame_width = frame_width
        self.frame_height = frame_height

        self.stopped_speed = stopped_speed
        self.stop_duration = stop_duration

        self.previous_positions = {}
        self.waiting_times = {}

    def analyze(self, tracks, timestamp):

        vehicle_count = len(tracks)

        total_pcu = 0.0
        occupied_area = 0.0
        queue_length = 0
        total_waiting_time = 0.0

        current_ids = set()

        for vehicle in tracks:

            track_id = vehicle["track_id"]
            vehicle_type = vehicle["vehicle_type"]

            current_ids.add(track_id)

            center_x, center_y = vehicle["center"]

            x1, y1, x2, y2 = vehicle["bbox"]

            total_pcu += self.PCU_WEIGHTS.get(
                vehicle_type, 1.0
            )

            box_area = max(0, x2 - x1) * max(
                0, y2 - y1
            )

            occupied_area += box_area

            previous = self.previous_positions.get(
                track_id
            )

            if track_id not in self.waiting_times:
                self.waiting_times[track_id] = 0.0

            if previous is not None:

                old_x, old_y, old_time = previous

                delta_time = timestamp - old_time

                if 0 < delta_time <= 0.5:

                    distance = math.hypot(
                        center_x - old_x,
                        center_y - old_y
                    )

                    speed = distance / delta_time

                    if speed < self.stopped_speed:

                        self.waiting_times[
                            track_id
                        ] += delta_time

                    else:

                        self.waiting_times[
                            track_id
                        ] = 0.0

                else:
                    self.waiting_times[track_id] = 0.0

            self.previous_positions[track_id] = (
                center_x,
                center_y,
                timestamp
            )

            waiting_time = self.waiting_times[
                track_id
            ]

            total_waiting_time += waiting_time

            if waiting_time >= self.stop_duration:
                queue_length += 1

        # Remove inactive vehicle records
        for track_id in list(self.previous_positions):

            if track_id not in current_ids:

                self.previous_positions.pop(
                    track_id, None
                )

                self.waiting_times.pop(
                    track_id, None
                )

        frame_area = (
            self.frame_width * self.frame_height
        )

        density = min(
            100.0,
            (occupied_area / frame_area) * 100
        )

        average_waiting = (
            total_waiting_time / vehicle_count
            if vehicle_count > 0
            else 0.0
        )

        if total_pcu < 5:
            congestion = "LOW"

        elif total_pcu < 10:
            congestion = "MEDIUM"

        elif total_pcu < 20:
            congestion = "HIGH"

        else:
            congestion = "SEVERE"

        return {
            "vehicle_count": vehicle_count,
            "pcu": round(total_pcu, 2),
            "density": round(density, 2),
            "queue_length": queue_length,
            "average_waiting_time": round(
                average_waiting, 2
            ),
            "total_waiting_time": round(
                total_waiting_time, 2
            ),
            "congestion": congestion
        }

    def get_state_vector(self, state):

        return [
            float(state["vehicle_count"]),
            float(state["pcu"]),
            float(state["density"]),
            float(state["queue_length"]),
            float(state["average_waiting_time"])
        ]
