
from vision.vehicle_tracker import VehicleTracker
from traffic_analysis.vehicle_counter import VehicleCounter
from traffic_analysis.traffic_state import TrafficStateAnalyzer

from config.settings import (
    DIRECTIONS,
    FRAME_WIDTH,
    FRAME_HEIGHT
)


class IntersectionState:

    def __init__(self):

        self.trackers = {}
        self.counters = {}
        self.analyzers = {}
        self.states = {}

        for direction in DIRECTIONS:

            print(f"Initializing {direction} pipeline...")

            self.trackers[direction] = VehicleTracker()

            self.counters[direction] = VehicleCounter(
                line_y=300
            )

            self.analyzers[direction] = TrafficStateAnalyzer(
                frame_width=FRAME_WIDTH,
                frame_height=FRAME_HEIGHT
            )

    def process(self, direction, frame, timestamp):

        tracker = self.trackers[direction]
        counter = self.counters[direction]
        analyzer = self.analyzers[direction]

        tracks, counts = tracker.track(frame)

        crossing_stats = counter.update(tracks)

        state = analyzer.analyze(tracks, timestamp)

        state["total_crossed"] = crossing_stats["total"]

        self.states[direction] = state

        frame = tracker.draw_tracks(frame, tracks)
        frame = counter.draw_line(frame)

        return frame, state

    def get_combined_state(self):

        if not all(
            direction in self.states
            for direction in DIRECTIONS
        ):
            raise ValueError("All four camera states are required.")

        vector = []

        for direction in DIRECTIONS:

            state = self.states[direction]

            vector.extend([
                float(state["vehicle_count"]),
                float(state["pcu"]),
                float(state["density"]),
                float(state["queue_length"]),
                float(state["average_waiting_time"])
            ])

        return vector

    def get_summary(self):

        return {
            "total_vehicles": sum(
                s["vehicle_count"]
                for s in self.states.values()
            ),

            "total_pcu": round(sum(
                s["pcu"]
                for s in self.states.values()
            ), 2),

            "total_queue": sum(
                s["queue_length"]
                for s in self.states.values()
            ),

            "total_crossed": sum(
                s["total_crossed"]
                for s in self.states.values()
            )
        }
