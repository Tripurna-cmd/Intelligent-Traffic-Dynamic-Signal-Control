
"""Density-based adaptive traffic signal controller."""

from simulation.fixed_time_controller import FixedTimeController


class AdaptiveController(FixedTimeController):

    def __init__(self, manager):

        super().__init__(
            manager,
            green_time=30,
            yellow_time=3,
            all_red_time=2
        )

        self.program_id = "adaptive_controller"

        self.min_green = 10
        self.max_green = 60

        self.previous_phase = None
        self.last_demand = 0.0
        self.allocated_green = 0

    def calculate_demand(self, direction):

        metrics = self.manager.get_direction_state(
            direction
        )

        vehicles = metrics["vehicle_count"]
        queue = metrics["queue_length"]
        waiting = metrics["waiting_time"]

        demand = (
            vehicles
            + 2.0 * queue
            + 0.02 * waiting
        )

        return max(0.0, demand)

    def calculate_green_time(self, demand):

        duration = 10 + 1.2 * demand

        duration = max(
            self.min_green,
            min(self.max_green, duration)
        )

        return int(round(duration))

    def initialize(self):

        super().initialize()

        self.previous_phase = None

        self.update()

        print("Adaptive controller initialized")
        print("Minimum green:", self.min_green)
        print("Maximum green:", self.max_green)

    def update(self):

        status = self.get_status()

        phase_index = status["phase_index"]

        if phase_index == self.previous_phase:
            return status

        self.previous_phase = phase_index

        if status["signal"] == "GREEN":

            direction = status["direction"]

            demand = self.calculate_demand(
                direction
            )

            green_time = self.calculate_green_time(
                demand
            )

            self.manager.set_phase_duration(
                green_time
            )

            self.last_demand = demand
            self.allocated_green = green_time

            print(
                f"[ADAPTIVE] "
                f"Time: {self.manager.get_simulation_time():.0f}s | "
                f"Direction: {direction} | "
                f"Demand: {demand:.2f} | "
                f"Green: {green_time}s"
            )

        return self.get_status()
