
"""Optimized proportional adaptive traffic signal controller."""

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
        self.green_budget = 120

        self.previous_phase = None
        self.last_demand = 0.0
        self.allocated_green = 0

        self.demands = {}
        self.green_plan = {}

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

    def calculate_green_plan(self):

        self.demands = {
            direction: self.calculate_demand(direction)
            for direction in self.DIRECTIONS
        }

        allocation = {
            direction: self.min_green
            for direction in self.DIRECTIONS
        }

        remaining = (
            self.green_budget
            - self.min_green * len(self.DIRECTIONS)
        )

        # Distribute remaining seconds proportionally,
        # while respecting the maximum green limit.

        while remaining > 0:

            eligible = [
                d for d in self.DIRECTIONS
                if allocation[d] < self.max_green
            ]

            if not eligible:
                break

            direction = max(
                eligible,
                key=lambda d: (
                    (self.demands[d] + 1.0)
                    / (allocation[d] - self.min_green + 1)
                )
            )

            allocation[direction] += 1
            remaining -= 1

        self.green_plan = allocation

        print(
            "[GREEN PLAN]",
            self.green_plan,
            "| Total:",
            sum(self.green_plan.values())
        )

        return allocation

    def initialize(self):

        super().initialize()

        self.previous_phase = None

        self.update()

        print("Optimized adaptive controller initialized")
        print("Minimum green:", self.min_green)
        print("Maximum green:", self.max_green)
        print("Total green budget:", self.green_budget)

    def update(self):

        status = self.get_status()

        phase_index = status["phase_index"]

        if phase_index == self.previous_phase:
            return status

        self.previous_phase = phase_index

        if status["signal"] == "GREEN":

            direction = status["direction"]

            # Recalculate the allocation once per cycle.
            if direction == "N" or not self.green_plan:

                self.calculate_green_plan()

            demand = self.demands[direction]

            green_time = self.green_plan[direction]

            self.manager.set_phase_duration(
                green_time
            )

            self.last_demand = demand
            self.allocated_green = green_time

            print(
                f"[ADAPTIVE] "
                f"Time: "
                f"{self.manager.get_simulation_time():.0f}s | "
                f"Direction: {direction} | "
                f"Demand: {demand:.2f} | "
                f"Green: {green_time}s"
            )

        return self.get_status()
