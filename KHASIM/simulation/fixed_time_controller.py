
"""Fixed-time traffic signal baseline controller."""

from simulation.sumo_manager import SumoManager


class FixedTimeController:

    DIRECTIONS = ("N", "S", "E", "W")

    EXPECTED_LINKS = {
        "N": [6, 7, 8],
        "S": [0, 1, 2],
        "E": [3, 4, 5],
        "W": [9, 10, 11],
    }

    def __init__(
        self,
        manager: SumoManager,
        green_time=30,
        yellow_time=3,
        all_red_time=2,
    ):
        self.manager = manager

        self.green_time = green_time
        self.yellow_time = yellow_time
        self.all_red_time = all_red_time

        if min(green_time, yellow_time, all_red_time) <= 0:
            raise ValueError("Signal durations must be positive")

        self.conn = manager._conn()
        self.tl_id = manager.tl_id

        self.links = self.conn.trafficlight.getControlledLinks(
            self.tl_id
        )

        self.link_count = len(self.links)

        self.direction_links = self._map_signal_links()

        self.phases = self._build_phases()

        self.cycle_duration = sum(
            phase["duration"] for phase in self.phases
        )

        self.program_id = "fixed_time_baseline"

    def _map_signal_links(self):

        mapping = {
            direction: []
            for direction in self.DIRECTIONS
        }

        for index, connections in enumerate(self.links):

            directions = {
                direction
                for incoming, outgoing, via in connections
                for direction in self.DIRECTIONS
                if incoming.startswith(f"{direction}_in_")
            }

            if len(directions) != 1:
                raise RuntimeError(
                    f"Unexpected signal mapping at link {index}"
                )

            direction = directions.pop()

            mapping[direction].append(index)

        if mapping != self.EXPECTED_LINKS:
            raise RuntimeError(
                f"Unexpected intersection mapping: {mapping}"
            )

        return mapping

    def _make_state(self, direction=None, color="r"):

        state = ["r"] * self.link_count

        if direction is not None:

            for index in self.direction_links[direction]:

                state[index] = color

        return "".join(state)

    def _build_phases(self):

        phases = []

        for direction in self.DIRECTIONS:

            phases.extend([
                {
                    "direction": direction,
                    "name": "GREEN",
                    "duration": self.green_time,
                    "state": self._make_state(direction, "G"),
                },
                {
                    "direction": direction,
                    "name": "YELLOW",
                    "duration": self.yellow_time,
                    "state": self._make_state(direction, "y"),
                },
                {
                    "direction": "ALL",
                    "name": "ALL_RED",
                    "duration": self.all_red_time,
                    "state": self._make_state(),
                },
            ])

        return phases

    def initialize(self):

        if self.manager.get_simulation_time() != 0:
            raise RuntimeError(
                "Initialize the controller before simulation starts"
            )

        import traci

        sumo_phases = [
            traci.trafficlight.Phase(
                phase["duration"],
                phase["state"]
            )
            for phase in self.phases
        ]

        logic = traci.trafficlight.Logic(
            self.program_id,
            0,
            0,
            sumo_phases
        )

        self.conn.trafficlight.setProgramLogic(
            self.tl_id,
            logic
        )

        self.conn.trafficlight.setProgram(
            self.tl_id,
            self.program_id
        )

        self.conn.trafficlight.setPhase(
            self.tl_id,
            0
        )

        print("Fixed-time controller initialized")
        print("Signal links:", self.link_count)
        print("Direction mapping:", self.direction_links)
        print("Cycle duration:", self.cycle_duration)

    def get_status(self):

        signal = self.manager.get_signal_state()

        phase_index = signal["phase"]

        phase = self.phases[phase_index]

        return {
            "phase_index": phase_index,
            "direction": phase["direction"],
            "signal": phase["name"],
            "state": signal["state"],
            "remaining_time": signal["remaining_time"],
        }
