"""Test the adaptive traffic signal controller and record performance metrics."""

from pathlib import Path

import pandas as pd

from simulation.adaptive_controller import AdaptiveController
from simulation.sumo_manager import SumoManager


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

SIMULATION_STEPS = 3600

USE_GUI = True


def main():

    print("=" * 65)
    print("ADAPTIVE TRAFFIC SIGNAL CONTROLLER")
    print("PERFORMANCE TEST")
    print("=" * 65)

    manager = SumoManager(
        config_path=PROJECT_ROOT / "simulation" / "advanced" / "intersection.sumocfg",
        use_gui=USE_GUI,
        step_length=1.0,
        tl_id="J0",
    )

    records = []

    total_arrived = 0
    total_teleports = 0
    previous_phase = None

    try:

        manager.start()

        controller = AdaptiveController(manager)

        controller.initialize()

        print("\nStarting adaptive simulation...\n")

        for step in range(SIMULATION_STEPS):

            manager.step()

            signal = controller.update()

            row = manager.get_flat_state()

            phase_index = signal["phase_index"]

            expected_state = controller.phases[phase_index]["state"]

            assert signal["state"] == expected_state

            if previous_phase is not None:

                assert phase_index in (
                    previous_phase,
                    (previous_phase + 1) % 12,
                ), "Unexpected phase transition"

            previous_phase = phase_index

            total_arrived += manager.get_arrived_vehicles()

            total_teleports += (
                manager._conn().simulation.getStartingTeleportNumber()
            )

            row["active_direction"] = signal["direction"]
            row["signal"] = signal["signal"]
            row["remaining_time"] = signal["remaining_time"]
            row["last_demand"] = round(controller.last_demand, 2)
            row["allocated_green"] = controller.allocated_green
            row["total_arrived"] = total_arrived
            row["total_teleports"] = total_teleports

            records.append(row)

            if (step + 1) % 60 == 0:

                print(
                    f"Time: {row['sim_time']:.0f}s | "
                    f"Direction: {signal['direction']} | "
                    f"Signal: {signal['signal']} | "
                    f"Vehicles: {row['total_vehicles']} | "
                    f"Queue: {row['total_queue']} | "
                    f"Wait: {row['total_waiting_time']:.2f}s | "
                    f"Arrived: {total_arrived}"
                )

        df = pd.DataFrame(records)

        report_path = REPORT_DIR / "adaptive_results.csv"

        df.to_csv(report_path, index=False)

        summary = {
            "controller": "Adaptive",
            "simulation_duration": len(df),
            "total_arrived": total_arrived,
            "total_teleports": total_teleports,
            "average_queue": round(df["total_queue"].mean(), 2),
            "maximum_queue": int(df["total_queue"].max()),
            "average_network_wait_snapshot": round(
                df["total_waiting_time"].mean(), 2
            ),
            "stopped_vehicle_seconds": round(
                df["total_queue"].sum() * manager.step_length, 2
            ),
        }

        summary_path = REPORT_DIR / "adaptive_summary.csv"

        pd.DataFrame([summary]).to_csv(summary_path, index=False)

        print("\n" + "=" * 65)
        print("ADAPTIVE CONTROLLER TEST COMPLETED")
        print("=" * 65)

        for key, value in summary.items():
            print(f"{key}: {value}")

        print("\nDetailed report:", report_path)
        print("Summary report:", summary_path)

    finally:

        manager.close()

        print("SUMO connection closed")


if __name__ == "__main__":

    main()
