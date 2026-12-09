from pathlib import Path
import pandas as pd
from simulation.sumo_manager import SumoManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_FILE = REPORT_DIR / "sumo_traffic_state.csv"
SIMULATION_STEPS = 600


def main():
    print("=" * 65)
    print("INTELLIGENT TRAFFIC CONTROL SYSTEM")
    print("PHASE 9 - TRACI INTEGRATION TEST")
    print("=" * 65)

    manager = SumoManager(
        use_gui=True,
        step_length=1.0,
        tl_id="J0"
    )

    records = []
    total_arrived = 0

    try:
        manager.start()
        print(f"Connected to SUMO | Config: {manager.config_path}")
        print(f"Traffic Light ID: {manager.tl_id}\n")

        for step in range(1, SIMULATION_STEPS + 1):
            if not manager.has_vehicles():
                print(f"No remaining vehicles at step {step}. Stopping early.")
                break

            manager.step()
            sim_time = manager.get_simulation_time()
            traffic = manager.get_traffic_state()
            signal = manager.get_signal_state()
            arrived = manager.get_arrived_vehicles()
            total_arrived += arrived

            dirs = traffic["directions"]
            record = {
                "step": step,
                "sim_time": sim_time,
                "phase": signal["phase"],
                "signal_state": signal["state"],
                "remaining_time": signal["remaining_time"],
                "total_vehicles": traffic["total_vehicles"],
                "total_queue": traffic["total_queue"],
                "total_waiting_time": traffic["total_waiting_time"],
                "arrived_this_step": arrived,
                "total_arrived": total_arrived,
            }

            for direction in ("N", "S", "E", "W"):
                d_state = dirs[direction]
                record[f"{direction}_vehicles"] = d_state["vehicle_count"]
                record[f"{direction}_queue"] = d_state["queue_length"]
                record[f"{direction}_wait"] = d_state["waiting_time"]
                record[f"{direction}_speed"] = d_state["mean_speed"]
                record[f"{direction}_occupancy"] = d_state["occupancy"]

            records.append(record)

            if step == 1 or step % 30 == 0:
                print(
                    f"Step {step:3d} (t={sim_time:5.1f}s) | "
                    f"Phase {signal['phase']} [{signal['state']}] ({signal['remaining_time']:4.1f}s left) | "
                    f"N:{dirs['N']['vehicle_count']:2d}(q={dirs['N']['queue_length']:2d}) "
                    f"S:{dirs['S']['vehicle_count']:2d}(q={dirs['S']['queue_length']:2d}) "
                    f"E:{dirs['E']['vehicle_count']:2d}(q={dirs['E']['queue_length']:2d}) "
                    f"W:{dirs['W']['vehicle_count']:2d}(q={dirs['W']['queue_length']:2d}) | "
                    f"Arrived:{total_arrived:3d}"
                )

    finally:
        manager.close()

        if records:
            df = pd.DataFrame(records)
            df.to_csv(REPORT_FILE, index=False)

            print("\n" + "=" * 65)
            print("PHASE 9 TRACI INTEGRATION TEST COMPLETED")
            print("=" * 65)
            print(f"Steps recorded : {len(records)}")
            print(f"Total arrived  : {total_arrived}")
            print(f"Peak vehicles  : {int(df['total_vehicles'].max())}")
            print(f"Peak queue     : {int(df['total_queue'].max())}")
            print(f"CSV report     : {REPORT_FILE}")
            print("=" * 65)
        else:
            print("No simulation records captured.")


if __name__ == "__main__":
    main()
