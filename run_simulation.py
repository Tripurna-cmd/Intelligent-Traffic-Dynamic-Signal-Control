#!/usr/bin/env python3
"""
SignalX — CLI Simulation Runner
=================================
Run a full SUMO simulation from the command line.

Usage examples:
    python run_simulation.py --scenario off_peak --controller fixed_time
    python run_simulation.py --scenario peak --controller max_pressure --gui
    python run_simulation.py --scenario asymmetric --controller actuated --max-steps 500

Requirements:
    - SUMO installed, SUMO_HOME set, netconvert run once to build network
    - venv activated

Output:
    - Console summary
    - JSON + CSV metric files in evaluation/logs/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(
        description="SignalX — Run a SUMO/TraCI simulation with a specified controller."
    )
    parser.add_argument(
        "--scenario",
        choices=["off_peak", "peak", "asymmetric", "emergency_priority", "oversaturated"],
        default="off_peak",
        help="Traffic demand scenario (default: off_peak)"
    )
    parser.add_argument(
        "--controller",
        choices=["fixed_time", "actuated", "max_pressure", "adaptive", "dqn"],
        default="fixed_time",
        help="Signal control algorithm (default: fixed_time)"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=3600,
        help="Maximum simulation steps (default: 3600 = 1 simulated hour)"
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch SUMO-GUI instead of headless sumo"
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Collect metrics every N steps (default: 10)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override (default: use .sumocfg seed 42)"
    )
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  SignalX — SUMO Simulation Runner")
    print("="*60)
    print(f"  Scenario   : {args.scenario}")
    print(f"  Controller : {args.controller}")
    print(f"  Max steps  : {args.max_steps}")
    print(f"  GUI        : {args.gui}")
    print("="*60 + "\n")

    from backend.app.services.simulation.runner import SimulationRunner, TRACI_AVAILABLE
    from backend.app.services.simulation.metric_logger import MetricLogger

    if not TRACI_AVAILABLE:
        print("⚠️  WARNING: TraCI not available. Running in STUB mode.")
        print("   Install SUMO from: https://sumo.dlr.de/docs/Downloads.php")
        print("   Then: pip install traci  (or add %SUMO_HOME%\\tools to PYTHONPATH)\n")

    runner = SimulationRunner(
        scenario=args.scenario,
        controller=args.controller,
        gui=args.gui,
        max_steps=args.max_steps,
        log_every=args.log_every,
        seed=args.seed,
    )

    print("▶  Starting simulation...")
    results = runner.run()
    print("✅ Simulation complete.\n")

    # Save metrics
    metric_log = MetricLogger(scenario=args.scenario, controller=args.controller)
    for entry in results.step_log:
        metric_log.record(
            step=entry.step,
            queue=entry.queue_lengths,
            waiting=entry.mean_waiting_time,
            speed=entry.mean_speed,
            throughput=entry.throughput_so_far,
            vehicle_count=entry.vehicle_count,
            tl_state=entry.tl_state,
            approach_counts=entry.approach_counts,
            mean_travel_time_s=entry.mean_travel_time_s,
            current_phase=entry.current_phase,
            green_duration_s=entry.green_duration_s,
            sim_time_s=entry.sim_time,
        )
    saved = metric_log.save() if results.step_log else {}

    # Print summary
    print("="*60)
    print("  RESULTS SUMMARY")
    print("="*60)
    print(f"  Scenario             : {results.scenario}")
    print(f"  Controller           : {results.controller}")
    print(f"  Duration (steps)     : {results.duration_steps}")
    print(f"  Wall time            : {results.real_wall_time_s:.2f} s")
    print(f"  Vehicles inserted    : {results.total_vehicles_inserted}")
    print(f"  Total throughput     : {results.total_throughput}")
    print(f"  Mean waiting time    : {results.mean_waiting_time_s:.3f} s")
    print(f"  Mean queue length    : {results.mean_queue_length:.2f} veh")
    print(f"  Mean speed           : {results.mean_speed_ms:.3f} m/s")
    print(f"  Notes                : {results.notes}")
    print()

    if results.per_approach_avg_queue:
        print("  Per-approach queue (avg vehicles):")
        for approach, q in results.per_approach_avg_queue.items():
            bar = "█" * min(int(q), 20)
            print(f"    {approach:<6} : {bar:<20} {q:.2f}")

    if saved.get("json"):
        print(f"\n  Metrics saved:")
        print(f"    JSON: {saved['json']}")
        print(f"    CSV : {saved['csv']}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
