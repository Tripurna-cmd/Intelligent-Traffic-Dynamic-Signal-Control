"""
SignalX — Baseline Comparison Evaluation Script
=================================================
Runs all three controllers against all three scenarios in STUB mode
(or SUMO mode if installed) and generates a comparison table.

Usage:
    python evaluation/compare_baselines.py

Output:
    - evaluation/logs/ — individual JSON/CSV logs
    - evaluation/baseline_comparison.json — full comparison table
    - Console table printed to stdout
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.simulation.runner import SimulationRunner, TRACI_AVAILABLE
from backend.app.services.simulation.metric_logger import MetricLogger

SCENARIOS   = ["off_peak", "peak", "asymmetric"]
CONTROLLERS = ["fixed_time", "actuated", "max_pressure"]

EVAL_DIR = PROJECT_ROOT / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)


def run_all():
    results = {}

    for scenario in SCENARIOS:
        results[scenario] = {}
        for controller in CONTROLLERS:
            print(f"  Running: {scenario} / {controller}...", end="", flush=True)

            runner = SimulationRunner(
                scenario=scenario,
                controller=controller,
                max_steps=3600,
                log_every=10,
            )
            r = runner.run()

            metric_log = MetricLogger(scenario=scenario, controller=controller)
            for entry in r.step_log:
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
            if r.step_log:
                metric_log.save()

            results[scenario][controller] = {
                "duration_steps":       r.duration_steps,
                "vehicles_inserted":    r.total_vehicles_inserted,
                "mean_waiting_time_s":  r.mean_waiting_time_s,
                "mean_travel_time_s":   r.mean_travel_time_s,
                "mean_queue_length":    r.mean_queue_length,
                "mean_speed_ms":        r.mean_speed_ms,
                "total_throughput":     r.total_throughput,
                "per_approach_queue":   r.per_approach_avg_queue,
                "per_approach_count":   r.per_approach_avg_count,
                "mode":                 "SUMO" if TRACI_AVAILABLE else "STUB",
                "notes":                r.notes,
            }
            print(f" ✅  wait={r.mean_waiting_time_s}s  queue={r.mean_queue_length}")

    return results


def print_table(results: dict):
    print("\n" + "="*80)
    print("  SIGNALX — BASELINE CONTROLLER COMPARISON")
    print("  Mode: " + ("SUMO+TraCI" if TRACI_AVAILABLE else "STUB (SUMO not installed)"))
    print("="*80)

    header = f"{'Scenario':<14} {'Controller':<16} {'Wait(s)':<12} {'Queue':<10} {'Speed(m/s)':<12} {'Throughput'}"
    print(header)
    print("-"*80)

    for scenario in SCENARIOS:
        for controller in CONTROLLERS:
            r = results[scenario][controller]
            print(
                f"{scenario:<14} {controller:<16} "
                f"{r['mean_waiting_time_s']:<12.3f} "
                f"{r['mean_queue_length']:<10.2f} "
                f"{r['mean_speed_ms']:<12.3f} "
                f"{r['total_throughput']}"
            )
        print()

    print("="*80)
    if not TRACI_AVAILABLE:
        print(
            "\n⚠  Results are STUB data. Install SUMO and re-run for real metrics.\n"
            "   Download: https://sumo.dlr.de/docs/Downloads.php"
        )


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  SignalX — Baseline Comparison")
    print("="*60 + "\n")

    results = run_all()

    # Save full comparison
    out_path = EVAL_DIR / "baseline_comparison.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Full results saved: {out_path}")

    print_table(results)
