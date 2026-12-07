"""
SignalX — Module M6: Robustness, Sensitivity & Failure-Case Analysis
=====================================================================
Implements PDF Module M6 (6.1 - 6.4):
  6.1 Detection-noise level x demand-pattern sweep via M3 bridge
  6.2 Sensitivity to min_green/pedestrian_min (10,15,20) & max_green (40,60,80)
  6.3 Fairness vs efficiency trade-off (Jain's fairness index across N/S/E/W waits)
  6.4 Failure-case analysis under oversaturated (~2600 veh/h) flow

Outputs:
  - evaluation/m6_robustness_results.json
  - evaluation/plots/m6_sensitivity.png
  - evaluation/plots/m6_fairness_vs_efficiency.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.bridge.detection_bridge import DetectionSimulationBridge
from backend.app.services.controllers.adaptive_priority import AdaptivePriorityController
from backend.app.services.detection.noise_model import DetectionNoiseModel
from backend.app.services.simulation.runner import SimulationRunner, TRACI_AVAILABLE

EVAL_DIR = PROJECT_ROOT / "evaluation"
PLOTS_DIR = EVAL_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def jains_fairness_index(values: List[float]) -> float:
    """Compute Jain's Fairness Index in (0, 1]; 1.0 = perfectly fair across approaches."""
    arr = np.asarray([max(0.01, float(v)) for v in values], dtype=float)
    denom = len(arr) * float(np.sum(arr ** 2))
    return round(float((np.sum(arr) ** 2) / denom), 4) if denom > 0 else 1.0


def run_m6() -> dict:
    if not TRACI_AVAILABLE:
        raise RuntimeError("SUMO/TraCI required for M6 sensitivity analysis.")

    print("\n" + "=" * 72)
    print("  SignalX — M6 Robustness, Sensitivity & Oversaturated Failure Study")
    print("=" * 72)

    # 6.1 Noise level x Demand pattern matrix
    noise_demand_matrix: Dict[str, Dict[str, dict]] = {}
    for scen in ["off_peak", "peak", "asymmetric"]:
        noise_demand_matrix[scen] = {}
        for lvl in ["none", "low", "medium", "high"]:
            bridge = DetectionSimulationBridge(
                noise_model=DetectionNoiseModel.from_level(lvl, seed=42)
            )
            r = bridge.run_sumo_with_bridge(scenario=scen, max_steps=600, seed=42)
            noise_demand_matrix[scen][lvl] = {
                "throughput": r["total_throughput"],
                "mean_latency_ms": bridge.get_timing_stats()["mean_latency_ms"],
            }
        print(f"  [6.1 Noise x {scen:<10}] tp={ {k: v['throughput'] for k, v in noise_demand_matrix[scen].items()} }")

    # 6.2 Sensitivity to min_green / pedestrian_min and max_green
    timing_sensitivity: List[dict] = []
    for min_g in [10, 15, 20]:
        for max_g in [40, 60, 80]:
            ctrl = AdaptivePriorityController(
                tl_id="C", min_green=min_g, pedestrian_min_s=min_g, max_green=max_g
            )
            res = SimulationRunner(
                scenario="peak",
                controller="adaptive",
                max_steps=900,
                log_every=30,
                seed=42,
                external_controller=ctrl,
            ).run()
            row = {
                "min_green_s": min_g,
                "max_green_s": max_g,
                "mean_waiting_time_s": res.mean_waiting_time_s,
                "p95_waiting_time_s": res.p95_waiting_time_s,
                "mean_queue_length": res.mean_queue_length,
                "throughput": res.total_throughput,
            }
            timing_sensitivity.append(row)
    print(f"  [6.2 Timing Sensitivity] evaluated {len(timing_sensitivity)} (min_green, max_green) configs")

    # 6.3 Fairness vs Efficiency trade-off (asymmetric demand)
    fairness_study: Dict[str, dict] = {}
    for ctrl_name in ["fixed_time", "actuated", "max_pressure", "adaptive"]:
        res = SimulationRunner(
            scenario="asymmetric", controller=ctrl_name, max_steps=1200, log_every=20, seed=42
        ).run()
        approach_waits = [res.per_approach_avg_wait.get(a, 0.0) for a in ["North", "South", "East", "West"]]
        fairness = jains_fairness_index(approach_waits)
        fairness_study[ctrl_name] = {
            "mean_waiting_time_s": res.mean_waiting_time_s,
            "throughput": res.total_throughput,
            "per_approach_avg_wait": res.per_approach_avg_wait,
            "jains_fairness_index": fairness,
        }
        print(
            f"  [6.3 Fairness | {ctrl_name:<12}] wait={res.mean_waiting_time_s:.2f}s "
            f"Jain={fairness:.4f} tp={res.total_throughput}"
        )

    # Anti-starvation threshold sweep on asymmetric demand
    starvation_sweep: List[dict] = []
    for anti_s in [35, 70, 120]:
        ctrl = AdaptivePriorityController(tl_id="C", anti_starvation_s=anti_s)
        res = SimulationRunner(
            scenario="asymmetric",
            controller="adaptive",
            max_steps=1200,
            log_every=20,
            seed=42,
            external_controller=ctrl,
        ).run()
        approach_waits = [res.per_approach_avg_wait.get(a, 0.0) for a in ["North", "South", "East", "West"]]
        starvation_sweep.append({
            "anti_starvation_s": anti_s,
            "mean_waiting_time_s": res.mean_waiting_time_s,
            "jains_fairness_index": jains_fairness_index(approach_waits),
            "throughput": res.total_throughput,
        })

    # 6.4 Oversaturated failure case (~2600 veh/h)
    oversaturated: Dict[str, dict] = {}
    for ctrl_name in ["fixed_time", "actuated", "max_pressure", "adaptive", "dqn"]:
        res = SimulationRunner(
            scenario="oversaturated", controller=ctrl_name, max_steps=1200, log_every=30, seed=42
        ).run()
        oversaturated[ctrl_name] = {
            "vehicles_inserted": res.total_vehicles_inserted,
            "total_throughput": res.total_throughput,
            "unserved_ratio": round(
                max(0, res.total_vehicles_inserted - res.total_throughput) / max(1, res.total_vehicles_inserted),
                3,
            ),
            "mean_waiting_time_s": res.mean_waiting_time_s,
            "p95_waiting_time_s": res.p95_waiting_time_s,
            "mean_queue_length": res.mean_queue_length,
        }
        print(
            f"  [6.4 Oversaturated | {ctrl_name:<12}] wait={res.mean_waiting_time_s:.2f}s "
            f"p95={res.p95_waiting_time_s:.2f}s q={res.mean_queue_length:.2f} "
            f"tp={res.total_throughput}/{res.total_vehicles_inserted}"
        )

    payload = {
        "noise_demand_matrix": noise_demand_matrix,
        "timing_sensitivity": timing_sensitivity,
        "fairness_study": fairness_study,
        "anti_starvation_sweep": starvation_sweep,
        "oversaturated_failure_cases": oversaturated,
    }
    out_path = EVAL_DIR / "m6_robustness_results.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    _plot_m6(payload)
    print(f"  Saved M6 outputs -> {out_path.name} and plots in {PLOTS_DIR}")
    print("=" * 72 + "\n")
    return payload


def _plot_m6(payload: dict) -> None:
    # Plot 1: Min/Max green sensitivity heatmap-style bar chart
    rows = payload["timing_sensitivity"]
    labels = [f"{r['min_green_s']}/{r['max_green_s']}" for r in rows]
    waits = [r["mean_waiting_time_s"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(labels, waits, color="#0ea5e9")
    ax.set_xlabel("min_green / max_green (s)")
    ax.set_ylabel("Mean Waiting Time (s)")
    ax.set_title("M6.2 Adaptive Timing Sensitivity (Peak Scenario)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "m6_sensitivity.png", dpi=150)
    plt.close(fig)

    # Plot 2: Fairness vs Efficiency scatter + Oversaturated comparison
    fs = payload["fairness_study"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, d in fs.items():
        ax1.scatter(d["jains_fairness_index"], d["mean_waiting_time_s"], s=110, label=name)
        ax1.annotate(name, (d["jains_fairness_index"], d["mean_waiting_time_s"]), xytext=(5, 5), textcoords="offset points")
    ax1.set_xlabel("Jain's Fairness Index (higher = fairer)")
    ax1.set_ylabel("Mean Waiting Time (s) (lower = more efficient)")
    ax1.set_title("M6.3 Fairness vs Efficiency (Asymmetric)")
    ax1.grid(True, alpha=0.3)

    ov = payload["oversaturated_failure_cases"]
    ov_names = list(ov.keys())
    ov_waits = [ov[k]["mean_waiting_time_s"] for k in ov_names]
    ax2.bar(ov_names, ov_waits, color="#f97316")
    ax2.set_ylabel("Mean Waiting Time (s)")
    ax2.set_title("M6.4 Oversaturated Failure Stress Test (~2600 veh/h)")
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "m6_fairness_vs_efficiency.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_m6()
