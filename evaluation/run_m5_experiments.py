"""
SignalX — Module M5: Comprehensive Experiments & Statistical Evaluation
=====================================================================
Implements PDF Module M5 (5.1 - 5.5):
  5.1 Compare fixed_time, actuated, max_pressure, adaptive, and dqn under identical demand
  5.2 Record queue_length, mean_waiting_time_s, p95_waiting_time_s, throughput, emergency_delay_s
  5.3 Multi-seed evaluation (seeds=[42, 101, 202]) reporting mean ± std and SciPy t-tests
  5.4 Robustness experiments: detection noise ('none','low','medium','high') & demand surge
  5.5 Priority ablation: AdaptivePriorityController priority_enabled=True vs False

Outputs:
  - evaluation/m5_experiment_results.json
  - evaluation/m5_comparison_table.csv
  - evaluation/plots/m5_waiting_time_comparison.png
  - evaluation/plots/m5_p95_and_queue_comparison.png
  - evaluation/plots/m5_noise_robustness.png
  - evaluation/plots/m5_priority_ablation.png
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.bridge.detection_bridge import DetectionSimulationBridge
from backend.app.services.controllers.adaptive_priority import AdaptivePriorityController
from backend.app.services.detection.noise_model import DetectionNoiseModel
from backend.app.services.simulation.runner import SimulationRunner, TRACI_AVAILABLE

EVAL_DIR = PROJECT_ROOT / "evaluation"
PLOTS_DIR = EVAL_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["off_peak", "peak", "asymmetric", "emergency_priority"]
CONTROLLERS = ["fixed_time", "actuated", "max_pressure", "adaptive", "dqn"]
SEEDS = [42, 101, 202]
MAX_STEPS = 1200


def _summarize(values: List[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
        "values": [round(float(v), 3) for v in arr],
    }


def run_experiments() -> dict:
    if not TRACI_AVAILABLE:
        raise RuntimeError("SUMO/TraCI required for M5 experiments.")

    print("\n" + "=" * 72)
    print("  SignalX — M5 Multi-Seed Experiments, Robustness & Priority Ablation")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 5.1 - 5.3 Multi-seed controller comparison
    # ------------------------------------------------------------------
    comparison: Dict[str, Dict[str, dict]] = {}
    csv_rows: List[dict] = []

    for scen in SCENARIOS:
        comparison[scen] = {}
        fixed_waits: List[float] = []

        for ctrl in CONTROLLERS:
            waits, p95s, queues, tps, emg_waits = [], [], [], [], []
            for seed in SEEDS:
                res = SimulationRunner(
                    scenario=scen,
                    controller=ctrl,
                    max_steps=MAX_STEPS,
                    log_every=20,
                    seed=seed,
                ).run()
                waits.append(res.mean_waiting_time_s)
                p95s.append(res.p95_waiting_time_s)
                queues.append(res.mean_queue_length)
                tps.append(float(res.total_throughput))
                emg_waits.append(res.mean_emergency_wait_s)

            if ctrl == "fixed_time":
                fixed_waits = list(waits)

            # Paired t-test vs fixed_time on waiting times
            p_val = None
            if ctrl != "fixed_time" and len(waits) == len(fixed_waits):
                try:
                    _, pv = stats.ttest_rel(waits, fixed_waits)
                    p_val = None if np.isnan(pv) else round(float(pv), 5)
                except Exception:
                    p_val = None

            stats_block = {
                "mean_waiting_time_s": _summarize(waits),
                "p95_waiting_time_s": _summarize(p95s),
                "mean_queue_length": _summarize(queues),
                "throughput": _summarize(tps),
                "emergency_delay_s": _summarize(emg_waits),
                "ttest_p_vs_fixed_time": p_val,
            }
            comparison[scen][ctrl] = stats_block
            csv_rows.append({
                "scenario": scen,
                "controller": ctrl,
                "wait_mean_s": stats_block["mean_waiting_time_s"]["mean"],
                "wait_std_s": stats_block["mean_waiting_time_s"]["std"],
                "p95_wait_mean_s": stats_block["p95_waiting_time_s"]["mean"],
                "queue_mean": stats_block["mean_queue_length"]["mean"],
                "throughput_mean": stats_block["throughput"]["mean"],
                "emergency_delay_mean_s": stats_block["emergency_delay_s"]["mean"],
                "p_value_vs_fixed": p_val,
            })
            print(
                f"  [{scen:<18} | {ctrl:<12}] "
                f"wait={stats_block['mean_waiting_time_s']['mean']:.2f}±{stats_block['mean_waiting_time_s']['std']:.2f}s "
                f"p95={stats_block['p95_waiting_time_s']['mean']:.2f}s "
                f"q={stats_block['mean_queue_length']['mean']:.2f} "
                f"emg={stats_block['emergency_delay_s']['mean']:.2f}s"
            )

    # ------------------------------------------------------------------
    # 5.4 Robustness: Detection noise levels + Demand surge
    # ------------------------------------------------------------------
    noise_robustness: Dict[str, dict] = {}
    for level in ["none", "low", "medium", "high"]:
        bridge = DetectionSimulationBridge(
            noise_model=DetectionNoiseModel.from_level(level, seed=42)
        )
        res = bridge.run_sumo_with_bridge(scenario="asymmetric", max_steps=600, seed=42)
        noise_robustness[level] = {
            "steps": res["steps_executed"],
            "throughput": res["total_throughput"],
            "timing_stats": bridge.get_timing_stats(),
        }
        print(f"  [Noise Robustness | {level:<6}] throughput={res['total_throughput']}")

    surge_comparison: Dict[str, dict] = {}
    for ctrl in ["fixed_time", "max_pressure", "adaptive"]:
        res_surge = SimulationRunner(
            scenario="oversaturated", controller=ctrl, max_steps=900, log_every=30, seed=42
        ).run()
        surge_comparison[ctrl] = {
            "mean_waiting_time_s": res_surge.mean_waiting_time_s,
            "p95_waiting_time_s": res_surge.p95_waiting_time_s,
            "mean_queue_length": res_surge.mean_queue_length,
            "throughput": res_surge.total_throughput,
        }
        print(f"  [Demand Surge | {ctrl:<12}] wait={res_surge.mean_waiting_time_s:.2f}s tp={res_surge.total_throughput}")

    # ------------------------------------------------------------------
    # 5.5 Priority Ablation: with vs without priority management
    # ------------------------------------------------------------------
    ablation: Dict[str, dict] = {}
    for flag_label, enabled in [("with_priority", True), ("without_priority", False)]:
        waits_all, emg_all, tps_all = [], [], []
        preemptions = 0
        for seed in SEEDS:
            ctrl_obj = AdaptivePriorityController(tl_id="C", priority_enabled=enabled)
            res = SimulationRunner(
                scenario="emergency_priority",
                controller="adaptive",
                max_steps=MAX_STEPS,
                log_every=20,
                seed=seed,
                external_controller=ctrl_obj,
            ).run()
            waits_all.append(res.mean_waiting_time_s)
            emg_all.append(res.mean_emergency_wait_s)
            tps_all.append(float(res.total_throughput))
            preemptions += ctrl_obj.get_current_state()["preemption_count"]

        ablation[flag_label] = {
            "mean_waiting_time_s": _summarize(waits_all),
            "emergency_delay_s": _summarize(emg_all),
            "throughput": _summarize(tps_all),
            "total_preemptions": preemptions,
        }
        print(
            f"  [Priority Ablation | {flag_label:<16}] "
            f"emg_delay={ablation[flag_label]['emergency_delay_s']['mean']:.2f}±{ablation[flag_label]['emergency_delay_s']['std']:.2f}s "
            f"overall_wait={ablation[flag_label]['mean_waiting_time_s']['mean']:.2f}s"
        )

    # Save CSV + JSON
    csv_path = EVAL_DIR / "m5_comparison_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    payload = {
        "seeds": SEEDS,
        "max_steps": MAX_STEPS,
        "comparison": comparison,
        "noise_robustness": noise_robustness,
        "demand_surge": surge_comparison,
        "priority_ablation": ablation,
    }
    json_path = EVAL_DIR / "m5_experiment_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    _generate_plots(payload)
    print(f"  Saved M5 outputs -> {json_path.name}, {csv_path.name}, and plots in {PLOTS_DIR}")
    print("=" * 72 + "\n")
    return payload


def _generate_plots(payload: dict) -> None:
    comp = payload["comparison"]
    x = np.arange(len(SCENARIOS))
    width = 0.16

    # Plot 1: Mean waiting time ± std across all controllers & scenarios
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, ctrl in enumerate(CONTROLLERS):
        means = [comp[s][ctrl]["mean_waiting_time_s"]["mean"] for s in SCENARIOS]
        stds = [comp[s][ctrl]["mean_waiting_time_s"]["std"] for s in SCENARIOS]
        ax.bar(x + (i - 2) * width, means, width, yerr=stds, capsize=3, label=ctrl)
    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylabel("Mean Waiting Time (s)")
    ax.set_title("M5.1–5.3 Controller Comparison (Mean ± Std over 3 Seeds)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "m5_waiting_time_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: P95 waiting time comparison
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, ctrl in enumerate(CONTROLLERS):
        p95s = [comp[s][ctrl]["p95_waiting_time_s"]["mean"] for s in SCENARIOS]
        ax.bar(x + (i - 2) * width, p95s, width, label=ctrl)
    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylabel("95th Percentile Waiting Time (s)")
    ax.set_title("M5.2 Tail Delay (P95 Waiting Time) by Controller")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "m5_p95_and_queue_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 3: Noise robustness throughput
    noise = payload["noise_robustness"]
    levels = list(noise.keys())
    tps = [noise[l]["throughput"] for l in levels]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(levels, tps, marker="o", linewidth=2, color="#0284c7")
    ax.set_xlabel("Detection Noise Level")
    ax.set_ylabel("Throughput (vehicles / 600s)")
    ax.set_title("M5.4 Closed-Loop Bridge Throughput Under Detection Noise")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "m5_noise_robustness.png", dpi=150)
    plt.close(fig)

    # Plot 4: Priority ablation
    ab = payload["priority_ablation"]
    labels = ["With Priority", "Without Priority"]
    emg_means = [ab["with_priority"]["emergency_delay_s"]["mean"], ab["without_priority"]["emergency_delay_s"]["mean"]]
    all_means = [ab["with_priority"]["mean_waiting_time_s"]["mean"], ab["without_priority"]["mean_waiting_time_s"]["mean"]]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xpos = np.arange(2)
    ax.bar(xpos - 0.16, emg_means, 0.32, label="Emergency Delay (s)", color="#ef4444")
    ax.bar(xpos + 0.16, all_means, 0.32, label="Overall Mean Wait (s)", color="#3b82f6")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Waiting Time (s)")
    ax.set_title("M5.5 Ablation: With vs Without Emergency Priority")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "m5_priority_ablation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_experiments()
