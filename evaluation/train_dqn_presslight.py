"""
SignalX — Train PressLight DQN Controller in SUMO (M4.4)
========================================================
Trains `DQNPressLightController` across SUMO episodes (`off_peak`, `peak`,
`asymmetric`, `emergency_priority`) and persists weights to
`models/dqn/presslight_dqn.pt` + training log to `evaluation/dqn_training_log.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.controllers.dqn_presslight import (
    DEFAULT_MODEL_PATH,
    DQNPressLightController,
)
from backend.app.services.simulation.runner import SimulationRunner, TRACI_AVAILABLE


def train(episodes_per_scenario: int = 2, max_steps: int = 900) -> dict:
    if not TRACI_AVAILABLE:
        raise RuntimeError("TraCI/SUMO required to train PressLight DQN.")

    ctrl = DQNPressLightController(
        tl_id="C",
        training=True,
        epsilon=0.25,
        seed=42,
    )
    scenarios = ["off_peak", "peak", "asymmetric", "emergency_priority"]
    history = []
    ep_idx = 0

    for ep in range(episodes_per_scenario):
        for scen in scenarios:
            ep_idx += 1
            ctrl.epsilon = max(0.05, 0.25 - 0.03 * (ep_idx - 1))
            runner = SimulationRunner(
                scenario=scen,
                controller="dqn",
                max_steps=max_steps,
                log_every=30,
                seed=42 + ep,
                external_controller=ctrl,
            )
            res = runner.run()
            st = ctrl.get_current_state()
            entry = {
                "episode": ep_idx,
                "scenario": scen,
                "epsilon": round(ctrl.epsilon, 3),
                "episode_reward": st["episode_reward"],
                "mean_waiting_time_s": res.mean_waiting_time_s,
                "p95_waiting_time_s": res.p95_waiting_time_s,
                "mean_queue_length": res.mean_queue_length,
                "throughput": res.total_throughput,
            }
            history.append(entry)
            print(
                f"  [Ep {ep_idx}/{episodes_per_scenario * len(scenarios)}] {scen:<18} "
                f"reward={entry['episode_reward']:>8.1f} wait={entry['mean_waiting_time_s']:.2f}s "
                f"q={entry['mean_queue_length']:.2f}"
            )

    ckpt_path = ctrl.save_checkpoint(DEFAULT_MODEL_PATH)
    log_path = PROJECT_ROOT / "evaluation" / "dqn_training_log.json"
    payload = {
        "model_checkpoint": str(ckpt_path),
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "episodes": history,
    }
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"  Saved DQN weights -> {ckpt_path} ({ckpt_path.stat().st_size} bytes)")
    return payload


if __name__ == "__main__":
    train()
