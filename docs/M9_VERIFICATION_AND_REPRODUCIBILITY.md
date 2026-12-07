# SignalX — Module M9: Verification, Reproducibility & Completion Checklist

## 1. Module M0–M9 Completion Status

| Module | Scope Summary | Key Deliverables & Verification | Commit Reference |
|---|---|---|---|
| **M0** | Control basics, YOLO, SUMO/TraCI, MDP/DQN & PressLight/CoLight notes | `docs/M0_FOUNDATIONS.md` | `7c7f8d48` |
| **M1** | Four-arm SUMO net, 3 scenarios, 3 baselines (`fixed_time`, `actuated`, `max_pressure`), TraCI metrics | `four_arm.net.xml`, `evaluation/compare_baselines.py`, `evaluation/baseline_comparison.json` | `1b2496e1`, `8adf06dc` |
| **M2** | YOLOv8n vehicle detection, ByteTrack Kalman+Hungarian tracker, ROI density, mAP/MAE evaluator, noise model, MP4/AVI video processor | `backend/app/services/detection/*`, `evaluation/evaluate_detection.py`, `evaluation/detection_evaluation.json` | `1b2496e1`, `8adf06dc` |
| **M3** | Detection <-> Simulation bridge, ROI-to-SUMO lane mapping, demand injection, loop latency stats, closed-loop runner | `backend/app/services/bridge/detection_bridge.py`, `POST /api/bridge/run_integrated` | `1d01d17e` |
| **M4** | Density-proportional `AdaptivePriorityController`, time-of-day profiles, location zone weights, safety guards, emergency preemption, PressLight `DQNPressLightController` | `adaptive_priority.py`, `dqn_presslight.py`, `train_dqn_presslight.py`, `models/dqn/presslight_dqn.pt`, `docs/M4_ADAPTIVE_AND_PRIORITY.md` | `e7e042a5`..`89cbbffa` |
| **M5** | Multi-seed experiments (`42, 101, 202`), paired t-tests, P95 wait, emergency delay, noise/surge checks, priority ablation | `evaluation/run_m5_experiments.py`, `evaluation/m5_comparison_table.csv`, 4 M5 plots, `docs/M5_EXPERIMENTS_AND_EVALUATION.md` | `5bbc9aa1` |
| **M6** | Noise × demand sweep, `min/max green` grid search, Jain's fairness vs efficiency, oversaturated failure case | `evaluation/run_m6_sensitivity.py`, `evaluation/m6_robustness_results.json`, 2 M6 plots, `docs/M6_ROBUSTNESS_AND_SENSITIVITY.md` | `030db225`, `4285f1c1` |
| **M7** | Interactive dashboard (`/dashboard/`), before/after vs fixed-time table, M5/M6 plots mount (`/plots/`), simulation-study disclaimer | `frontend/*`, `backend/app/main.py`, `backend/app/api/routes/simulation.py`, `docs/M7_VISUALIZATION_DASHBOARD.md` | `13e709da` |
| **M8** | Final Project Report & Overleaf IEEE LaTeX Research Paper Draft | `docs/M8_FINAL_PROJECT_REPORT.md`, `docs/M8_RESEARCH_PAPER_DRAFT.md`, `docs/paper/signalx_paper.tex` | `16fc9e9a` |
| **M9** | Deterministic reproducibility check, docs/README sync, full 86-test regression verification & GitHub push | `README.md`, `docs/TESTING_REPORT.md`, `docs/M9_VERIFICATION_AND_REPRODUCIBILITY.md` | Current |

---

## 2. Reproducibility Controls Verified
- **Random Seeds:** All SUMO scenarios (`ScenarioRunner` / `SimulationRunner`), DQN initialization, and noise perturbations accept explicit integer seeds (`seed=42` default; multi-seed `42, 101, 202`).
- **Back-to-Back Determinism Check:** Running `SimulationRunner('off_peak', 'adaptive', max_steps=300, seed=42)` twice sequentially produced identical KPIs (`mean_waiting_time_s = 2.168 s`, `total_throughput = 36`, `p95_waiting_time_s = 19.5 s`).
- **Artifact Persistence:** All generated experiment tables, JSON logs, PNG figures, and trained weights reside inside tracked paths (`evaluation/`, `models/dqn/presslight_dqn.pt`).
- **Full Regression Suite:** `.\venv\Scripts\python.exe -m unittest discover -s backend/tests -p "test_*.py" -v` passes **86/86** tests after final edits.
