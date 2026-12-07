# SignalX — IEEE Research Paper Draft (Module M8.2)

- **LaTeX Source (Overleaf-Ready):** [signalx_paper.tex](paper/signalx_paper.tex)
- **Figures Directory:** `evaluation/plots/` (`m5_waiting_time_comparison.png`, `m5_p95_and_queue_comparison.png`, `m5_noise_robustness.png`, `m5_priority_ablation.png`, `m6_sensitivity.png`, `m6_fairness_vs_efficiency.png`)

## Summary of Paper Contributions
1. **Architecture:** Vision-driven perception (`YOLOv8n` + two-stage `ByteTrack` + ROI-to-SUMO lane bridge) integrated with a four-approach TraCI testbed.
2. **Control & Safety:** Density-Proportional Adaptive Controller with time-of-day profiles, location zone weights, mandatory clearance (`3 s` yellow + `2 s` all-red), `15 s` pedestrian minimum green, `70 s` anti-starvation, and scoped `35 s`-capped emergency preemption, plus an 8-episode PressLight-inspired PyTorch DQN stretch baseline.
3. **Statistical Findings:** Paired two-sided $t$-tests over 3 seeds confirm statistically significant delay reductions vs Fixed-Time across `off_peak` ($-66.8\%$, $p=0.00067$), `peak` ($-62.9\%$, $p=0.00027$), `asymmetric` ($-57.2\%$, $p=0.00102$), and `emergency_priority` ($-62.1\%$ overall wait, $-76.4\%$ emergency delay ablation).
4. **Honest Failure Analysis:** Documents fairness trade-offs (`Jain = 0.8135` vs `0.7129` for Actuated), synthetic detection-noise MAE (`0.00` to `2.42`), out-of-distribution degradation of lightly trained DQN under `2600 veh/h` oversaturation (`52.766 s`), and the simulation-only / unlabeled-CCTV scope boundary.

## Compiling in Overleaf
Upload [docs/paper/signalx_paper.tex](paper/signalx_paper.tex) and the PNG plots from `evaluation/plots/` into a standard IEEE Conference project in Overleaf (`pdflatex` + IEEEtran).
