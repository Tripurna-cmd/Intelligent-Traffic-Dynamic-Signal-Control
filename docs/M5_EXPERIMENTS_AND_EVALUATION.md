# SignalX — Module M5: Experiments & Statistical Evaluation

**Script:** `evaluation/run_m5_experiments.py`  
**Outputs:** `evaluation/m5_experiment_results.json`, `evaluation/m5_comparison_table.csv`, `evaluation/plots/m5_*.png`  
**Protocol:** Multi-seed SUMO evaluation (`seeds = [42, 101, 202]`, `1200 s` per run) with paired two-sided t-tests (`scipy.stats.ttest_rel`) against `fixed_time`.

---

## 5.1–5.3 Multi-Seed Controller Comparison (Mean ± Std)

| Scenario | Controller | Mean Wait (s) | P95 Wait (s) | Mean Queue | Throughput | Emergency Delay (s) | p-value vs Fixed-Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `off_peak` | `fixed_time` | 10.105 ± 0.361 | 39.267 | 0.287 | 104.0 | 0.000 | — |
| `off_peak` | `actuated` | 3.396 ± 0.278 | 18.667 | 0.117 | 104.0 | 0.000 | 0.00017 |
| `off_peak` | `max_pressure` | 6.375 ± 0.536 | 25.867 | 0.187 | 103.0 | 0.000 | 0.00149 |
| `off_peak` | `adaptive` | **3.355 ± 0.363** | 19.933 | **0.100** | 104.0 | 0.000 | 0.00067 |
| `off_peak` | `dqn` | 11.074 ± 1.013 | 51.600 | 0.300 | 103.0 | 0.000 | 0.32978 |
| `peak` | `fixed_time` | 10.761 ± 0.147 | 45.317 | 0.850 | 294.0 | 0.000 | — |
| `peak` | `actuated` | 4.662 ± 0.123 | 23.333 | 0.413 | 293.0 | 0.000 | 0.00065 |
| `peak` | `max_pressure` | 6.859 ± 0.084 | 28.633 | 0.670 | 293.0 | 0.000 | 0.00009 |
| `peak` | `adaptive` | **3.994 ± 0.048** | **20.000** | 0.490 | 294.0 | 0.000 | 0.00027 |
| `peak` | `dqn` | 8.844 ± 1.025 | 41.250 | 0.773 | 293.7 | 0.000 | 0.10458 |
| `asymmetric` | `fixed_time` | 10.443 ± 0.038 | 43.450 | 0.593 | 209.0 | 0.000 | — |
| `asymmetric` | `actuated` | **3.843 ± 0.476** | **19.117** | **0.210** | 209.0 | 0.000 | 0.00200 |
| `asymmetric` | `max_pressure` | 5.709 ± 0.503 | 25.667 | 0.370 | 209.0 | 0.000 | 0.00335 |
| `asymmetric` | `adaptive` | 4.470 ± 0.348 | 20.333 | 0.323 | 208.3 | 0.000 | 0.00102 |
| `asymmetric` | `dqn` | 9.989 ± 0.398 | 48.817 | 0.580 | 207.0 | 0.000 | 0.18751 |
| `emergency_priority` | `fixed_time` | 10.439 ± 0.486 | 44.367 | 0.707 | 243.3 | 12.148 | — |
| `emergency_priority` | `actuated` | 4.142 ± 0.338 | 20.550 | 0.327 | 245.0 | 5.000 | 0.00020 |
| `emergency_priority` | `max_pressure` | 5.880 ± 0.244 | 25.850 | 0.473 | 243.7 | 9.148 | 0.00839 |
| `emergency_priority` | `adaptive` | **3.958 ± 0.104** | **20.000** | 0.460 | 245.0 | **1.222** | 0.00154 |
| `emergency_priority` | `dqn` | 9.313 ± 1.204 | 51.283 | 0.670 | 241.7 | 2.222 | 0.22605 |

---

## 5.4 Robustness: Detection Noise & Demand Surge
- **Closed-Loop Detection Noise (`asymmetric`, 600 s):** Throughput remained stable across noise levels (`none=106`, `low=106`, `medium=104`, `high=105`).
- **Demand Surge (`oversaturated`, 900 s):** `fixed_time` mean wait = `23.00 s` (`tp=600`), `max_pressure` = `21.44 s` (`tp=595`), `adaptive` = **`18.91 s`** (`tp=605`).

## 5.5 Priority Ablation (`emergency_priority`, 3 Seeds)
- **With Priority (`priority_enabled=True`):** Emergency delay = **`1.22 ± 0.67 s`**, overall wait = `3.96 s`.
- **Without Priority (`priority_enabled=False`):** Emergency delay = `5.18 ± 1.00 s`, overall wait = `3.96 s`.
- Scoped emergency preemption reduces emergency delay by **76.4%** with negligible civilian impact.
