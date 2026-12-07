# SignalX — Module M6: Robustness & Sensitivity Analysis

**Script:** `evaluation/run_m6_sensitivity.py`  
**Outputs:** `evaluation/m6_robustness_results.json`, `evaluation/plots/m6_sensitivity.png`, `evaluation/plots/m6_fairness_vs_efficiency.png`

---

## 6.1 Detection-Noise × Demand-Pattern Sweep (600 s Closed-Loop Bridge)

| Scenario | `none` Throughput | `low` Throughput | `medium` Throughput | `high` Throughput | Mean Loop Latency |
|---|---:|---:|---:|---:|---:|
| `off_peak` | 56 | 56 | 53 | 54 | 0.125–0.184 ms |
| `peak` | 147 | 147 | 147 | 147 | 0.118–0.158 ms |
| `asymmetric` | 106 | 106 | 104 | 105 | 0.125–0.161 ms |

## 6.2 Timing Constraint Sensitivity (`peak`, 900 s)
Varying `min_green / pedestrian_min` across `{10, 15, 20}` s and `max_green` across `{40, 60, 80}` s:
- `min_green = 15 s` achieved the lowest mean waiting time (`3.652 s`, `p95 = 20.0 s`, `throughput = 220`).
- Raising `min_green` to `20 s` increased mean wait to `5.676 s` (`p95 = 25.0 s`) due to over-holding lightly loaded phases.
- Under normal peak demand, `max_green` (`40 / 60 / 80 s`) did not become binding because phases switched earlier via density-proportional allocation.

## 6.3 Fairness vs. Efficiency Trade-Off (`asymmetric`, 1200 s)
Using Jain's Fairness Index $J = \frac{(\sum_i w_i)^2}{4 \sum_i w_i^2}$ over per-approach waiting times (`North`, `South`, `East`, `West`):

| Controller | Mean Wait (s) | Jain's Fairness Index | Throughput |
|---|---:|---:|---:|
| `fixed_time` | 10.485 | **0.8491** | 209 |
| `actuated` | **3.392** | 0.7129 | 209 |
| `max_pressure` | 6.011 | 0.7080 | 209 |
| `adaptive` | 4.759 | **0.8135** | 209 |

`adaptive` achieves **54.6% lower wait** than `fixed_time` while preserving high cross-approach fairness (`0.8135` vs `0.7129` for `actuated`).

## 6.4 Oversaturated Failure Case (~2600 veh/h, 1200 s)

| Controller | Inserted | Throughput | Unserved Ratio | Mean Wait (s) | P95 Wait (s) | Mean Queue |
|---|---:|---:|---:|---:|---:|---:|
| `fixed_time` | 874 | 806 | 0.078 | 26.940 | 83.350 | 5.88 |
| `actuated` | 874 | 815 | 0.068 | 24.340 | 88.350 | 5.38 |
| `max_pressure` | 874 | 808 | 0.076 | 24.749 | 81.000 | 5.54 |
| `adaptive` | 874 | **816** | **0.066** | **21.745** | **78.000** | **4.61** |
| `dqn` | 754 | 641 | 0.150 | 52.766 | 92.000 | 15.96 |

**Failure Insight:** Under oversaturation exceeding junction capacity, all controllers build residual queues (`unserved_ratio >= 0.066`), and the lightly trained `dqn` policy degrades sharply out-of-distribution (`52.766 s` wait, `15.96` queue) compared to rule-bounded `adaptive` (`21.745 s`).
