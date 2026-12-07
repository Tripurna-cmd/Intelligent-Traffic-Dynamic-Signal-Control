# SignalX — Final Project Report (Module M8)

**Project Title:** Intelligent Dynamic Traffic Signal Control System: AI-Based Adaptive Controller Using Real-Time Vehicle Detection and Priority Management  
**Institution:** Vasireddy Venkatadri Institute of Technology (VVIT)  
**Department:** Artificial Intelligence and Machine Learning (AIML)  
**Batch:** AIML-C09  
**System Type:** Closed-Loop Simulation & Vision-Driven Control Prototype (SUMO/TraCI + YOLOv8 + ByteTrack + FastAPI)

> **Simulation Disclaimer:** All signal control timing experiments, vehicle counts, waiting-time reductions, and emergency preemption benchmarks in this project were evaluated in SUMO/TraCI microsimulation and controlled video/synthetic noise probes. No field hardware deployment was performed, and no labeled public CCTV ground-truth dataset (e.g., UA-DETRAC) was present in the workspace to claim physical-camera mAP benchmarks.

---

## 1. Abstract

Fixed-time traffic signal plans suffer from high vehicle idling under fluctuating or asymmetric urban demand and fail to expedite emergency vehicles cleanly. **SignalX** presents an end-to-end, safety-constrained intelligent traffic signal control system coupling computer-vision-based vehicle perception (**YOLOv8n + ByteTrack**) with a calibrated **SUMO/TraCI** four-approach intersection testbed. Across five implemented control strategies—Fixed-Time, Gap-Out Actuated, Max-Pressure, Density-Proportional Adaptive Control with Scoped Emergency Priority, and a stretch PressLight-inspired Deep Q-Network (DQN) agent—multi-seed SUMO experiments (`seeds = {42, 101, 202}`, `1200 s`) demonstrate that the **Adaptive + Priority** controller reduces mean vehicle waiting time by **66.8%** in off-peak (`10.105 s -> 3.355 s`, `p = 0.00067`), **62.9%** in peak (`10.761 s -> 3.994 s`, `p = 0.00027`), and **57.2%** in asymmetric demand (`10.443 s -> 4.470 s`, `p = 0.00102`), while achieving a **Jain's fairness index of 0.8135** (vs `0.7129` for Actuated) and cutting emergency vehicle delay by **76.4%** (`5.18 s -> 1.22 s` in ablation; `12.148 s -> 1.222 s` vs Fixed-Time).

---

## 2. System Architecture (Modules M1–M7)

```text
[Traffic Video / Camera / Simulated Counts]
                 │
                 ▼  (M2: YOLOv8n + ByteTrack 6D Kalman + Hungarian Matching)
      Per-Approach & Lane Vehicle Counts + Density Category (LOW..VERY HIGH)
                 │
                 ▼  (M3: DetectionSimulationBridge + DetectionNoiseModel)
  SUMO Lane Demand Mapping (North_L0/L1 -> NC_0/NC_1, etc.) + Timing Logger
                 │
                 ▼  (M1 & M4: Signal Controllers + Safety Guards)
   Fixed-Time | Actuated | Max-Pressure | Adaptive+Priority | PressLight DQN
                 │
                 ▼  (TraCI Step Loop + Metrics CSV/JSON)
          SUMO Intersection (four_arm.net.xml, 4 Approaches x 2 Lanes)
                 │
                 ▼  (M7: FastAPI REST API + Live Web Dashboard)
   /dashboard/ (Live Phase View, Before/After Table, M5/M6 Evaluation Plots)
```

### 2.1 Simulation Network & Scenarios (M1)
- **Network (`data/scenarios/intersection/network/four_arm.net.xml`):** 4-way signalized junction (`C`) with two-lane approaches (`NC`, `SC`, `EC`, `WC`) built cleanly via SUMO `netconvert` (`four_arm.nod.xml`, `four_arm.edg.xml`, `four_arm.tll.xml`).
- **Signal Plan:** 6-phase structure with permissive left turns (`GGGgrrrrGGGgrrrr` for NS Green, `rrrrGGGgrrrrGGGg` for EW Green), `3 s` yellow intervals, and `2 s` all-red clearance intervals.
- **Demand Scenarios (Synthetic, Seeded):**
  1. `off_peak` (~400 veh/h balanced)
  2. `peak` (~1200 veh/h balanced)
  3. `asymmetric` (~800 veh/h, dominant North/West load)
  4. `emergency_priority` (mixed peak traffic + periodic `vClass="emergency"` vehicles)
  5. `oversaturated` (~2600 veh/h exceeding junction saturation capacity)

### 2.2 Computer Vision & Density Pipeline (M2)
- **Detector (`backend/app/services/detection/vehicle_detector.py`):** Ultralytics `YOLOv8n` (`yolov8n.pt`) filtering COCO classes `2: car`, `3: motorcycle`, `5: bus`, `7: truck`.
- **Tracker (`backend/app/services/tracking/vehicle_tracker.py`):** ByteTrack-style 6D constant-velocity Kalman filter (`[cx, cy, w, h, vx, vy]`) with two-stage Hungarian IoU association (high-confidence first, then low-confidence occlusion recovery) plus coasting across brief missed frames and duplicate-free lane/approach counting via configurable polygonal/rectangular ROIs.
- **Density Estimator (`backend/app/services/density/density_estimator.py`):** Computes per-approach vehicle counts, physical-scale density estimates (veh/100 m over configured approach length), queue approximations, and thresholded density categories (`LOW`, `MEDIUM`, `HIGH`, `VERY HIGH`).
- **Noise & Evaluation (`noise_model.py`, `evaluator.py`):** Models configurable missed detections, false positives, and counting perturbations (`none`, `low`, `medium`, `high`) without crashing the downstream bridge; evaluates mAP@50, mAP@50:95, Precision, Recall, and Counting MAE/RMSE whenever ground-truth labels are supplied.

### 2.3 Closed-Loop Integration Bridge (M3)
- `DetectionSimulationBridge` maps camera ROIs (`North_L0/L1`, `South_L0/L1`, `East_L0/L1`, `West_L0/L1`) onto SUMO inbound lanes (`NC_0/NC_1`, `SC_0/SC_1`, `EC_0/EC_1`, `WC_0/WC_1`), logs per-cycle `loop_latency_ms` (`p95`, mean), and supports `drive_sumo_demand_from_state()` for online closed-loop runs.

### 2.4 Adaptive Controller, Priority Management & Stretch RL (M4)
- **Weighted Demand Score (`AdaptivePriorityController`):**
  $$S_d = z_d \cdot \left(1.5 \cdot q_d + 0.6 \cdot (n_d - q_d)\right)$$
  where $q_d$ is halting vehicle count, $n_d$ is total edge vehicle count, and $z_d$ is the configurable location zone priority weight.
- **Density-Proportional Green Allocation:** Combining North/South ($S_{\text{NS}}$) and East/West ($S_{\text{EW}}$) with optional time-of-day bias factors yields allocated target green duration bounded strictly between `effective_min_green` and `max_green`.
- **Mandatory Safety Constraints (Never Bypassed):**
  - `effective_min_green = max(min_green=12s, pedestrian_min_s=15s) = 15s`
  - `max_green = 60s`
  - `yellow_time = 3s`, `all_red_time = 2s` mandatory clearance on every switch
  - `anti_starvation_s = 70s` maximum opposing red wait when demand exists
- **Scoped Emergency Preemption:** Detects `vClass="emergency"` / `vType="emergency"` on inbound edges, completes `effective_min_green` + clearance safely, grants immediate green, and caps hold time at `max_preemption_s = 35s`.
- **Stretch PressLight DQN (`DQNPressLightController`):** 14-dimensional state (`q_in`, `c_in`, `d_out`, current phase, elapsed green normalized), `14 -> 64 -> 64 -> 2` PyTorch MLP Q-network + target network trained with PressLight reward $r_t = -\left(|P_{\text{NS}}| + |P_{\text{EW}}| + 0.1\,\bar{W}_t\right)$ over 8 SUMO training episodes (`models/dqn/presslight_dqn.pt`), gated identically by all M4 safety constraints.

---

## 3. Experimental Results (M5 & M6)

### 3.1 Multi-Seed Controller Comparison (`seeds = [42, 101, 202]`, `1200 s`)

| Scenario | Controller | Mean Wait (s) | P95 Wait (s) | Mean Queue | Throughput | Emergency Delay (s) | Paired p vs Fixed |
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

### 3.2 Priority Ablation, Detection Noise & Saturation Stress
- **Emergency Priority Ablation (`emergency_priority`, 3 seeds):** Enabling `priority_enabled=True` lowers emergency vehicle waiting time from **`5.18 ± 1.00 s`** to **`1.22 ± 0.67 s`** (**-76.4%**), while overall mean wait remains steady (`3.96 s` vs `3.96 s`).
- **Detection Noise Counting MAE (`evaluation/detection_evaluation.json`):** `none = 0.00`, `low = 0.52`, `medium = 1.66`, `high = 2.42` vehicles/frame. Closed-loop throughput across noise levels (`600 s`) stays resilient (`off_peak: 53–56`, `peak: 147`, `asymmetric: 104–106`; bridge loop latency `0.118–0.184 ms`).
- **Fairness vs. Efficiency (`asymmetric`, 1200 s):** Using Jain's Fairness Index over per-approach delays, `adaptive` achieves **`0.8135`** fairness alongside `4.759 s` mean wait, outperforming `actuated` (`0.7129`) and `max_pressure` (`0.7080`) on cross-approach equity.
- **Oversaturated Failure Case (`~2600 veh/h`, 1200 s):** All controllers accumulate residual queues (`unserved_ratio >= 0.066`), where rule-bounded `adaptive` achieves the best throughput (`816/874`) and lowest mean wait (`21.745 s`) vs `fixed_time` (`26.940 s`), whereas the lightly trained 8-episode `dqn` degrades out-of-distribution (`52.766 s` wait, `15.96` mean queue).

---

## 4. Honest Limitations & Future Work

1. **Simulation-Only Validation:** Results rely on calibrated synthetic SUMO demand profiles; field induction loops or municipal CCTV feeds were outside project scope.
2. **Ground-Truth Detection Labels:** `YOLOv8n` + `ByteTrack` was verified on reference image (`bus.jpg`) and generated MP4 probes; `data/videos/` holds no external annotated dataset, so real-camera mAP@50 awaits field annotation.
3. **RL Sample Complexity:** Our 8-episode PressLight DQN prototype proves end-to-end TraCI RL integration and emergency preemption compatibility (`2.222 s` emergency delay), yet requires much longer multi-regime training (`100+` episodes with normalized saturation-aware state scaling) to surpass analytical Adaptive control out-of-distribution.
4. **Multi-Intersection Scaling:** Extending `AdaptivePriorityController` and `CoLight`-style graph attention across arterial corridors is a natural next step.

---

## 5. References

1. F. V. Webster, *Traffic Signal Settings*, Road Research Technical Paper No. 39, HMSO, London, 1958.
2. P. Varaiya, "Max pressure control of a network of signalized intersections," *Transportation Research Part C*, vol. 36, pp. 177–195, 2013.
3. H. Wei, G. Zheng, V. Gayah, and Z. Li, "A Survey on Traffic Signal Control Methods," *arXiv:1904.08117*, 2019.
4. H. Wei et al., "PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network," *Proc. ACM SIGKDD*, pp. 1290–1298, 2019.
5. H. Wei et al., "CoLight: Learning Network-level Cooperation for Traffic Signal Control," *Proc. ACM CIKM*, pp. 1913–1922, 2019.
6. Y. Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box," *ECCV*, 2022.
