# SignalX — M0 Week 1 Reading Notes
# Intelligent Dynamic Traffic Signal Control System

**Author:** SignalX Team — AIML-C09  
**Date:** November 2026  
**Purpose:** M0 Foundations — Week 1 Deliverable

---

## 1. Traffic Signal Control Basics

### 1.1 Key Terminology

| Term | Definition |
|------|-----------|
| **Phase** | A set of non-conflicting movements that receive green simultaneously |
| **Interval** | A time period with a constant signal indication |
| **Cycle** | One complete sequence of all signal phases |
| **Cycle Length (C)** | Total time for one complete cycle (seconds) |
| **Split** | The percentage of cycle time allocated to each phase |
| **Offset** | Time difference between cycles at adjacent intersections |
| **Lost Time** | Time wasted during phase transitions (yellow + all-red) |
| **Green Ratio (g/C)** | Fraction of cycle that a phase has green |

### 1.2 Signal Phase Types

**Four-arm intersection with two phases (implemented in SignalX):**

```
Phase A (NS):              Phase B (EW):
  ↑N ↓S     (green)         ←W →E    (green)
  ←W →E     (red)           ↑N ↓S   (red)
```

**Phase plan implemented:**
- Phase 0: NS Green — 42 s
- Phase 1: NS Yellow — 3 s
- Phase 2: All-Red — 2 s (clearance)
- Phase 3: EW Green — 42 s
- Phase 4: EW Yellow — 3 s
- Phase 5: All-Red — 2 s (clearance)
- **Total cycle = 94 s**

---

## 2. Types of Signal Control

### 2.1 Fixed-Time Control

Also called **pre-timed control**. The signal cycle, phase plan, and green splits are determined offline from historical traffic counts and remain constant during operation.

**Webster (1958) optimal cycle length formula:**

$$C_{opt} = \frac{1.5L + 5}{1 - \sum_i Y_i}$$

Where:
- $C_{opt}$ = optimal cycle length (s)
- $L$ = total lost time per cycle (s)
- $Y_i$ = critical flow ratio for phase $i$ = $q_i / s_i$
- $q_i$ = approach flow (veh/s)
- $s_i$ = saturation flow (veh/s)

**Advantages:** Simple, deterministic, coordinated.  
**Disadvantages:** Cannot respond to real-time variations. Wastes green during low demand.

### 2.2 Actuated Control

Extends or terminates phases based on **vehicle detection** (loop detectors, radar, video).

- **Semi-actuated:** Only minor-street phases are actuated.
- **Full-actuated:** All phases are actuated.

**Gap-out mechanism (implemented):**
1. Start green phase for minimum green time.
2. Extend green if a vehicle is detected within passage time gap.
3. Terminate green on gap-out OR if maximum green is reached.

### 2.3 Adaptive Control

Also called **real-time traffic-responsive control**. Uses current and predicted traffic state to optimise signal timings dynamically.

Examples: SCOOT, SCATS, InSync, OPAC, RHODES.

**SignalX adaptive controller:** DQN-based (planned for Weeks 5+).

### 2.4 Max-Pressure Control (Varaiya, 2013)

Provably throughput-optimal for arbitrary networks.

**Algorithm:**
1. For each movement $m$, compute: $w_m = q_m^{upstream} - q_m^{downstream}$
2. For each phase $p$, compute pressure: $P(p) = \sum_{m \in p} \max(0, w_m)$
3. Activate the phase with highest $P(p)$, subject to minimum green.

---

## 3. Performance Metrics

| Metric | Description | Unit | TraCI API |
|--------|-------------|------|-----------|
| Queue length | Number of halted vehicles per approach | vehicles | `traci.edge.getLastStepHaltingNumber()` |
| Waiting time | Time a vehicle spends at speed < 0.1 m/s | seconds | `traci.vehicle.getAccumulatedWaitingTime()` |
| Throughput | Vehicles that successfully exit the network | veh/h | `traci.simulation.getArrivedNumber()` |
| Mean speed | Average speed of all vehicles in network | m/s | `traci.vehicle.getSpeed()` |
| Delay | Actual travel time minus free-flow travel time | seconds | computed |

---

## 4. YOLO Object Detection

### 4.1 Architecture Basics

**YOLO (You Only Look Once):**
- Single-stage detector — predicts bounding boxes and class probabilities in one pass.
- Processes image as an S×S grid; each cell predicts B bounding boxes.
- **YOLOv8 (Ultralytics, 2023):** State-of-the-art, available in nano/small/medium/large variants.

### 4.2 Key Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| **IoU** | $\frac{Area(A \cap B)}{Area(A \cup B)}$ | Overlap between predicted and ground-truth boxes |
| **Precision** | TP / (TP + FP) | Fraction of detections that are correct |
| **Recall** | TP / (TP + FN) | Fraction of true objects detected |
| **AP** | Area under P-R curve | Per-class detection quality |
| **mAP@0.5** | Mean AP at IoU=0.5 | Standard COCO benchmark metric |

### 4.3 COCO Vehicle Classes

| Class ID | Name |
|----------|------|
| 2 | car |
| 3 | motorcycle |
| 5 | bus |
| 7 | truck |

### 4.4 Density Estimation

```
vehicle_count      detected vehicles in approach ROI
density = ———————————————— = ————————————————————————————
          approach_length    physical length of monitored segment
```

Units: vehicles per 100 metres of road.

---

## 5. SUMO + TraCI Basics

### 5.1 SUMO Components

| Tool | Purpose |
|------|---------|
| `sumo` | Headless simulation binary |
| `sumo-gui` | Graphical simulation viewer |
| `netconvert` | Network builder (from node/edge XML) |
| `NetEdit` | Graphical network editor |
| `duarouter` | Dynamic user assignment router |
| TraCI | Traffic Control Interface (Python API) |

### 5.2 Key TraCI Calls Used in SignalX

```python
import traci

# Start simulation
traci.start(["sumo", "-c", "config.sumocfg"])

# Step
traci.simulationStep()

# Queue on an edge
traci.edge.getLastStepHaltingNumber("NC")

# Vehicle count
traci.vehicle.getIDCount()

# Waiting time
traci.vehicle.getAccumulatedWaitingTime(veh_id)

# Signal state
traci.trafficlight.getRedYellowGreenState("C")
traci.trafficlight.setRedYellowGreenState("C", "GGGGrrrr")

# Arrived vehicles
traci.simulation.getArrivedNumber()

# Close
traci.close()
```

---

## 6. Week 1 Deliverable Status

| Item | Status | Evidence |
|------|--------|---------|
| Reading notes | ✅ Complete | This document |
| SUMO network files created | ✅ Complete | `data/scenarios/intersection/network/` |
| Traffic demand scenarios (3) | ✅ Complete | `data/scenarios/demand/` |
| Signal phase plan documented | ✅ Complete | README.md + tll.xml |
| Fixed-time controller | ✅ Implemented | `services/controllers/fixed_time.py` |
| Actuated controller | ✅ Implemented | `services/controllers/actuated.py` |
| Max-pressure controller | ✅ Implemented | `services/controllers/max_pressure.py` |
| Metric logger | ✅ Implemented | `services/simulation/metric_logger.py` |
| FastAPI backend updated | ✅ Working | `main.py` + API routes |
| SUMO running demo | ⚠️ SUMO not installed | Install from sumo.dlr.de |

**Blocker:** SUMO is not installed on this machine. All code is written and ready. After SUMO installation, run `build_network.py` and the simulations will execute.

---

## 7. References

1. Webster, F.V. (1958). *Traffic signal settings*. Road Research Technical Paper No. 39, HMSO, UK.
2. Varaiya, P. (2013). The max-pressure controller for arbitrary networks of signalized intersections. *Advances in Dynamic Network Modeling in Complex Transportation Systems*.
3. Redmon, J. et al. (2016). You Only Look Once: Unified, Real-Time Object Detection. *CVPR*.
4. Jocher, G. et al. (2023). *Ultralytics YOLOv8*. https://github.com/ultralytics/ultralytics
5. Zhang, Y. et al. (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. *ECCV*.
6. DLR. (2023). *SUMO Documentation*. https://sumo.dlr.de/docs/
