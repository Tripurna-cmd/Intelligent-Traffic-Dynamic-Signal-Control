# SignalX — Module M0: Foundations (Traffic Control, Detection, Simulation & RL)

**Batch:** AIML-C09 | **Timeline:** Week 1 | **Deliverable:** Reading notes + SUMO demo intersection

---

## 0.1 Signal-Control Basics
- **Phase:** Set of non-conflicting movements simultaneously receiving green (`NS_GREEN`, `EW_GREEN`).
- **Cycle ($C$):** Complete sequence of phases including yellow ($3\,\text{s}$) and all-red clearance ($2\,\text{s}$).
- **Control Paradigms:**
  1. **Fixed-Time (Webster, 1958):** Pre-timed cycle splits from offline demand estimates; deterministic but unresponsive to real-time fluctuations.
  2. **Actuated Control:** Extends green up to `max_green` while stop-bar detectors register arrivals within `passage_time`, terminating on gap-out.
  3. **Max-Pressure (Varaiya, 2013):** Selects the phase maximizing $\sum_{m \in p} \max(0, q_{\text{up},m} - d_{\text{down},m})$, provably throughput-optimal under stability conditions.
  4. **Adaptive & RL Control:** Real-time density-proportional allocation and Deep Reinforcement Learning (PressLight, CoLight, IntelliLight).

## 0.2 Object Detection (YOLO) & Counting
- **YOLOv8:** Single-stage anchor-free detector filtering COCO vehicle classes (`2: car`, `3: motorcycle`, `5: bus`, `7: truck`).
- **Metrics:**
  - $\text{IoU} = \frac{|A \cap B|}{|A \cup B|}$, $\text{Precision} = \frac{TP}{TP+FP}$, $\text{Recall} = \frac{TP}{TP+FN}$.
  - **mAP@0.5 / mAP@0.5:0.95:** Mean Average Precision across vehicle classes and IoU thresholds.
  - **Counting MAE:** $\frac{1}{N}\sum_{t=1}^{N} |\hat{c}_t - c_t|$.

## 0.3 SUMO Simulation & TraCI Interface
- Network built via `netconvert` from `four_arm.nod.xml`, `four_arm.edg.xml`, `four_arm.tll.xml` -> `four_arm.net.xml`.
- Controlled programmatically step-by-step via Python `traci` (`traci.simulationStep()`, `traci.edge.*`, `traci.trafficlight.*`, `traci.vehicle.*`).

## 0.4 RL Foundations (MDP, DQN & Base Papers)
- **Survey Reference:** Wei et al., *A Survey on Traffic Signal Control Methods* (`arXiv:1904.08117`).
- **Base Paper Reference:** PressLight (Wei et al., *KDD 2019*) and CoLight (Wei et al., *CIKM 2019*).
- **MDP Formulation for SignalX:**
  - **State ($s_t$):** Per-approach vehicle queues, estimated traffic densities, downstream occupancies, current phase one-hot, elapsed phase time, and emergency vehicle indicators.
  - **Action ($a_t \in \{0, 1\}$):** Select/maintain compatible phase (`0 = NS_GREEN`, `1 = EW_GREEN`), subject to safety transitions (yellow + all-red) and `min_green`/`max_green`/`pedestrian_min` guards.
  - **Reward ($r_t$):** Negative intersection pressure / delay: $r_t = -\left(\sum_m |w_m| + \alpha \cdot \bar{W}_t\right)$.
  - **DQN Update:** $Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \eta \left[r_t + \gamma \max_{a'} Q_{\text{target}}(s_{t+1}, a') - Q(s_t, a_t)\right]$.
