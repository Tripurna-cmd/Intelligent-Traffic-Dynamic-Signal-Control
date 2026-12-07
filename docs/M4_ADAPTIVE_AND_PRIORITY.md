# SignalX — Module M4: Adaptive Controller + Priority Management

## 1. Submodules Implemented
- **4.1 Density-Proportional & Pressure-Weighted Allocation (`AdaptivePriorityController`):** Computes weighted demand scores (`1.5 * halted + 0.6 * moving`) per approach (`North`, `South`, `East`, `West`) and allocates green share dynamically between `effective_min_green` and `max_green`.
- **4.2 Time-of-Day Schedules & Location Priority Zones:** Configurable `TIME_OF_DAY_PROFILES` (`default`, `morning_peak`, `midday`, `evening_peak`, `night`) and per-approach `zone_weights` (e.g., `North: 1.15`, `West: 1.10`).
- **4.3 Safety Constraints:**
  - `min_green` (`12 s`) and `pedestrian_min_s` (`15 s`) -> `effective_min_green = max(min_green, pedestrian_min_s) = 15 s`
  - `max_green = 60 s`
  - `yellow_time = 3 s`, `all_red_time = 2 s` clearance intervals (never skipped)
  - `anti_starvation_s = 70 s` forcing phase switch if opposing approach has queued demand
- **4.4 Stretch RL Controller (`DQNPressLightController`):**
  - 14-dimensional normalized intersection state (`q_in`, `c_in`, `d_out`, `phase_is_ew`, `elapsed_norm`)
  - 3-layer PyTorch MLP Q-network (`14 -> 64 -> 64 -> 2`) with target network and experience replay
  - PressLight reward: $r_t = -\left(|P_{\text{NS}}| + |P_{\text{EW}}| + 0.1\,\bar{W}_t\right)$
  - Trained via `evaluation/train_dqn_presslight.py`, saved to `models/dqn/presslight_dqn.pt`, gated by all M4 safety constraints.
- **4.5 Scoped Emergency-Vehicle Priority (`priority_enabled`):**
  - Detects `vType="emergency"` / `vClass="emergency"` on inbound edges (`NC, SC, EC, WC`) via TraCI.
  - Safely transitions after `effective_min_green` through yellow + all-red clearance to grant green until cleared (capped by `max_preemption_s = 35 s`).
  - Scenario fixture: `data/scenarios/demand/emergency_priority.rou.xml`.
