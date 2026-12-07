# SignalX — Module M1: Simulation Environment & Baselines

## 1. M1.1 Four-Approach SUMO Intersection
- **Network Source Files:** `data/scenarios/intersection/network/four_arm.nod.xml`, `four_arm.edg.xml`, `four_arm.tll.xml`
- **Generated Network:** `data/scenarios/intersection/network/four_arm.net.xml` (built via `data/scenarios/intersection/build_network.py` using Eclipse SUMO `netconvert 1.28.0`)
- **Geometry:** Controlled central junction `C` at `(0, 0)` with four 200 m arms (`N`, `S`, `E`, `W`), 2 inbound lanes and 2 outbound lanes per approach (`speed=13.89 m/s`, `priority=12`), no U-turns (`--no-turnarounds true`).
- **Inbound / Outbound Edges:**
  - North: `NC` (inbound), `CN` (outbound)
  - South: `SC` (inbound), `CS` (outbound)
  - East: `EC` (inbound), `CE` (outbound)
  - West: `WC` (inbound), `CW` (outbound)
- **Signal Safety & Phase Design (`baseline_fixed`, 94 s cycle):**
  - Link mapping (16 indices): `0-3` = `NC` (right, through, through, left), `4-7` = `EC`, `8-11` = `SC`, `12-15` = `WC`.
  - Phase 0 (`NS_GREEN`, 42 s): `GGGgrrrrGGGgrrrr` (permissive `'g'` on left-turn links `3` and `11` so left-turners yield to opposing through `'G'`).
  - Phase 1 (`NS_YELLOW`, 3 s): `yyyyrrrryyyyrrrr`.
  - Phase 2 (`ALL_RED_NS`, 2 s): `rrrrrrrrrrrrrrrr` (clearance).
  - Phase 3 (`EW_GREEN`, 42 s): `rrrrGGGgrrrrGGGg` (permissive `'g'` on left-turn links `7` and `15`).
  - Phase 4 (`EW_YELLOW`, 3 s): `rrrryyyyrrrryyyy`.
  - Phase 5 (`ALL_RED_EW`, 2 s): `rrrrrrrrrrrrrrrr` (clearance).
  - Conflicting movements never receive priority green simultaneously.

---

## 2. M1.2 Reproducible Traffic Demand Scenarios
All demand files reside in `data/scenarios/demand/` and `.sumocfg` files in `data/scenarios/intersection/configuration/`.  
*Note: All traffic demand volumes are synthetic engineering assumptions (`seed=42`, `3600 s` duration), NOT measured Indian field traffic counts.*

| Scenario | Config | Demand File | Vehicles Inserted (3600s) | Vehicle Mix | Pattern |
|---|---|---|---|---|---|
| `off_peak` | `off_peak.sumocfg` | `off_peak.rou.xml` | 286 | `passenger`, `truck`, `bus`, `motorcycle` | Low balanced flows across 12 OD pairs |
| `peak` | `peak.sumocfg` | `peak.rou.xml` | 888 | `passenger`, `truck`, `bus`, `motorcycle` | High uniform peak demand (~3× off-peak) |
| `asymmetric` | `asymmetric.sumocfg` | `asymmetric.rou.xml` | 614 | `passenger`, `truck`, `bus`, `motorcycle` | Heavy North & West inbound commute; light South & East |

---

## 3. M1.3 Baseline Signal Controllers
1. **Fixed-Time (`backend/app/services/controllers/fixed_time.py`):**
   - Pre-timed 94 s cycle (`42s` green, `3s` yellow, `2s` all-red per phase pair).
   - Properly decodes 16-char SUMO state strings to `North`, `South`, `East`, `West`.
2. **Actuated (`backend/app/services/controllers/actuated.py`):**
   - Gap-based full-actuated control with `min_green=15s`, `max_green=60s`, `passage_time=3s`, `yellow=3s`, `all_red=2s`.
   - Monitors a 55 m virtual stop-bar detection zone and halted vehicles on active inbound edges (`NC`/`SC` or `EC`/`WC`), resetting the gap timer on arrivals and terminating on gap-out or max-green force-off.
3. **Max-Pressure (`backend/app/services/controllers/max_pressure.py`):**
   - Implements Varaiya (2013) pressure `P(p) = sum max(0, q_upstream - d_downstream)` over movements `NS=[("NC","CS"),("SC","CN")]` and `EW=[("EC","CW"),("WC","CE")]`.
   - Evaluates switches at `control_interval=10s` subject to `min_green=15s`, `max_green=60s` anti-starvation cap, `yellow=3s`, and `all_red=2s`.

---

## 4. M1.4 TraCI Metrics & CSV Logging
`SimulationRunner` (`backend/app/services/simulation/runner.py`) and `MetricLogger` (`backend/app/services/simulation/metric_logger.py`) record every `log_every` steps:
- `step` (step index), `sim_time_s` (seconds)
- `vehicle_count` (total active vehicles)
- `count_north`, `count_south`, `count_east`, `count_west` (vehicles per approach)
- `queue_north`, `queue_south`, `queue_east`, `queue_west` (halted vehicles `< 0.1 m/s` per approach)
- `mean_speed_ms` (m/s), `mean_waiting_s` (seconds), `mean_travel_time_s` (seconds of arrived trips)
- `throughput` (cumulative arrived vehicles)
- `current_phase` (e.g., `NS_GREEN`), `green_duration_s` (seconds), `tl_state` (16-char TraCI string)

Exports are written to `evaluation/logs/<scenario>_<controller>_<run_id>.csv` and `.json`.

---

## 5. M1.5 Verified 3×3 SUMO Benchmark Results
Executed via `.\venv\Scripts\python.exe evaluation/compare_baselines.py` (3600 simulated seconds, `seed=42`, Eclipse SUMO 1.28.0 + TraCI):

| Scenario | Controller | Mean Wait (s) | Mean Travel Time (s) | Mean Queue (veh/arm) | Mean Speed (m/s) | Throughput (veh) |
|---|---|---:|---:|---:|---:|---:|
| `off_peak` | `fixed_time` | 9.835 | 48.640 | 0.25 | 7.352 | 286 |
| `off_peak` | `actuated` | 3.006 | 40.885 | 0.11 | 9.066 | 286 |
| `off_peak` | `max_pressure` | 5.087 | 44.210 | 0.15 | 8.295 | 286 |
| `peak` | `fixed_time` | 10.445 | 50.476 | 0.81 | 7.579 | 883 |
| `peak` | `actuated` | 4.129 | 42.326 | 0.36 | 9.374 | 886 |
| `peak` | `max_pressure` | 6.006 | 45.091 | 0.59 | 8.501 | 886 |
| `asymmetric` | `fixed_time` | 10.277 | 49.802 | 0.57 | 7.734 | 612 |
| `asymmetric` | `actuated` | 3.487 | 41.020 | 0.21 | 9.779 | 611 |
| `asymmetric` | `max_pressure` | 5.615 | 43.895 | 0.37 | 8.880 | 611 |
