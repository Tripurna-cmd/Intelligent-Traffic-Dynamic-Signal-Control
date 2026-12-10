# SignalX — Four-Arm Intersection

## Network Design

```
              North (N)  200 m
                  |
                  |  NC (2 lanes, inbound)
                  |
  West (W) ——————[C]—————— East (E)
            WC   | junction   EC
         200 m   |            200 m
                 | SC
                 |
              South (S) 200 m
```

| Parameter       | Value                        |
|-----------------|------------------------------|
| Junction type   | traffic_light (SUMO)         |
| Road speed      | 50 km/h (13.89 m/s)          |
| Lanes/approach  | 2 inbound + 2 outbound       |
| Approach length | 200 m from junction          |
| Junction ID     | `C`                          |
| Traffic-light ID| `C`                          |

## Signal Phase Plan (Fixed-Time Baseline)

| Phase | Description      | State      | Duration |
|-------|-----------------|------------|----------|
| 0     | NS Green         | GGGGrrrr   | 42 s     |
| 1     | NS Yellow        | yyyyrrrr   | 3 s      |
| 2     | All-Red          | rrrrrrrr   | 2 s      |
| 3     | EW Green         | rrrrGGGG   | 42 s     |
| 4     | EW Yellow        | rrrryyyy   | 3 s      |
| 5     | All-Red          | rrrrrrrr   | 2 s      |
| **Total** | **Full cycle** |           | **94 s** |

State string indices: 0–1 = North lanes, 2–3 = South lanes, 4–5 = East lanes, 6–7 = West lanes.

No conflicting movements receive green simultaneously.

## Files

| File                           | Purpose                                      |
|--------------------------------|----------------------------------------------|
| `network/four_arm.nod.xml`     | Node (junction) definitions                  |
| `network/four_arm.edg.xml`     | Edge (road) definitions                      |
| `network/four_arm.tll.xml`     | Traffic-light logic                          |
| `network/four_arm.net.xml`     | **Generated** network (run build_network.py) |
| `routes/vehicle_types.rou.xml` | Vehicle types and route definitions           |
| `configuration/off_peak.sumocfg` | SUMO config for off-peak scenario           |
| `configuration/peak.sumocfg`   | SUMO config for peak scenario                |
| `configuration/asymmetric.sumocfg` | SUMO config for asymmetric scenario      |
| `build_network.py`             | Network builder script (run first)           |

## How to Build the Network

After installing SUMO:

```bash
# 1. Set SUMO_HOME (if not set automatically by SUMO installer)
$env:SUMO_HOME = "C:\Program Files (x86)\Eclipse\Sumo"

# 2. Build the network
python data/scenarios/intersection/build_network.py

# 3. Verify the .net.xml was created
ls data/scenarios/intersection/network/four_arm.net.xml
```

## How to Run a Simulation

```bash
# Using the Python runner (TraCI)
python -m backend.app.services.simulation.runner --scenario off_peak --controller fixed_time

# Or via FastAPI
# POST http://127.0.0.1:8000/api/simulation/run?scenario=off_peak&controller=fixed_time
```

## Traffic Demand Scenarios

| Scenario   | Volume (veh/h) | Pattern          | File                       |
|------------|---------------|------------------|----------------------------|
| Off-peak   | ~400          | Uniform          | demand/off_peak.rou.xml    |
| Peak       | ~1200         | Uniform (3×)     | demand/peak.rou.xml        |
| Asymmetric | ~800          | N→S and W→E heavy | demand/asymmetric.rou.xml |

**Note:** All volumes are assumed (not measured Indian traffic data). Seed=42 for reproducibility.
