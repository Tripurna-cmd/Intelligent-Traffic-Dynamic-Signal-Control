
from pathlib import Path
import subprocess
import shutil
import xml.etree.ElementTree as ET

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ADVANCED_DIR = BASE_DIR / "advanced"

ADVANCED_DIR.mkdir(parents=True, exist_ok=True)

SUMO_HOME = Path(
    r"C:\Program Files (x86)\Eclipse\Sumo"
)

ROAD_LENGTH = 200
LANES = 3
SPEED = 13.89
DURATION = 3600

DIRECTIONS = ["N", "S", "E", "W"]

print("=" * 60)
print("ADVANCED INTELLIGENT TRAFFIC CONTROL")
print("SUMO INTERSECTION GENERATOR")
print("=" * 60)


def save_xml(filename, root):
    path = ADVANCED_DIR / filename

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")

    tree.write(
        path,
        encoding="utf-8",
        xml_declaration=True
    )

    print(f"[CREATED] {filename}")


# ==========================================
# 1. CREATE INTERSECTION NODES
# ==========================================

nodes = ET.Element("nodes")

positions = {
    "J0": (0, 0),
    "N": (0, ROAD_LENGTH),
    "S": (0, -ROAD_LENGTH),
    "E": (ROAD_LENGTH, 0),
    "W": (-ROAD_LENGTH, 0)
}

for name, (x, y) in positions.items():

    ET.SubElement(
        nodes,
        "node",
        {
            "id": name,
            "x": str(x),
            "y": str(y),
            "type": (
                "traffic_light"
                if name == "J0"
                else "priority"
            )
        }
    )

save_xml("intersection.nod.xml", nodes)


# ==========================================
# 2. CREATE THREE-LANE ROADS
# ==========================================

edges = ET.Element("edges")

for direction in DIRECTIONS:

    ET.SubElement(
        edges,
        "edge",
        {
            "id": f"{direction}_in",
            "from": direction,
            "to": "J0",
            "numLanes": str(LANES),
            "speed": str(SPEED),
            "width": "3.5"
        }
    )

    ET.SubElement(
        edges,
        "edge",
        {
            "id": f"{direction}_out",
            "from": "J0",
            "to": direction,
            "numLanes": str(LANES),
            "speed": str(SPEED),
            "width": "3.5"
        }
    )

save_xml("intersection.edg.xml", edges)


# ==========================================
# 3. LEFT, STRAIGHT AND RIGHT CONNECTIONS
# ==========================================

connections = ET.Element("connections")

turns = {
    "N": {"left": "E", "straight": "S", "right": "W"},
    "S": {"left": "W", "straight": "N", "right": "E"},
    "E": {"left": "S", "straight": "W", "right": "N"},
    "W": {"left": "N", "straight": "E", "right": "S"}
}

lane_mapping = {
    "left": 0,
    "straight": 1,
    "right": 2
}

for direction, movements in turns.items():

    for movement, destination in movements.items():

        lane = lane_mapping[movement]

        ET.SubElement(
            connections,
            "connection",
            {
                "from": f"{direction}_in",
                "to": f"{destination}_out",
                "fromLane": str(lane),
                "toLane": str(lane)
            }
        )

save_xml("intersection.con.xml", connections)


# ==========================================
# 4. MULTIPLE VEHICLE TYPES
# ==========================================

routes = ET.Element("routes")

vehicle_types = [
    {
        "id": "car",
        "vClass": "passenger",
        "length": "4.5",
        "maxSpeed": "13.89",
        "accel": "2.6",
        "decel": "4.5",
        "color": "0,120,255"
    },
    {
        "id": "motorcycle",
        "vClass": "motorcycle",
        "length": "2.0",
        "maxSpeed": "13.89",
        "accel": "3.0",
        "decel": "4.5",
        "color": "255,200,0"
    },
    {
        "id": "bus",
        "vClass": "bus",
        "length": "12",
        "maxSpeed": "11.11",
        "accel": "1.2",
        "decel": "4.0",
        "color": "0,200,80"
    },
    {
        "id": "truck",
        "vClass": "truck",
        "length": "10",
        "maxSpeed": "10",
        "accel": "1.0",
        "decel": "4.0",
        "color": "255,120,0"
    },
    {
        "id": "ambulance",
        "vClass": "emergency",
        "length": "5.5",
        "maxSpeed": "13.89",
        "color": "255,255,255"
    },
    {
        "id": "fire_engine",
        "vClass": "emergency",
        "length": "8",
        "maxSpeed": "13.89",
        "color": "255,0,0"
    }
]

for vehicle_type in vehicle_types:
    ET.SubElement(routes, "vType", vehicle_type)


# ==========================================
# 5. VEHICLE TYPE DISTRIBUTION
# ==========================================

ET.SubElement(
    routes,
    "vTypeDistribution",
    {
        "id": "mixed_traffic",
        "vTypes": "car motorcycle bus truck",
        "probs": "0.55 0.30 0.08 0.07"
    }
)


# ==========================================
# 6. GENERATE ALL 12 ROUTES
# ==========================================

for direction, movements in turns.items():

    for movement, destination in movements.items():

        ET.SubElement(
            routes,
            "route",
            {
                "id": f"{direction}_{movement}",
                "edges": (
                    f"{direction}_in "
                    f"{destination}_out"
                )
            }
        )


# ==========================================
# 7. VARIABLE TRAFFIC DEMAND
# ==========================================

traffic_periods = [
    (0, 900, {
        "N": 400,
        "S": 300,
        "E": 700,
        "W": 200
    }),
    (900, 1800, {
        "N": 800,
        "S": 500,
        "E": 1200,
        "W": 400
    }),
    (1800, 2700, {
        "N": 1100,
        "S": 800,
        "E": 500,
        "W": 300
    }),
    (2700, 3600, {
        "N": 300,
        "S": 400,
        "E": 500,
        "W": 200
    })
]

turn_ratios = {
    "left": 0.20,
    "straight": 0.60,
    "right": 0.20
}

departures = []

for period, (begin, end, demands) in enumerate(
    traffic_periods
):

    for direction, demand in demands.items():

        for movement, ratio in turn_ratios.items():

            departures.append((
                begin,
                "flow",
                {
                    "id": (
                        f"flow_{period}_"
                        f"{direction}_{movement}"
                    ),
                    "type": "mixed_traffic",
                    "route": f"{direction}_{movement}",
                    "begin": str(begin),
                    "end": str(end),
                    "vehsPerHour": str(
                        int(demand * ratio)
                    ),
                    "departLane": str(
                        lane_mapping[movement]
                    )
                }
            ))


# ==========================================
# 8. EMERGENCY VEHICLES
# ==========================================

departures.append((
    300,
    "vehicle",
    {
        "id": "ambulance_01",
        "type": "ambulance",
        "route": "N_straight",
        "depart": "300",
        "departLane": "1"
    }
))

departures.append((
    1200,
    "vehicle",
    {
        "id": "fire_engine_01",
        "type": "fire_engine",
        "route": "E_straight",
        "depart": "1200",
        "departLane": "1"
    }
))

departures.append((
    2400,
    "vehicle",
    {
        "id": "ambulance_02",
        "type": "ambulance",
        "route": "S_straight",
        "depart": "2400",
        "departLane": "1"
    }
))

# SUMO departures must be ordered by time

for _, tag, attributes in sorted(
    departures,
    key=lambda item: item[0]
):
    ET.SubElement(routes, tag, attributes)

save_xml("intersection.rou.xml", routes)


# ==========================================
# 9. SIMULATION CONFIGURATION
# ==========================================

config = ET.Element("configuration")

inputs = ET.SubElement(config, "input")

ET.SubElement(
    inputs,
    "net-file",
    {"value": "intersection.net.xml"}
)

ET.SubElement(
    inputs,
    "route-files",
    {"value": "intersection.rou.xml"}
)

time = ET.SubElement(config, "time")

ET.SubElement(time, "begin", {"value": "0"})

ET.SubElement(
    time,
    "end",
    {"value": str(DURATION)}
)

ET.SubElement(
    time,
    "step-length",
    {"value": "1"}
)

report = ET.SubElement(config, "report")

ET.SubElement(
    report,
    "no-step-log",
    {"value": "true"}
)

save_xml("intersection.sumocfg", config)


# ==========================================
# 10. GENERATE ROAD NETWORK
# ==========================================

netconvert = shutil.which("netconvert")

if netconvert is None:
    netconvert = str(
        SUMO_HOME / "bin" / "netconvert.exe"
    )

if not Path(netconvert).is_file():
    raise FileNotFoundError(
        "SUMO netconvert executable not found"
    )

command = [
    netconvert,
    "--node-files",
    str(ADVANCED_DIR / "intersection.nod.xml"),
    "--edge-files",
    str(ADVANCED_DIR / "intersection.edg.xml"),
    "--connection-files",
    str(ADVANCED_DIR / "intersection.con.xml"),
    "--output-file",
    str(ADVANCED_DIR / "intersection.net.xml"),
    "--lefthand", "true",
    "--no-turnarounds", "true"
]

print("\nGenerating advanced road network...")

subprocess.run(command, check=True)


# ==========================================
# 11. VALIDATE XML FILES
# ==========================================

print("\nValidating generated files...")

for path in ADVANCED_DIR.iterdir():

    if path.suffix in [".xml", ".sumocfg"]:

        ET.parse(path)

        print(
            f"[PASSED] {path.name} "
            f"| {path.stat().st_size} bytes"
        )


print("\n" + "=" * 60)
print("ADVANCED INTERSECTION CREATED")
print("=" * 60)
print("Directions           : 4")
print("Incoming lanes       : 12")
print("Outgoing lanes       : 12")
print("Vehicle types        : 6")
print("Traffic routes       : 12")
print("Driving side         : LEFT")
print("Emergency vehicles   : 3 scheduled")
print("Traffic demand       : VARIABLE")
print("Simulation duration  : 3600 seconds")
print("=" * 60)
print("READY FOR SIMULATION TEST")
print("=" * 60)
