
from pathlib import Path
import subprocess
import shutil
import xml.etree.ElementTree as ET

BASE_DIR = Path(__file__).resolve().parent

print("=" * 60)
print("INTELLIGENT TRAFFIC CONTROL SYSTEM")
print("SUMO INTERSECTION GENERATOR")
print("=" * 60)


def save_xml(filename, root):
    path = BASE_DIR / filename

    # Back up existing non-empty files
    if path.exists() and path.stat().st_size > 0:
        backup = path.with_suffix(path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(path, backup)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")

    tree.write(
        path,
        encoding="utf-8",
        xml_declaration=True
    )

    print(f"[CREATED] {filename}")


# ==========================================
# 1. CREATE JUNCTION NODES
# ==========================================

nodes = ET.Element("nodes")

positions = {
    "J0": (0, 0),
    "N": (0, 300),
    "S": (0, -300),
    "E": (300, 0),
    "W": (-300, 0)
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
# 2. CREATE ROADS AND LANES
# ==========================================

edges = ET.Element("edges")

directions = ["N", "S", "E", "W"]

for direction in directions:

    ET.SubElement(
        edges,
        "edge",
        {
            "id": f"{direction}_in",
            "from": direction,
            "to": "J0",
            "numLanes": "2",
            "speed": "13.89"
        }
    )

    ET.SubElement(
        edges,
        "edge",
        {
            "id": f"{direction}_out",
            "from": "J0",
            "to": direction,
            "numLanes": "2",
            "speed": "13.89"
        }
    )

save_xml("intersection.edg.xml", edges)


# ==========================================
# 3. CREATE ROAD CONNECTIONS
# ==========================================

connections = ET.Element("connections")

opposite = {
    "N": "S",
    "S": "N",
    "E": "W",
    "W": "E"
}

for direction, destination in opposite.items():

    for lane in range(2):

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
# 4. CREATE VEHICLE ROUTES
# ==========================================

routes = ET.Element("routes")

ET.SubElement(
    routes,
    "vType",
    {
        "id": "car",
        "vClass": "passenger",
        "accel": "2.6",
        "decel": "4.5",
        "length": "5",
        "maxSpeed": "13.89",
        "sigma": "0.5"
    }
)

traffic_demand = {
    "N": 600,
    "S": 400,
    "E": 1000,
    "W": 200
}

for direction, destination in opposite.items():

    ET.SubElement(
        routes,
        "route",
        {
            "id": f"route_{direction}",
            "edges": (
                f"{direction}_in "
                f"{destination}_out"
            )
        }
    )

for direction, demand in traffic_demand.items():

    ET.SubElement(
        routes,
        "flow",
        {
            "id": f"flow_{direction}",
            "type": "car",
            "route": f"route_{direction}",
            "begin": "0",
            "end": "3600",
            "vehsPerHour": str(demand),
            "departLane": "best"
        }
    )

save_xml("intersection.rou.xml", routes)


# ==========================================
# 5. CREATE SUMO CONFIGURATION
# ==========================================

configuration = ET.Element("configuration")

input_section = ET.SubElement(
    configuration, "input"
)

ET.SubElement(
    input_section,
    "net-file",
    {"value": "intersection.net.xml"}
)

ET.SubElement(
    input_section,
    "route-files",
    {"value": "intersection.rou.xml"}
)

time_section = ET.SubElement(
    configuration, "time"
)

ET.SubElement(
    time_section, "begin", {"value": "0"}
)

ET.SubElement(
    time_section, "end", {"value": "3600"}
)

ET.SubElement(
    time_section,
    "step-length",
    {"value": "1"}
)

processing = ET.SubElement(
    configuration, "processing"
)

ET.SubElement(
    processing,
    "time-to-teleport",
    {"value": "-1"}
)

report = ET.SubElement(
    configuration, "report"
)

ET.SubElement(
    report,
    "no-step-log",
    {"value": "true"}
)

save_xml("intersection.sumocfg", configuration)


# ==========================================
# 6. GENERATE SUMO NETWORK
# ==========================================

print("\nGenerating SUMO road network...")

netconvert = shutil.which("netconvert")

if netconvert is None:
    netconvert = (
        r"C:\Program Files (x86)"
        r"\Eclipse\Sumo\bin\netconvert.exe"
    )

if not Path(netconvert).is_file():
    raise RuntimeError("NETCONVERT not found")

command = [
    netconvert,
    "--node-files",
    str(BASE_DIR / "intersection.nod.xml"),
    "--edge-files",
    str(BASE_DIR / "intersection.edg.xml"),
    "--connection-files",
    str(BASE_DIR / "intersection.con.xml"),
    "--output-file",
    str(BASE_DIR / "intersection.net.xml"),
    "--no-turnarounds", "true",
    "--lefthand", "true"
]

subprocess.run(command, check=True)


# ==========================================
# 7. VALIDATE GENERATED FILES
# ==========================================

print("\nValidating generated XML files...")

required_files = [
    "intersection.nod.xml",
    "intersection.edg.xml",
    "intersection.con.xml",
    "intersection.rou.xml",
    "intersection.sumocfg",
    "intersection.net.xml"
]

for filename in required_files:

    path = BASE_DIR / filename

    ET.parse(path)

    print(
        f"[PASSED] {filename} "
        f"| {path.stat().st_size} bytes"
    )

print("\n" + "=" * 60)
print("INTERSECTION GENERATION COMPLETED")
print("Directions: 4")
print("Incoming lanes: 8")
print("Scheduled demand: 2200 vehicles/hour")
print("Simulation duration: 3600 seconds")
print("READY TO RUN SUMO SIMULATION")
print("=" * 60)
