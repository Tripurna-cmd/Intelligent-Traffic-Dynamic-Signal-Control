
import os
import shutil
import subprocess
from pathlib import Path
from importlib.metadata import version

import traci
import sumolib
import gymnasium
import stable_baselines3
import torch

print("=" * 60)
print("INTELLIGENT TRAFFIC CONTROL SYSTEM")
print("SUMO AND REINFORCEMENT LEARNING TEST")
print("=" * 60)

sumo_home = os.environ.get("SUMO_HOME")

print("\nSUMO_HOME:", sumo_home)

if not sumo_home or not Path(sumo_home).is_dir():
    raise RuntimeError("Invalid SUMO_HOME")

print("\nChecking SUMO tools...")

tools = [
    "sumo",
    "sumo-gui",
    "netedit",
    "netconvert"
]

for tool in tools:
    executable = shutil.which(tool)

    if executable is None:
        raise RuntimeError(f"{tool} not found")

    print(f"[PASSED] {tool}: {executable}")

print("\nSUMO Version:")

subprocess.run(
    ["sumo", "--version"],
    check=True
)

print("\nPython Libraries:")

print("TraCI:", version("traci"))
print("Sumolib:", version("sumolib"))
print("Gymnasium:", gymnasium.__version__)
print("Stable-Baselines3:", stable_baselines3.__version__)
print("PyTorch:", torch.__version__)

print("\nProcessing Device:",
      "CUDA" if torch.cuda.is_available() else "CPU")

print("\n" + "=" * 60)
print("ALL SUMO ENVIRONMENT CHECKS PASSED")
print("READY TO BUILD TRAFFIC SIMULATION")
print("=" * 60)
