#!/usr/bin/env python3
"""
SignalX — Network Builder
=========================
Generates the SUMO network file (four_arm.net.xml) from the node and edge
XML source files using netconvert.

This script is the FIRST thing to run after SUMO is installed.

Usage:
    python build_network.py

Requirements:
    - SUMO installed with SUMO_HOME environment variable set
    - netconvert.exe must be on the system PATH or in %SUMO_HOME%\\bin

Outputs:
    data/scenarios/intersection/network/four_arm.net.xml
"""

import subprocess
import sys
import os
from pathlib import Path


# ---------------------------------------------------------------------------
# Path constants (resolved relative to this script)
# ---------------------------------------------------------------------------
SCRIPT_DIR   = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent  # SignalX/

NETWORK_DIR  = PROJECT_ROOT / "data" / "scenarios" / "intersection" / "network"
NODE_FILE    = NETWORK_DIR / "four_arm.nod.xml"
EDGE_FILE    = NETWORK_DIR / "four_arm.edg.xml"
TLL_FILE     = NETWORK_DIR / "four_arm.tll.xml"
OUTPUT_NET   = NETWORK_DIR / "four_arm.net.xml"


def find_netconvert() -> str:
    """Return the path to netconvert, checking SUMO_HOME and PATH."""
    # Check SUMO_HOME first
    sumo_home = os.environ.get("SUMO_HOME", "")
    if sumo_home:
        candidate = Path(sumo_home) / "bin" / "netconvert.exe"
        if candidate.exists():
            return str(candidate)
        candidate_no_ext = Path(sumo_home) / "bin" / "netconvert"
        if candidate_no_ext.exists():
            return str(candidate_no_ext)

    # Fall back to PATH
    import shutil
    nc = shutil.which("netconvert")
    if nc:
        return nc

    raise FileNotFoundError(
        "netconvert not found.\n"
        "Please:\n"
        "  1. Install SUMO from https://sumo.dlr.de/docs/Downloads.php\n"
        "  2. Set the SUMO_HOME environment variable to your SUMO installation directory\n"
        "  3. Add %SUMO_HOME%\\bin to your system PATH\n"
        "  4. Restart your terminal and run this script again."
    )


def build_network() -> None:
    """Call netconvert to generate the SUMO network file."""
    print("[SignalX] Building SUMO network...")

    netconvert = find_netconvert()
    print(f"[SignalX] Using netconvert: {netconvert}")

    # Verify source files exist
    for f in [NODE_FILE, EDGE_FILE, TLL_FILE]:
        if not f.exists():
            raise FileNotFoundError(f"Required input file not found: {f}")

    cmd = [
        netconvert,
        "--node-files",         str(NODE_FILE),
        "--edge-files",         str(EDGE_FILE),
        "--tllogic-files",      str(TLL_FILE),
        "--output-file",        str(OUTPUT_NET),
        "--no-turnarounds",     "true",
        "--junctions.corner-detail", "5",
        "--geometry.remove",    "true",
        "--roundabouts.guess",  "false",
        "--offset.disable-normalization", "true",
        "--verbose",
    ]

    print(f"[SignalX] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)

    if result.returncode != 0:
        print(f"\n[ERROR] netconvert exited with code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)

    if OUTPUT_NET.exists():
        size_kb = OUTPUT_NET.stat().st_size / 1024
        print(f"\n[SUCCESS] Network file generated: {OUTPUT_NET}")
        print(f"          File size: {size_kb:.1f} KB")
    else:
        print("\n[ERROR] Network file was not created.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    build_network()
