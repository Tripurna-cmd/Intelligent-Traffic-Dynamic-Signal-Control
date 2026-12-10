"""
SignalX — Metrics API Routes
==============================

Endpoints
---------
  GET  /api/metrics/                   — List saved metric log files
  GET  /api/metrics/summary            — Summarise all saved logs
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

router = APIRouter()

LOG_DIR = Path(__file__).resolve().parents[4] / "evaluation" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


@router.get("/")
def list_metrics():
    """List all saved metric log files."""
    files = sorted(LOG_DIR.glob("*.json"))
    return {
        "log_directory": str(LOG_DIR),
        "file_count": len(files),
        "files": [f.name for f in files],
    }


@router.get("/summary")
def metrics_summary():
    """Return summary statistics from all saved simulation log files."""
    files = sorted(LOG_DIR.glob("*.json"))
    summaries = []
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            summaries.append(data.get("summary", {}))
        except Exception:
            pass
    return {
        "total_runs": len(summaries),
        "summaries": summaries,
    }
