"""Shared paths for the hosted Cool Weather service.

The engine scripts read and write ROOT/data and ROOT/backtest/data. On the
server those are symlinks into /var/lib/coolweather, so generated data never
lands in the git checkout.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("COOLWEATHER_DATA", ROOT / "data"))
STATE_DIR = Path(os.environ.get("COOLWEATHER_STATE", ROOT / "data"))
CACHE_DIR = ROOT / "backtest" / "cache"
STATUS_PATH = STATE_DIR / "scheduler_status.json"
