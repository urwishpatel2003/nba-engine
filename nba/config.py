"""
nba/config.py  —  paths and environment
=======================================
Everything on disk lives under DATA_DIR (default <repo>/data). On Railway a Volume is
mounted there; `app/seed.py` copies the build-time `data_seed/` into it on first boot.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))
RAW = DATA / "raw"            # games / players / lines parquet (history)
PROC = DATA / "processed"     # built features, model, boards, ledger

for _d in (RAW, PROC):
    _d.mkdir(parents=True, exist_ok=True)

ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "")
TZ = "America/New_York"       # NBA dates are Eastern
