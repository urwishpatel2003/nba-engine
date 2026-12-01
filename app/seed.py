"""
app/seed.py — run before gunicorn. A Railway Volume mounted on /app/data starts EMPTY and
shadows the image's data/; copy the build-time data_seed/ into it on first boot (never
overwrites files the volume already has).
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED, DATA = ROOT / "data_seed", ROOT / "data"

if SEED.exists():
    for src in SEED.rglob("*"):
        if src.is_file():
            dst = DATA / src.relative_to(SEED)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                print("seeded", dst.relative_to(ROOT))
