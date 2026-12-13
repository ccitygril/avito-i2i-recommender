import os
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DATA = Path(os.environ.get("AVITO_DATA", ROOT / "public_dataset"))

SEED = 42
THREADS = min(4, os.cpu_count() or 2)
HOUR = 3_600_000_000
DAY = 24 * HOUR
GROUP = ["microcat_id", "region_id"]
PAIR = ["user_id", "item_id"]
KEYS = ["request_id", "item_id"]
T = pl.col("event_time_offset_us")
DAYS = list(range(-288, 0, 24))

REPORT = [-72, -48, -24]
history = pl.scan_parquet(DATA / "history.parquet")
catalog = pl.scan_parquet(DATA / "catalog.parquet")
