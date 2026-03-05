#!/usr/bin/env python3
"""Mini test: just rel-f1 to validate the pipeline works."""

import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

from loguru import logger

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
Path("logs").mkdir(exist_ok=True)
logger.add("logs/test_mini.log", rotation="30 MB", level="DEBUG")

WORKSPACE = Path(__file__).parent
CACHE_DIR = WORKSPACE / "relbench_cache"
CACHE_DIR.mkdir(exist_ok=True)
os.environ["RELBENCH_CACHE_DIR"] = str(CACHE_DIR)

# Set RAM limit
resource.setrlimit(resource.RLIMIT_AS, (20 * 1024**3 * 3, 20 * 1024**3 * 3))

@logger.catch
def main():
    import relbench.datasets as ds_mod
    import relbench.tasks as ts_mod
    from relbench.datasets import get_dataset
    from relbench.tasks import get_task

    logger.info("Testing rel-f1 dataset download and schema extraction...")
    t0 = time.time()

    dataset = get_dataset("rel-f1", download=True)
    logger.info(f"Got dataset: {dataset}")

    db = dataset.get_db()
    logger.info(f"Tables: {list(db.table_dict.keys())}")

    for tname, table in db.table_dict.items():
        df = table.df
        fkeys = getattr(table, "fkey_col_to_pkey_table", {})
        pkey = table.pkey_col
        time_col = getattr(table, "time_col", None)
        logger.info(f"  {tname}: {len(df)} rows, pkey={pkey}, time_col={time_col}, fkeys={dict(fkeys)}, dtypes={dict(df.dtypes)}")

    # Test task loading
    task = get_task("rel-f1", "driver-position", download=True)
    logger.info(f"Task type: {task.task_type}")
    logger.info(f"Entity table: {getattr(task, 'entity_table', None)}")
    logger.info(f"Target col: {getattr(task, 'target_col', None)}")
    logger.info(f"Metrics: {getattr(task, 'metrics', None)}")

    elapsed = time.time() - t0
    logger.info(f"Mini test passed in {elapsed:.1f}s")

if __name__ == "__main__":
    main()
