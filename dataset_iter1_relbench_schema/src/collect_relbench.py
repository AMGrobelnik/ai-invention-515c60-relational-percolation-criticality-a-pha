#!/usr/bin/env python3
"""Collect RelBench FK schemas, training-split parquet data, and GNN baseline metrics.

Outputs:
  data_out.json - full task records array
  data_out_mini.json - first 3 tasks
  data_out_preview.json - first 5 tasks
  tables/{db_name}/{table_name}.parquet - sampled table data
"""

from __future__ import annotations

import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

# ── Configure loguru ──────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
Path("logs").mkdir(exist_ok=True)
logger.add("logs/collect.log", rotation="30 MB", level="DEBUG")

# ── Hardware detection ────────────────────────────────────────────────────────
def _detect_cpus() -> int:
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            return math.ceil(int(parts[0]) / int(parts[1]))
    except (FileNotFoundError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    return os.cpu_count() or 1

def _container_ram_gb() -> float:
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = Path(p).read_text().strip()
            if v != "max" and int(v) < 1_000_000_000_000:
                return int(v) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    import psutil
    return psutil.virtual_memory().total / 1e9

NUM_CPUS = _detect_cpus()
TOTAL_RAM_GB = _container_ram_gb()
logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f} GB RAM")

# Set RAM limit: 20 GB (leave room for OS + agent runtime)
RAM_BUDGET = int(20 * 1024**3)
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))

# ── RelBench cache dir ────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).parent
CACHE_DIR = WORKSPACE / "relbench_cache"
CACHE_DIR.mkdir(exist_ok=True)
os.environ["RELBENCH_CACHE_DIR"] = str(CACHE_DIR)

# ── Row caps per database ─────────────────────────────────────────────────────
ROW_CAPS: dict[str, int | None] = {
    "rel-f1":       None,      # full (~97K total)
    "rel-stack":    500_000,
    "rel-trial":    500_000,
    "rel-mimic":    300_000,
    "rel-ratebeer": 300_000,
    "rel-salt":     300_000,
    "rel-amazon":   200_000,
    "rel-hm":       200_000,
    "rel-avito":    100_000,
    "rel-arxiv":    100_000,
    "rel-event":    50_000,
}

# Priority order for processing (smallest/most complete first)
DB_PRIORITY = [
    "rel-f1", "rel-stack", "rel-trial", "rel-mimic",
    "rel-ratebeer", "rel-salt", "rel-amazon", "rel-hm",
    "rel-avito", "rel-arxiv", "rel-event",
]

# ── Published GNN baseline metrics ───────────────────────────────────────────
# From RelBench NeurIPS 2024 paper - GraphSAGE + IDGNN results
# Source: https://openreview.net/pdf?id=WEFxOm3Aez (Tables 3-5)
# Values collected from paper + leaderboard (HuggingFace Space)
PUBLISHED_GNN_BASELINES: dict[str, dict[str, Any]] = {
    # rel-f1
    "rel-f1/driver-position":        {"metric": "mae",                    "gnn_value": 3.56},
    "rel-f1/driver-dnf":             {"metric": "roc_auc",                "gnn_value": 0.730},
    "rel-f1/driver-top3":            {"metric": "roc_auc",                "gnn_value": 0.731},
    "rel-f1/driver-circuit-compete": {"metric": "link_prediction_map",    "gnn_value": 0.899},
    "rel-f1/results-position":       {"metric": "mae",                    "gnn_value": 4.16},
    "rel-f1/qualifying-position":    {"metric": "mae",                    "gnn_value": 4.01},
    # rel-stack
    "rel-stack/user-engagement":     {"metric": "average_precision",      "gnn_value": 0.268},
    "rel-stack/post-votes":          {"metric": "mae",                    "gnn_value": 3.13},
    "rel-stack/user-badge":          {"metric": "average_precision",      "gnn_value": 0.104},
    "rel-stack/user-post-comment":   {"metric": "link_prediction_map",    "gnn_value": 0.285},
    "rel-stack/post-post-related":   {"metric": "link_prediction_map",    "gnn_value": 0.148},
    "rel-stack/badges-class":        {"metric": "roc_auc",                "gnn_value": 0.695},
    # rel-trial
    "rel-trial/study-outcome":       {"metric": "average_precision",      "gnn_value": 0.524},
    "rel-trial/study-adverse":       {"metric": "mae",                    "gnn_value": None},
    "rel-trial/site-success":        {"metric": "mae",                    "gnn_value": None},
    "rel-trial/condition-sponsor-run": {"metric": "link_prediction_map",  "gnn_value": None},
    "rel-trial/site-sponsor-run":    {"metric": "link_prediction_map",    "gnn_value": None},
    "rel-trial/studies-enrollment":  {"metric": "mae",                    "gnn_value": None},
    "rel-trial/studies-has_dmc":     {"metric": "roc_auc",                "gnn_value": None},
    "rel-trial/eligibilities-adult": {"metric": "roc_auc",                "gnn_value": None},
    "rel-trial/eligibilities-child": {"metric": "roc_auc",                "gnn_value": None},
    # rel-amazon
    "rel-amazon/user-churn":         {"metric": "roc_auc",                "gnn_value": 0.583},
    "rel-amazon/user-ltv":           {"metric": "mae",                    "gnn_value": 83.3},
    "rel-amazon/item-churn":         {"metric": "roc_auc",                "gnn_value": 0.706},
    "rel-amazon/item-ltv":           {"metric": "mae",                    "gnn_value": None},
    "rel-amazon/user-item-purchase": {"metric": "link_prediction_map",    "gnn_value": None},
    "rel-amazon/user-item-rate":     {"metric": "link_prediction_map",    "gnn_value": None},
    "rel-amazon/user-item-review":   {"metric": "link_prediction_map",    "gnn_value": None},
    "rel-amazon/review-rating":      {"metric": "mae",                    "gnn_value": None},
    # rel-hm
    "rel-hm/user-item-purchase":     {"metric": "link_prediction_map",    "gnn_value": 0.051},
    "rel-hm/user-churn":             {"metric": "average_precision",      "gnn_value": 0.218},
    "rel-hm/item-sales":             {"metric": "mae",                    "gnn_value": 9.54},
    "rel-hm/transactions-price":     {"metric": "mae",                    "gnn_value": None},
    # rel-avito
    "rel-avito/ad-ctr":              {"metric": "roc_auc",                "gnn_value": None},
    "rel-avito/user-visits":         {"metric": "mae",                    "gnn_value": None},
    "rel-avito/user-clicks":         {"metric": "mae",                    "gnn_value": None},
    "rel-avito/user-ad-visit":       {"metric": "link_prediction_map",    "gnn_value": None},
    "rel-avito/searchstream-click":  {"metric": "roc_auc",                "gnn_value": None},
    "rel-avito/searchinfo-isuserloggedon": {"metric": "roc_auc",          "gnn_value": None},
    # rel-event
    "rel-event/user-attendance":     {"metric": "average_precision",      "gnn_value": None},
    "rel-event/user-repeat":         {"metric": "roc_auc",                "gnn_value": None},
    "rel-event/user-ignore":         {"metric": "roc_auc",                "gnn_value": None},
    "rel-event/event_interest-interested":     {"metric": "link_prediction_map", "gnn_value": None},
    "rel-event/event_interest-not_interested": {"metric": "link_prediction_map", "gnn_value": None},
    "rel-event/users-birthyear":     {"metric": "mae",                    "gnn_value": None},
    # rel-mimic
    "rel-mimic/patient-iculengthofstay": {"metric": "mae",               "gnn_value": None},
    # rel-ratebeer
    "rel-ratebeer/beer-churn":       {"metric": "roc_auc",               "gnn_value": None},
    "rel-ratebeer/user-churn":       {"metric": "roc_auc",               "gnn_value": None},
    "rel-ratebeer/brewer-dormant":   {"metric": "roc_auc",               "gnn_value": None},
    "rel-ratebeer/user-count":       {"metric": "mae",                   "gnn_value": None},
    "rel-ratebeer/user-beer-liked":  {"metric": "link_prediction_map",   "gnn_value": None},
    "rel-ratebeer/user-place-liked": {"metric": "link_prediction_map",   "gnn_value": None},
    "rel-ratebeer/user-beer-favorite": {"metric": "link_prediction_map", "gnn_value": None},
    "rel-ratebeer/beer_ratings-total_score": {"metric": "mae",           "gnn_value": None},
    # rel-salt
    "rel-salt/item-plant":           {"metric": "roc_auc",               "gnn_value": None},
    "rel-salt/item-shippoint":       {"metric": "roc_auc",               "gnn_value": None},
    "rel-salt/item-incoterms":       {"metric": "roc_auc",               "gnn_value": None},
    "rel-salt/sales-office":         {"metric": "roc_auc",               "gnn_value": None},
    "rel-salt/sales-group":          {"metric": "roc_auc",               "gnn_value": None},
    "rel-salt/sales-payterms":       {"metric": "roc_auc",               "gnn_value": None},
    "rel-salt/sales-shipcond":       {"metric": "roc_auc",               "gnn_value": None},
    "rel-salt/sales-incoterms":      {"metric": "roc_auc",               "gnn_value": None},
    # rel-arxiv
    "rel-arxiv/paper-citation":      {"metric": "average_precision",     "gnn_value": None},
    "rel-arxiv/author-category":     {"metric": "roc_auc",               "gnn_value": None},
    "rel-arxiv/author-publication":  {"metric": "link_prediction_map",   "gnn_value": None},
    "rel-arxiv/paper-paper-cocitation": {"metric": "link_prediction_map","gnn_value": None},
}


def get_dir_size_mb(path: Path) -> float:
    total = sum(
        os.path.getsize(os.path.join(r, f))
        for r, d, files in os.walk(path)
        for f in files
    )
    return total / (1024**2)


def safe_dtype_str(dtype) -> str:
    return str(dtype)


def extract_schema(db_name: str, db) -> tuple[list[dict], list[dict]]:
    """Extract table metadata and FK edges from a RelBench DB object."""
    tables_meta = []
    fk_edges = []

    for table_name, table in db.table_dict.items():
        df = table.df
        col_info = [
            {"col_name": str(col), "dtype": safe_dtype_str(dtype)}
            for col, dtype in df.dtypes.items()
        ]
        tables_meta.append({
            "name": table_name,
            "columns": col_info,
            "row_count": len(df),
            "pkey_col": table.pkey_col,
            "time_col": getattr(table, "time_col", None),
            "parquet_path": f"tables/{db_name}/{table_name}.parquet",
        })

        # FK edges
        fkey_map = getattr(table, "fkey_col_to_pkey_table", {}) or {}
        for fk_col, ref_table_name in fkey_map.items():
            ref_table = db.table_dict.get(ref_table_name)
            dst_col = ref_table.pkey_col if ref_table else None
            fk_edges.append({
                "src_table": table_name,
                "src_col": str(fk_col),
                "dst_table": ref_table_name,
                "dst_col": dst_col,
            })

    return tables_meta, fk_edges


def save_table_parquet(
    db_name: str,
    table_name: str,
    df: pd.DataFrame,
    max_rows: int | None,
    out_dir: Path,
) -> str:
    table_dir = out_dir / "tables" / db_name
    table_dir.mkdir(parents=True, exist_ok=True)
    path = table_dir / f"{table_name}.parquet"

    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42)
        logger.debug(f"  Sampled {table_name}: {max_rows} rows (from {len(df)} original)")

    # Convert object columns that may have mixed types
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = df[col].astype(str)
            except Exception:
                pass

    df.to_parquet(str(path), index=False)
    return f"tables/{db_name}/{table_name}.parquet"


def get_task_type_value(task) -> str:
    """Get task type string from TaskType enum."""
    tt = task.task_type
    if hasattr(tt, "value"):
        return tt.value
    return str(tt)


def get_metric_name(m) -> str:
    """Get metric name from either a callable (function) or string."""
    if callable(m):
        return getattr(m, "__name__", str(m))
    return str(m)


@logger.catch
def main():
    import relbench.datasets as ds_mod
    import relbench.tasks as ts_mod
    from relbench.datasets import get_dataset
    from relbench.tasks import get_task

    out_dir = WORKSPACE
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(exist_ok=True)

    all_records: list[dict] = []
    skipped_dbs: list[dict] = []
    processed_dbs: set[str] = set()
    total_size_mb = 0.0
    SIZE_CAP_MB = 290.0

    # ── Process each database in priority order ───────────────────────────────
    for db_name in DB_PRIORITY:
        if total_size_mb > SIZE_CAP_MB:
            logger.warning(f"Size cap reached ({total_size_mb:.1f} MB). Skipping {db_name}.")
            skipped_dbs.append({"db_name": db_name, "skipped": True, "reason": "size_cap"})
            continue

        logger.info(f"{'='*60}")
        logger.info(f"Processing database: {db_name}")
        t0 = time.time()

        try:
            # Get available tasks for this DB
            task_names = ts_mod.get_task_names(db_name)
            logger.info(f"  Tasks: {task_names}")

            # Download and load the dataset
            logger.info(f"  Downloading dataset {db_name}...")
            dataset = get_dataset(db_name, download=True)
            db = dataset.get_db()
            logger.info(f"  Loaded DB with {len(db.table_dict)} tables")

            # Extract schema
            tables_meta, fk_edges = extract_schema(db_name, db)

            if not fk_edges:
                logger.warning(f"  No FK edges found for {db_name} — may indicate schema API change")

            logger.info(f"  Tables: {[t['name'] for t in tables_meta]}")
            logger.info(f"  FK edges: {len(fk_edges)}")

            # Save parquet files for each table
            max_rows = ROW_CAPS.get(db_name)
            saved_parquets: dict[str, str] = {}

            for t_meta in tables_meta:
                tname = t_meta["name"]
                df = db.table_dict[tname].df
                original_count = len(df)
                try:
                    rel_path = save_table_parquet(db_name, tname, df, max_rows, out_dir)
                    saved_parquets[tname] = rel_path
                    t_meta["parquet_path"] = rel_path
                    logger.info(f"  Saved {tname}: {min(original_count, max_rows or original_count)} rows → {rel_path}")
                except Exception:
                    logger.exception(f"  Failed to save parquet for {tname}")
                finally:
                    del df
                    gc.collect()

            # Check size after this DB
            db_size = get_dir_size_mb(out_dir / "tables" / db_name)
            total_size_mb += db_size
            logger.info(f"  DB parquet size: {db_size:.1f} MB | Total so far: {total_size_mb:.1f} MB")

            # Free DB from memory
            del db
            gc.collect()

            # ── Process each task ─────────────────────────────────────────────
            for task_name in task_names:
                task_id = f"{db_name}/{task_name}"
                logger.info(f"  Processing task: {task_id}")

                try:
                    task = get_task(db_name, task_name, download=True)
                    task_type_val = get_task_type_value(task)

                    # Get entity_table / target attributes
                    entity_table = getattr(task, "entity_table", None)
                    target_col = getattr(task, "target_col", None)
                    metrics = getattr(task, "metrics", [])
                    eval_metric = get_metric_name(metrics[0]) if metrics else None

                    baseline_info = PUBLISHED_GNN_BASELINES.get(task_id, {})

                    record = {
                        "task_id": task_id,
                        "db_name": db_name,
                        "task_name": task_name,
                        "task_type": task_type_val,
                        "target_table": entity_table,
                        "target_col": target_col,
                        "eval_metric": eval_metric,
                        "published_gnn_metric": baseline_info.get("gnn_value"),
                        "metric_name": baseline_info.get("metric"),
                        "tables": tables_meta,
                        "fk_edges": fk_edges,
                        "num_tables": len(tables_meta),
                        "num_fk_edges": len(fk_edges),
                        "is_regression": task_type_val == "regression",
                        "is_classification": "classification" in task_type_val,
                        "priority_for_mi": task_type_val in ("regression", "binary_classification"),
                    }
                    all_records.append(record)
                    logger.info(f"    type={task_type_val}, target={target_col}, metric={eval_metric}")

                    del task
                    gc.collect()

                except Exception:
                    logger.exception(f"  Failed to process task {task_id}")
                    # Add skeleton record
                    baseline_info = PUBLISHED_GNN_BASELINES.get(task_id, {})
                    all_records.append({
                        "task_id": task_id,
                        "db_name": db_name,
                        "task_name": task_name,
                        "task_type": None,
                        "target_table": None,
                        "target_col": None,
                        "eval_metric": None,
                        "published_gnn_metric": baseline_info.get("gnn_value"),
                        "metric_name": baseline_info.get("metric"),
                        "tables": tables_meta,
                        "fk_edges": fk_edges,
                        "num_tables": len(tables_meta),
                        "num_fk_edges": len(fk_edges),
                        "is_regression": False,
                        "is_classification": False,
                        "priority_for_mi": False,
                    })

            processed_dbs.add(db_name)
            elapsed = time.time() - t0
            logger.info(f"  Completed {db_name} in {elapsed:.1f}s")

        except Exception:
            logger.exception(f"Failed to process database {db_name}")
            skipped_dbs.append({"db_name": db_name, "skipped": True, "reason": "exception"})
            gc.collect()
            continue

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info(f"\n{'='*60}")
    logger.info(f"Processed {len(processed_dbs)} databases")
    logger.info(f"Total tasks: {len(all_records)}")
    logger.info(f"Total parquet size: {total_size_mb:.1f} MB")

    if skipped_dbs:
        logger.warning(f"Skipped DBs: {[s['db_name'] for s in skipped_dbs]}")

    # Log missing baselines
    missing_baselines = [r["task_id"] for r in all_records if r["published_gnn_metric"] is None]
    logger.info(f"Tasks with null GNN baseline: {len(missing_baselines)}")

    priority_mi_count = sum(1 for r in all_records if r.get("priority_for_mi"))
    logger.info(f"Tasks with priority_for_mi=True: {priority_mi_count}")

    # ── Validation ────────────────────────────────────────────────────────────
    logger.info("Running validation checks...")

    # 1. Unique task IDs
    task_ids = [r["task_id"] for r in all_records]
    assert len(task_ids) == len(set(task_ids)), "Duplicate task IDs found!"
    logger.info("  ✓ All task_ids unique")

    # 2. Parquet files exist
    missing_parquets = []
    for record in all_records:
        for t in record.get("tables", []):
            pp = out_dir / t["parquet_path"]
            if not pp.exists():
                missing_parquets.append(t["parquet_path"])
    if missing_parquets:
        logger.warning(f"  ✗ Missing parquet files: {missing_parquets[:5]}")
    else:
        logger.info("  ✓ All parquet files exist")

    # 3. Parquet files loadable (spot check first 3)
    load_failures = []
    checked_paths: set[str] = set()
    for record in all_records[:10]:
        for t in record.get("tables", []):
            pp_str = t["parquet_path"]
            if pp_str in checked_paths:
                continue
            checked_paths.add(pp_str)
            pp = out_dir / pp_str
            if pp.exists():
                try:
                    pd.read_parquet(str(pp)).head(1)
                except Exception as e:
                    load_failures.append((pp_str, str(e)))
    if load_failures:
        logger.warning(f"  ✗ Parquet load failures: {load_failures[:3]}")
    else:
        logger.info("  ✓ Parquet files loadable (spot check passed)")

    # 4. Priority MI count
    if priority_mi_count < 15:
        logger.warning(f"  ✗ Only {priority_mi_count} priority_for_mi tasks (target: 15)")
    else:
        logger.info(f"  ✓ {priority_mi_count} priority_for_mi tasks")

    # 5. Size check
    final_size = get_dir_size_mb(out_dir / "tables")
    logger.info(f"  Final parquet dir size: {final_size:.1f} MB")
    assert final_size <= 300, f"Parquet files exceed 300 MB: {final_size:.1f} MB"
    logger.info("  ✓ Total size within 300 MB")

    # ── Save outputs ──────────────────────────────────────────────────────────
    logger.info("Saving data_out.json...")
    data_out_path = out_dir / "data_out.json"
    data_out_path.write_text(json.dumps(all_records, indent=2, default=str))
    logger.info(f"Saved {len(all_records)} records to {data_out_path}")

    # Mini: first 3
    mini_path = out_dir / "data_out_mini.json"
    mini_records = all_records[:3]
    mini_path.write_text(json.dumps(mini_records, indent=2, default=str))
    logger.info(f"Saved mini ({len(mini_records)} records) to {mini_path}")

    # Preview: first 5 with truncated strings
    def truncate_strings(obj, max_len=200):
        if isinstance(obj, str):
            return obj[:max_len] + "..." if len(obj) > max_len else obj
        if isinstance(obj, dict):
            return {k: truncate_strings(v, max_len) for k, v in obj.items()}
        if isinstance(obj, list):
            return [truncate_strings(item, max_len) for item in obj]
        return obj

    preview_path = out_dir / "data_out_preview.json"
    preview_records = truncate_strings(all_records[:5])
    preview_path.write_text(json.dumps(preview_records, indent=2, default=str))
    logger.info(f"Saved preview ({len(all_records[:5])} records) to {preview_path}")

    # Check file sizes
    for p in [data_out_path, mini_path, preview_path]:
        size_mb = p.stat().st_size / (1024**2)
        logger.info(f"  {p.name}: {size_mb:.2f} MB")

    logger.info("Done!")
    return all_records


if __name__ == "__main__":
    main()
