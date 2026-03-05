#!/usr/bin/env python3
"""Collect RelBench FK schemas, training-split parquet data, and GNN baseline metrics.

v2: Per-table file-size cap (15MB), size-aware sampling, global 285MB budget.
Resaves oversized rel-stack tables with lower row counts.
Processes remaining databases sequentially.

Usage: python collect_v2.py [--only-db DB_NAME] [--skip-parquet]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

from loguru import logger

# ── Setup ─────────────────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).parent
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(str(WORKSPACE / "logs/collect_v2.log"), rotation="50 MB", level="DEBUG")

CACHE_DIR = WORKSPACE / "relbench_cache"
CACHE_DIR.mkdir(exist_ok=True)
os.environ["RELBENCH_CACHE_DIR"] = str(CACHE_DIR)

# ── Budget ────────────────────────────────────────────────────────────────────
GLOBAL_BUDGET_MB = 285.0        # total parquet budget
PER_TABLE_MAX_MB = 15.0         # max per table parquet file
MIN_ROWS = 500                  # always keep at least this many rows

# ── Priority DB list ──────────────────────────────────────────────────────────
DB_PRIORITY = [
    "rel-f1",        # already done (0.9 MB)
    "rel-stack",     # needs resaving (fix oversized files)
    "rel-trial",
    "rel-mimic",
    "rel-ratebeer",
    "rel-salt",
    "rel-amazon",
    "rel-hm",
    "rel-avito",
    "rel-arxiv",
    "rel-event",     # last priority
]

# ── Published GNN baseline metrics ───────────────────────────────────────────
# From RelBench v1 NeurIPS 2024 paper + v2 paper (arXiv 2602.12606)
# GraphSAGE / IDGNN best test scores. Metric names match paper tables.
# v2 Autocomplete GNN values from Table 2 of arXiv:2602.12606v1:
PUBLISHED_GNN_BASELINES: dict[str, dict] = {
    # rel-f1 ─────────────────────────────────────────────────────────────────
    "rel-f1/driver-position":         {"metric": "mae",                 "gnn_value": None},
    "rel-f1/driver-dnf":              {"metric": "roc_auc",             "gnn_value": None},
    "rel-f1/driver-top3":             {"metric": "roc_auc",             "gnn_value": None},
    "rel-f1/driver-circuit-compete":  {"metric": "link_prediction_map", "gnn_value": 76.18},
    "rel-f1/results-position":        {"metric": "mae",                 "gnn_value": None},
    "rel-f1/qualifying-position":     {"metric": "mae",                 "gnn_value": None},
    # rel-stack ───────────────────────────────────────────────────────────────
    "rel-stack/user-engagement":      {"metric": "average_precision",   "gnn_value": None},
    "rel-stack/post-votes":           {"metric": "mae",                 "gnn_value": None},
    "rel-stack/user-badge":           {"metric": "average_precision",   "gnn_value": None},
    "rel-stack/user-post-comment":    {"metric": "link_prediction_map", "gnn_value": None},
    "rel-stack/post-post-related":    {"metric": "link_prediction_map", "gnn_value": None},
    "rel-stack/badges-class":         {"metric": "roc_auc",             "gnn_value": 82.83},
    # rel-trial ───────────────────────────────────────────────────────────────
    "rel-trial/study-outcome":        {"metric": "average_precision",   "gnn_value": None},
    "rel-trial/study-adverse":        {"metric": "mae",                 "gnn_value": None},
    "rel-trial/site-success":         {"metric": "mae",                 "gnn_value": None},
    "rel-trial/condition-sponsor-run":{"metric": "link_prediction_map", "gnn_value": None},
    "rel-trial/site-sponsor-run":     {"metric": "link_prediction_map", "gnn_value": None},
    "rel-trial/studies-enrollment":   {"metric": "mae",                 "gnn_value": None},
    "rel-trial/studies-has_dmc":      {"metric": "roc_auc",             "gnn_value": 75.72},
    "rel-trial/eligibilities-adult":  {"metric": "roc_auc",             "gnn_value": 93.73},
    "rel-trial/eligibilities-child":  {"metric": "roc_auc",             "gnn_value": 87.25},
    # rel-amazon ──────────────────────────────────────────────────────────────
    "rel-amazon/user-churn":          {"metric": "roc_auc",             "gnn_value": None},
    "rel-amazon/user-ltv":            {"metric": "mae",                 "gnn_value": None},
    "rel-amazon/item-churn":          {"metric": "roc_auc",             "gnn_value": None},
    "rel-amazon/item-ltv":            {"metric": "mae",                 "gnn_value": None},
    "rel-amazon/user-item-purchase":  {"metric": "link_prediction_map", "gnn_value": None},
    "rel-amazon/user-item-rate":      {"metric": "link_prediction_map", "gnn_value": None},
    "rel-amazon/user-item-review":    {"metric": "link_prediction_map", "gnn_value": None},
    "rel-amazon/review-rating":       {"metric": "mae",                 "gnn_value": None},
    # rel-hm ──────────────────────────────────────────────────────────────────
    "rel-hm/user-item-purchase":      {"metric": "link_prediction_map", "gnn_value": None},
    "rel-hm/user-churn":              {"metric": "average_precision",   "gnn_value": None},
    "rel-hm/item-sales":              {"metric": "mae",                 "gnn_value": None},
    "rel-hm/transactions-price":      {"metric": "mae",                 "gnn_value": None},
    # rel-avito ───────────────────────────────────────────────────────────────
    "rel-avito/ad-ctr":               {"metric": "roc_auc",             "gnn_value": None},
    "rel-avito/user-visits":          {"metric": "mae",                 "gnn_value": None},
    "rel-avito/user-clicks":          {"metric": "mae",                 "gnn_value": None},
    "rel-avito/user-ad-visit":        {"metric": "link_prediction_map", "gnn_value": None},
    "rel-avito/searchstream-click":   {"metric": "roc_auc",             "gnn_value": 55.92},
    "rel-avito/searchinfo-isuserloggedon": {"metric": "roc_auc",        "gnn_value": 73.00},
    # rel-event ───────────────────────────────────────────────────────────────
    "rel-event/user-attendance":      {"metric": "average_precision",   "gnn_value": None},
    "rel-event/user-repeat":          {"metric": "roc_auc",             "gnn_value": None},
    "rel-event/user-ignore":          {"metric": "roc_auc",             "gnn_value": None},
    "rel-event/event_interest-interested":     {"metric": "roc_auc",    "gnn_value": 47.64},
    "rel-event/event_interest-not_interested": {"metric": "roc_auc",    "gnn_value": 60.40},
    "rel-event/users-birthyear":      {"metric": "mae",                 "gnn_value": None},
    # rel-mimic ───────────────────────────────────────────────────────────────
    "rel-mimic/patient-iculengthofstay": {"metric": "roc_auc",          "gnn_value": 55.01},
    # rel-ratebeer ────────────────────────────────────────────────────────────
    "rel-ratebeer/beer-churn":        {"metric": "roc_auc",             "gnn_value": 78.67},
    "rel-ratebeer/user-churn":        {"metric": "roc_auc",             "gnn_value": 94.27},
    "rel-ratebeer/brewer-dormant":    {"metric": "roc_auc",             "gnn_value": 80.51},
    "rel-ratebeer/user-count":        {"metric": "mae",                 "gnn_value": None},
    "rel-ratebeer/user-beer-liked":   {"metric": "link_prediction_map", "gnn_value": 1.46},
    "rel-ratebeer/user-place-liked":  {"metric": "link_prediction_map", "gnn_value": 1.85},
    "rel-ratebeer/user-beer-favorite":{"metric": "link_prediction_map", "gnn_value": 1.89},
    "rel-ratebeer/beer_ratings-total_score": {"metric": "mae",          "gnn_value": None},
    # rel-salt ────────────────────────────────────────────────────────────────
    "rel-salt/item-plant":            {"metric": "roc_auc",             "gnn_value": 99.46},
    "rel-salt/item-shippoint":        {"metric": "roc_auc",             "gnn_value": 98.39},
    "rel-salt/item-incoterms":        {"metric": "roc_auc",             "gnn_value": 69.36},
    "rel-salt/sales-office":          {"metric": "roc_auc",             "gnn_value": 99.88},
    "rel-salt/sales-group":           {"metric": "roc_auc",             "gnn_value": 15.76},
    "rel-salt/sales-payterms":        {"metric": "roc_auc",             "gnn_value": 37.47},
    "rel-salt/sales-shipcond":        {"metric": "roc_auc",             "gnn_value": 56.85},
    "rel-salt/sales-incoterms":       {"metric": "roc_auc",             "gnn_value": 62.23},
    # rel-arxiv ───────────────────────────────────────────────────────────────
    "rel-arxiv/paper-citation":       {"metric": "roc_auc",             "gnn_value": 82.50},
    "rel-arxiv/author-category":      {"metric": "roc_auc",             "gnn_value": 50.74},
    "rel-arxiv/author-publication":   {"metric": "link_prediction_map", "gnn_value": None},
    "rel-arxiv/paper-paper-cocitation":{"metric": "link_prediction_map","gnn_value": 35.39},
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(
        os.path.getsize(os.path.join(r, f))
        for r, d, files in os.walk(str(path))
        for f in files
    ) / (1024 ** 2)


def save_table_parquet_size_aware(
    db_name: str,
    table_name: str,
    df,
    remaining_budget_mb: float,
    out_dir: Path,
) -> tuple[str, float]:
    """Save parquet with dual constraint: per-table 15MB cap + remaining budget.

    Returns: (relative_path, actual_size_mb)
    """
    import pandas as pd

    table_dir = out_dir / "tables" / db_name
    table_dir.mkdir(parents=True, exist_ok=True)
    path = table_dir / f"{table_name}.parquet"

    # Determine target file size = min(PER_TABLE_MAX_MB, remaining_budget_mb * 0.8)
    target_mb = min(PER_TABLE_MAX_MB, max(0.5, remaining_budget_mb * 0.8))

    n = len(df)
    if n == 0:
        df.to_parquet(str(path), index=False)
        return f"tables/{db_name}/{table_name}.parquet", 0.0

    # Step 1: probe with 1000 rows to estimate bytes/row in parquet
    probe_n = min(1000, n)
    probe_df = df.sample(n=probe_n, random_state=42) if n > probe_n else df.copy()
    probe_path = path.with_suffix(".probe.parquet")
    _safe_to_parquet(probe_df, str(probe_path))
    probe_size_mb = probe_path.stat().st_size / (1024 ** 2)
    probe_path.unlink()

    bytes_per_row = probe_size_mb / probe_n
    max_rows_by_size = int(target_mb / bytes_per_row) if bytes_per_row > 0 else n
    max_rows_by_size = max(max_rows_by_size, MIN_ROWS)

    # Step 2: sample if needed
    if n > max_rows_by_size:
        df = df.sample(n=max_rows_by_size, random_state=42)
        logger.debug(f"    Size-aware sample {table_name}: {n} → {max_rows_by_size} rows (target {target_mb:.1f}MB)")

    _safe_to_parquet(df, str(path))
    actual_mb = path.stat().st_size / (1024 ** 2)
    return f"tables/{db_name}/{table_name}.parquet", actual_mb


def _safe_to_parquet(df, path: str):
    """Convert object columns to str and save as parquet."""
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = df[col].astype(str)
            except Exception:
                pass
    df.to_parquet(path, index=False)


def extract_schema(db_name: str, db) -> tuple[list[dict], list[dict]]:
    tables_meta = []
    fk_edges = []
    for table_name, table in db.table_dict.items():
        df = table.df
        col_info = [
            {"col_name": str(col), "dtype": str(dtype)}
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


def get_task_type_value(task) -> str:
    tt = task.task_type
    return tt.value if hasattr(tt, "value") else str(tt)


def get_metric_name(m) -> str:
    if callable(m):
        return getattr(m, "__name__", str(m))
    return str(m)


# ── Main ──────────────────────────────────────────────────────────────────────

@logger.catch
def main(only_db: str | None = None, skip_parquet: bool = False):
    import relbench.datasets as ds_mod
    import relbench.tasks as ts_mod
    from relbench.datasets import get_dataset
    from relbench.tasks import get_task

    out_dir = WORKSPACE

    # Load existing data_out.json if present (for resume)
    data_out_path = out_dir / "data_out.json"
    if data_out_path.exists():
        all_records: list[dict] = json.loads(data_out_path.read_text())
        processed_dbs = {r["db_name"] for r in all_records}
        logger.info(f"Resuming from existing data_out.json: {len(all_records)} records, "
                    f"processed DBs: {processed_dbs}")
    else:
        all_records = []
        processed_dbs: set[str] = set()

    skipped_dbs: list[dict] = []
    total_size_mb = get_dir_size_mb(out_dir / "tables")
    logger.info(f"Current parquet dir size: {total_size_mb:.1f} MB / {GLOBAL_BUDGET_MB} MB budget")

    # Determine which DBs to process
    dbs_to_process = DB_PRIORITY if only_db is None else [only_db]

    for db_name in dbs_to_process:
        # Skip already-complete (unless re-fix needed)
        if db_name in processed_dbs and db_name != "rel-stack":
            logger.info(f"Skipping {db_name} (already processed)")
            continue

        remaining_budget = GLOBAL_BUDGET_MB - total_size_mb
        if remaining_budget < 2.0 and not skip_parquet:
            logger.warning(f"Budget exhausted ({total_size_mb:.1f} MB). Skipping {db_name}.")
            skipped_dbs.append({"db_name": db_name, "skipped": True, "reason": "size_cap"})
            continue

        logger.info(f"{'='*60}")
        logger.info(f"Processing: {db_name}  (budget remaining: {remaining_budget:.1f} MB)")
        t0 = time.time()

        try:
            task_names = ts_mod.get_task_names(db_name)
            logger.info(f"  Tasks: {task_names}")

            dataset = get_dataset(db_name, download=True)
            db = dataset.get_db()
            logger.info(f"  Tables: {list(db.table_dict.keys())}")

            tables_meta, fk_edges = extract_schema(db_name, db)

            if not fk_edges:
                logger.warning(f"  No FK edges found for {db_name}")

            # Save parquet files
            if not skip_parquet:
                db_size_before = get_dir_size_mb(out_dir / "tables" / db_name)
                # If rel-stack: delete old oversized files and re-save
                if db_name == "rel-stack":
                    for pf in (out_dir / "tables" / db_name).glob("*.parquet"):
                        pf_mb = pf.stat().st_size / (1024**2)
                        if pf_mb > PER_TABLE_MAX_MB * 1.1:
                            logger.info(f"  Deleting oversized {pf.name} ({pf_mb:.1f} MB)")
                            pf.unlink()

                remaining_budget = GLOBAL_BUDGET_MB - get_dir_size_mb(out_dir / "tables")

                for t_meta in tables_meta:
                    tname = t_meta["name"]
                    tpath = out_dir / "tables" / db_name / f"{tname}.parquet"

                    # Skip if already saved and within size limit
                    if tpath.exists() and tpath.stat().st_size / (1024**2) <= PER_TABLE_MAX_MB * 1.1:
                        size_mb = tpath.stat().st_size / (1024**2)
                        logger.info(f"  Keeping existing {tname}: {size_mb:.1f} MB")
                        total_size_mb += 0  # already counted
                        t_meta["parquet_path"] = f"tables/{db_name}/{tname}.parquet"
                        continue

                    if remaining_budget < 0.5:
                        logger.warning(f"  Budget exhausted, skipping {tname}")
                        t_meta["parquet_path"] = None
                        continue

                    df = db.table_dict[tname].df
                    orig_rows = len(df)
                    try:
                        rel_path, size_mb = save_table_parquet_size_aware(
                            db_name, tname, df, remaining_budget, out_dir
                        )
                        t_meta["parquet_path"] = rel_path
                        remaining_budget -= size_mb
                        total_size_mb += size_mb
                        logger.info(f"  Saved {tname}: {min(orig_rows, int(remaining_budget/size_mb*orig_rows+1))} rows "
                                    f"→ {size_mb:.2f} MB (remaining: {remaining_budget:.1f} MB)")
                    except Exception:
                        logger.exception(f"  Failed to save {tname}")
                        t_meta["parquet_path"] = None
                    finally:
                        del df
                        gc.collect()

            del db
            gc.collect()

            # Process tasks
            # Remove any existing records for this DB (for re-processing)
            all_records = [r for r in all_records if r["db_name"] != db_name]

            for task_name in task_names:
                task_id = f"{db_name}/{task_name}"
                logger.info(f"  Task: {task_id}")
                try:
                    task = get_task(db_name, task_name, download=True)
                    task_type_val = get_task_type_value(task)
                    entity_table = getattr(task, "entity_table", None)
                    target_col = getattr(task, "target_col", None)
                    metrics = getattr(task, "metrics", [])
                    eval_metric = get_metric_name(metrics[0]) if metrics else None
                    baseline_info = PUBLISHED_GNN_BASELINES.get(task_id, {})

                    all_records.append({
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
                        "is_classification": "classification" in (task_type_val or ""),
                        "priority_for_mi": task_type_val in ("regression", "binary_classification"),
                    })
                    logger.info(f"    {task_type_val}, target={target_col}, metric={eval_metric}")
                    del task
                    gc.collect()
                except Exception:
                    logger.exception(f"  Failed task {task_id}")
                    baseline_info = PUBLISHED_GNN_BASELINES.get(task_id, {})
                    all_records.append({
                        "task_id": task_id, "db_name": db_name, "task_name": task_name,
                        "task_type": None, "target_table": None, "target_col": None,
                        "eval_metric": None,
                        "published_gnn_metric": baseline_info.get("gnn_value"),
                        "metric_name": baseline_info.get("metric"),
                        "tables": tables_meta, "fk_edges": fk_edges,
                        "num_tables": len(tables_meta), "num_fk_edges": len(fk_edges),
                        "is_regression": False, "is_classification": False, "priority_for_mi": False,
                    })

            processed_dbs.add(db_name)
            elapsed = time.time() - t0
            logger.info(f"  Completed {db_name} in {elapsed:.1f}s | total parquet: {total_size_mb:.1f} MB")

            # Save checkpoint after each DB
            data_out_path.write_text(json.dumps(all_records, indent=2, default=str))
            logger.info(f"  Checkpoint saved: {len(all_records)} records")

        except Exception:
            logger.exception(f"Failed to process {db_name}")
            skipped_dbs.append({"db_name": db_name, "skipped": True, "reason": "exception"})
            gc.collect()
            continue

    # ── Final summary ─────────────────────────────────────────────────────────
    logger.info(f"\n{'='*60}")
    logger.info(f"Total: {len(all_records)} task records from {len(processed_dbs)} databases")
    logger.info(f"Parquet size: {get_dir_size_mb(out_dir / 'tables'):.1f} MB")

    if skipped_dbs:
        logger.warning(f"Skipped: {[s['db_name'] for s in skipped_dbs]}")

    priority_count = sum(1 for r in all_records if r.get("priority_for_mi"))
    logger.info(f"priority_for_mi tasks: {priority_count}")

    null_baselines = [r["task_id"] for r in all_records if r.get("published_gnn_metric") is None]
    logger.info(f"Null GNN baselines: {len(null_baselines)}")

    # ── Validation ────────────────────────────────────────────────────────────
    logger.info("Validation...")
    task_ids = [r["task_id"] for r in all_records]
    assert len(task_ids) == len(set(task_ids)), "Duplicate task IDs!"
    logger.info("  ✓ Unique task IDs")

    missing = [t["parquet_path"] for r in all_records for t in r.get("tables", [])
               if t.get("parquet_path") and not (out_dir / t["parquet_path"]).exists()]
    if missing:
        logger.warning(f"  Missing parquet: {missing[:5]}")
    else:
        logger.info("  ✓ All parquet files present")

    final_mb = get_dir_size_mb(out_dir / "tables")
    logger.info(f"  Final parquet size: {final_mb:.1f} MB (limit: 300 MB)")
    if final_mb > 300:
        logger.warning(f"  ✗ Exceeds 300 MB!")
    else:
        logger.info("  ✓ Within 300 MB")

    if priority_count < 15:
        logger.warning(f"  ✗ Only {priority_count} priority_for_mi tasks")
    else:
        logger.info(f"  ✓ {priority_count} priority_for_mi tasks")

    # ── Save outputs ──────────────────────────────────────────────────────────
    data_out_path.write_text(json.dumps(all_records, indent=2, default=str))
    logger.info(f"Saved {data_out_path.name}: {data_out_path.stat().st_size/1024**2:.2f} MB")

    # Mini (first 3)
    mini_path = out_dir / "data_out_mini.json"
    mini_path.write_text(json.dumps(all_records[:3], indent=2, default=str))
    logger.info(f"Saved {mini_path.name}")

    # Preview (first 5, truncated strings)
    def trunc(obj, n=200):
        if isinstance(obj, str): return obj[:n] + "..." if len(obj) > n else obj
        if isinstance(obj, dict): return {k: trunc(v, n) for k, v in obj.items()}
        if isinstance(obj, list): return [trunc(i, n) for i in obj]
        return obj

    preview_path = out_dir / "data_out_preview.json"
    preview_path.write_text(json.dumps(trunc(all_records[:5]), indent=2, default=str))
    logger.info(f"Saved {preview_path.name}")

    logger.info("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-db", type=str, default=None,
                        help="Process only this database")
    parser.add_argument("--skip-parquet", action="store_true",
                        help="Skip parquet saving (metadata only)")
    args = parser.parse_args()
    main(only_db=args.only_db, skip_parquet=args.skip_parquet)
