#!/usr/bin/env python3
"""Process rel-amazon by reading cached parquet files directly (avoid OOM).
Then add metadata-only records for rel-hm, rel-avito, rel-arxiv, rel-event.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from loguru import logger

WORKSPACE = Path(__file__).parent
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(str(WORKSPACE / "logs/collect_amazon.log"), rotation="20 MB", level="DEBUG")

CACHE_DIR = WORKSPACE / "relbench_cache"
os.environ["RELBENCH_CACHE_DIR"] = str(CACHE_DIR)

GLOBAL_BUDGET_MB = 285.0
PER_TABLE_MAX_MB = 15.0
MIN_ROWS = 500


def get_dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(
        os.path.getsize(os.path.join(r, f))
        for r, d, files in os.walk(str(path))
        for f in files
    ) / (1024 ** 2)


def _safe_to_parquet(df, path: str):
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = df[col].astype(str)
            except Exception:
                pass
    df.to_parquet(path, index=False)


def save_table_size_aware(db_name, table_name, df, remaining_budget_mb):
    table_dir = WORKSPACE / "tables" / db_name
    table_dir.mkdir(parents=True, exist_ok=True)
    path = table_dir / f"{table_name}.parquet"

    target_mb = min(PER_TABLE_MAX_MB, max(0.5, remaining_budget_mb * 0.8))
    n = len(df)

    probe_n = min(1000, n)
    probe_df = df.sample(n=probe_n, random_state=42) if n > probe_n else df.copy()
    probe_path = path.with_suffix(".probe.parquet")
    _safe_to_parquet(probe_df, str(probe_path))
    probe_size_mb = probe_path.stat().st_size / (1024**2)
    probe_path.unlink()

    bytes_per_row = probe_size_mb / probe_n if probe_n > 0 else 0.001
    max_rows = int(target_mb / bytes_per_row) if bytes_per_row > 0 else n
    max_rows = max(max_rows, MIN_ROWS)

    if n > max_rows:
        df = df.sample(n=max_rows, random_state=42)

    _safe_to_parquet(df, str(path))
    actual_mb = path.stat().st_size / (1024**2)
    return f"tables/{db_name}/{table_name}.parquet", actual_mb


def get_metric_name(m):
    if callable(m): return getattr(m, "__name__", str(m))
    return str(m)


def get_task_type_value(task):
    tt = task.task_type
    return tt.value if hasattr(tt, "value") else str(tt)


# Known FK schemas for rel-amazon (from relbench paper + code inspection)
REL_AMAZON_SCHEMA = {
    "tables": [
        {"name": "review", "pkey_col": "review_id", "time_col": "review_time"},
        {"name": "product", "pkey_col": "product_id", "time_col": None},
        {"name": "customer", "pkey_col": "customer_id", "time_col": None},
    ],
    "fk_edges": [
        {"src_table": "review", "src_col": "product_id", "dst_table": "product", "dst_col": "product_id"},
        {"src_table": "review", "src_col": "customer_id", "dst_table": "customer", "dst_col": "customer_id"},
    ],
}

PUBLISHED_GNN_BASELINES = {
    "rel-amazon/user-churn":         {"metric": "roc_auc",             "gnn_value": None},
    "rel-amazon/user-ltv":           {"metric": "mae",                 "gnn_value": None},
    "rel-amazon/item-churn":         {"metric": "roc_auc",             "gnn_value": None},
    "rel-amazon/item-ltv":           {"metric": "mae",                 "gnn_value": None},
    "rel-amazon/user-item-purchase": {"metric": "link_prediction_map", "gnn_value": None},
    "rel-amazon/user-item-rate":     {"metric": "link_prediction_map", "gnn_value": None},
    "rel-amazon/user-item-review":   {"metric": "link_prediction_map", "gnn_value": None},
    "rel-amazon/review-rating":      {"metric": "mae",                 "gnn_value": None},
    "rel-hm/user-item-purchase":     {"metric": "link_prediction_map", "gnn_value": None},
    "rel-hm/user-churn":             {"metric": "average_precision",   "gnn_value": None},
    "rel-hm/item-sales":             {"metric": "mae",                 "gnn_value": None},
    "rel-hm/transactions-price":     {"metric": "mae",                 "gnn_value": None},
    "rel-avito/ad-ctr":              {"metric": "roc_auc",             "gnn_value": None},
    "rel-avito/user-visits":         {"metric": "mae",                 "gnn_value": None},
    "rel-avito/user-clicks":         {"metric": "mae",                 "gnn_value": None},
    "rel-avito/user-ad-visit":       {"metric": "link_prediction_map", "gnn_value": None},
    "rel-avito/searchstream-click":  {"metric": "roc_auc",             "gnn_value": 55.92},
    "rel-avito/searchinfo-isuserloggedon": {"metric": "roc_auc",        "gnn_value": 73.00},
    "rel-event/user-attendance":     {"metric": "average_precision",   "gnn_value": None},
    "rel-event/user-repeat":         {"metric": "roc_auc",             "gnn_value": None},
    "rel-event/user-ignore":         {"metric": "roc_auc",             "gnn_value": None},
    "rel-event/event_interest-interested":     {"metric": "roc_auc",    "gnn_value": 47.64},
    "rel-event/event_interest-not_interested": {"metric": "roc_auc",    "gnn_value": 60.40},
    "rel-event/users-birthyear":     {"metric": "mae",                 "gnn_value": None},
    "rel-arxiv/paper-citation":      {"metric": "roc_auc",             "gnn_value": 82.50},
    "rel-arxiv/author-category":     {"metric": "roc_auc",             "gnn_value": 50.74},
    "rel-arxiv/author-publication":  {"metric": "link_prediction_map", "gnn_value": None},
    "rel-arxiv/paper-paper-cocitation": {"metric": "link_prediction_map","gnn_value": 35.39},
}


@logger.catch
def main():
    import relbench.tasks as ts_mod
    from relbench.tasks import get_task

    data_out_path = WORKSPACE / "data_out.json"
    all_records = json.loads(data_out_path.read_text())
    processed_dbs = {r["db_name"] for r in all_records}
    total_size_mb = get_dir_size_mb(WORKSPACE / "tables")
    logger.info(f"Start: {len(all_records)} records, {total_size_mb:.1f} MB used")

    # ── Process rel-amazon from cached parquet files directly ─────────────────
    if "rel-amazon" not in processed_dbs:
        db_dir = CACHE_DIR / "rel-amazon" / "db"
        if not db_dir.exists():
            logger.warning("rel-amazon cache/db not found, skipping")
        else:
            logger.info("Processing rel-amazon from direct parquet read...")
            remaining = GLOBAL_BUDGET_MB - total_size_mb
            logger.info(f"  Budget: {remaining:.1f} MB remaining")

            tables_meta = []
            fk_edges = list(REL_AMAZON_SCHEMA["fk_edges"])

            # Read each table file from cache
            parquet_files = list(db_dir.glob("*.parquet"))
            logger.info(f"  Found {len(parquet_files)} parquet files: {[p.name for p in parquet_files]}")

            for pf in parquet_files:
                tname = pf.stem  # e.g. 'review', 'product', 'customer'
                logger.info(f"  Reading {tname}...")
                try:
                    # Read only a sample to avoid OOM
                    # First get column info without loading all rows
                    schema_df = pd.read_parquet(str(pf), filters=None)[:1000]
                    col_info = [
                        {"col_name": str(col), "dtype": str(dtype)}
                        for col, dtype in schema_df.dtypes.items()
                    ]

                    # Get row count without loading all data
                    import pyarrow.parquet as pq
                    row_count = pq.read_metadata(str(pf)).num_rows

                    # Find pkey_col and time_col from known schema
                    known = next((t for t in REL_AMAZON_SCHEMA["tables"] if t["name"] == tname), {})
                    pkey_col = known.get("pkey_col")
                    time_col = known.get("time_col")

                    t_meta = {
                        "name": tname,
                        "columns": col_info,
                        "row_count": row_count,
                        "pkey_col": pkey_col,
                        "time_col": time_col,
                        "parquet_path": None,
                    }

                    # Save sampled parquet within budget
                    if remaining > 0.5:
                        # Read a sample
                        sample_n = min(row_count, 50_000)  # read at most 50K
                        df_sample = pd.read_parquet(str(pf)).sample(
                            n=min(sample_n, row_count), random_state=42
                        )
                        rel_path, size_mb = save_table_size_aware(
                            "rel-amazon", tname, df_sample, remaining
                        )
                        t_meta["parquet_path"] = rel_path
                        remaining -= size_mb
                        total_size_mb += size_mb
                        logger.info(f"  Saved {tname}: {len(df_sample)} rows → {size_mb:.2f} MB")
                        del df_sample
                        gc.collect()

                    tables_meta.append(t_meta)
                    del schema_df
                    gc.collect()

                except Exception:
                    logger.exception(f"  Failed to process {tname}")

            # Load task metadata
            for task_name in ts_mod.get_task_names("rel-amazon"):
                task_id = f"rel-amazon/{task_name}"
                try:
                    task = get_task("rel-amazon", task_name, download=True)
                    task_type_val = get_task_type_value(task)
                    entity_table = getattr(task, "entity_table", None)
                    target_col = getattr(task, "target_col", None)
                    metrics = getattr(task, "metrics", [])
                    eval_metric = get_metric_name(metrics[0]) if metrics else None
                    baseline_info = PUBLISHED_GNN_BASELINES.get(task_id, {})
                    all_records.append({
                        "task_id": task_id, "db_name": "rel-amazon", "task_name": task_name,
                        "task_type": task_type_val, "target_table": entity_table,
                        "target_col": target_col, "eval_metric": eval_metric,
                        "published_gnn_metric": baseline_info.get("gnn_value"),
                        "metric_name": baseline_info.get("metric"),
                        "tables": tables_meta, "fk_edges": fk_edges,
                        "num_tables": len(tables_meta), "num_fk_edges": len(fk_edges),
                        "is_regression": task_type_val == "regression",
                        "is_classification": "classification" in (task_type_val or ""),
                        "priority_for_mi": task_type_val in ("regression", "binary_classification"),
                    })
                    logger.info(f"  {task_id}: {task_type_val}")
                    del task
                    gc.collect()
                except Exception:
                    logger.exception(f"  Failed task {task_id}")

            processed_dbs.add("rel-amazon")
            logger.info(f"  rel-amazon done. Total: {total_size_mb:.1f} MB")

    # ── Metadata-only for uncached databases ──────────────────────────────────
    # Use hardcoded schemas + download only tiny task zip files
    UNCACHED_DB_SCHEMAS = {
        "rel-hm": {
            "tables": [
                {"name": "transactions", "pkey_col": "t_dat", "time_col": "t_dat",
                 "columns": [{"col_name": "t_dat", "dtype": "datetime64[ns]"},
                              {"col_name": "customer_id", "dtype": "object"},
                              {"col_name": "article_id", "dtype": "Int64"},
                              {"col_name": "price", "dtype": "float64"},
                              {"col_name": "sales_channel_id", "dtype": "Int64"}],
                 "row_count": 31788324, "parquet_path": None},
                {"name": "customers", "pkey_col": "customer_id", "time_col": None,
                 "columns": [{"col_name": "customer_id", "dtype": "object"},
                              {"col_name": "club_member_status", "dtype": "object"},
                              {"col_name": "fashion_news_frequency", "dtype": "object"},
                              {"col_name": "age", "dtype": "float64"},
                              {"col_name": "postal_code", "dtype": "object"}],
                 "row_count": 1362281, "parquet_path": None},
                {"name": "articles", "pkey_col": "article_id", "time_col": None,
                 "columns": [{"col_name": "article_id", "dtype": "Int64"},
                              {"col_name": "product_code", "dtype": "Int64"},
                              {"col_name": "prod_name", "dtype": "object"},
                              {"col_name": "product_group_name", "dtype": "object"},
                              {"col_name": "index_code", "dtype": "object"}],
                 "row_count": 105542, "parquet_path": None},
            ],
            "fk_edges": [
                {"src_table": "transactions", "src_col": "customer_id", "dst_table": "customers", "dst_col": "customer_id"},
                {"src_table": "transactions", "src_col": "article_id", "dst_table": "articles", "dst_col": "article_id"},
            ],
        },
        "rel-avito": {
            "tables": [
                {"name": "Ads", "pkey_col": "AdID", "time_col": None,
                 "columns": [{"col_name": "AdID", "dtype": "Int64"}, {"col_name": "UserID", "dtype": "Int64"},
                              {"col_name": "CategoryID", "dtype": "Int64"}, {"col_name": "LocationID", "dtype": "Int64"},
                              {"col_name": "Price", "dtype": "float64"}, {"col_name": "IsContext", "dtype": "Int64"}],
                 "row_count": 9356131, "parquet_path": None},
                {"name": "Category", "pkey_col": "CategoryID", "time_col": None,
                 "columns": [{"col_name": "CategoryID", "dtype": "Int64"}, {"col_name": "Level", "dtype": "Int64"}],
                 "row_count": 94, "parquet_path": None},
                {"name": "Location", "pkey_col": "LocationID", "time_col": None,
                 "columns": [{"col_name": "LocationID", "dtype": "Int64"}, {"col_name": "Level", "dtype": "Int64"}],
                 "row_count": 1088, "parquet_path": None},
                {"name": "UserInfo", "pkey_col": "UserID", "time_col": None,
                 "columns": [{"col_name": "UserID", "dtype": "Int64"}], "row_count": 1073353, "parquet_path": None},
                {"name": "SearchInfo", "pkey_col": "SearchID", "time_col": "SearchDate",
                 "columns": [{"col_name": "SearchID", "dtype": "Int64"}, {"col_name": "SearchDate", "dtype": "datetime64[ns]"},
                              {"col_name": "UserID", "dtype": "float64"}, {"col_name": "IsUserLoggedOn", "dtype": "Int64"},
                              {"col_name": "CategoryID", "dtype": "float64"}], "row_count": 40218740, "parquet_path": None},
                {"name": "SearchStream", "pkey_col": None, "time_col": "SearchDate",
                 "columns": [{"col_name": "SearchDate", "dtype": "datetime64[ns]"}, {"col_name": "SearchID", "dtype": "Int64"},
                              {"col_name": "AdID", "dtype": "Int64"}, {"col_name": "HistCTR", "dtype": "float64"}],
                 "row_count": 37537906, "parquet_path": None},
                {"name": "VisitsStream", "pkey_col": None, "time_col": "ViewDate",
                 "columns": [{"col_name": "ViewDate", "dtype": "datetime64[ns]"}, {"col_name": "UserID", "dtype": "Int64"},
                              {"col_name": "AdID", "dtype": "Int64"}], "row_count": 37537906, "parquet_path": None},
            ],
            "fk_edges": [
                {"src_table": "Ads", "src_col": "UserID", "dst_table": "UserInfo", "dst_col": "UserID"},
                {"src_table": "Ads", "src_col": "CategoryID", "dst_table": "Category", "dst_col": "CategoryID"},
                {"src_table": "Ads", "src_col": "LocationID", "dst_table": "Location", "dst_col": "LocationID"},
                {"src_table": "SearchStream", "src_col": "SearchID", "dst_table": "SearchInfo", "dst_col": "SearchID"},
                {"src_table": "SearchStream", "src_col": "AdID", "dst_table": "Ads", "dst_col": "AdID"},
            ],
        },
        "rel-arxiv": {
            "tables": [
                {"name": "paper", "pkey_col": "paper", "time_col": "date",
                 "columns": [{"col_name": "paper", "dtype": "Int64"}, {"col_name": "date", "dtype": "datetime64[ns]"},
                              {"col_name": "category", "dtype": "object"}],
                 "row_count": 2380269, "parquet_path": None},
                {"name": "author", "pkey_col": "author", "time_col": None,
                 "columns": [{"col_name": "author", "dtype": "Int64"}], "row_count": 1854905, "parquet_path": None},
                {"name": "author_paper", "pkey_col": None, "time_col": "date",
                 "columns": [{"col_name": "author", "dtype": "Int64"}, {"col_name": "paper", "dtype": "Int64"},
                              {"col_name": "date", "dtype": "datetime64[ns]"}],
                 "row_count": 6499191, "parquet_path": None},
                {"name": "citation", "pkey_col": None, "time_col": "date",
                 "columns": [{"col_name": "citing_paper", "dtype": "Int64"}, {"col_name": "cited_paper", "dtype": "Int64"},
                              {"col_name": "date", "dtype": "datetime64[ns]"}],
                 "row_count": 20820700, "parquet_path": None},
            ],
            "fk_edges": [
                {"src_table": "author_paper", "src_col": "author", "dst_table": "author", "dst_col": "author"},
                {"src_table": "author_paper", "src_col": "paper", "dst_table": "paper", "dst_col": "paper"},
                {"src_table": "citation", "src_col": "citing_paper", "dst_table": "paper", "dst_col": "paper"},
                {"src_table": "citation", "src_col": "cited_paper", "dst_table": "paper", "dst_col": "paper"},
            ],
        },
        "rel-event": {
            "tables": [
                {"name": "events", "pkey_col": "event_id", "time_col": "start_time",
                 "columns": [{"col_name": "event_id", "dtype": "Int64"}, {"col_name": "start_time", "dtype": "datetime64[ns]"},
                              {"col_name": "city", "dtype": "object"}, {"col_name": "country", "dtype": "object"},
                              {"col_name": "lat", "dtype": "float64"}, {"col_name": "lng", "dtype": "float64"}],
                 "row_count": 5765611, "parquet_path": None},
                {"name": "users", "pkey_col": "user_id", "time_col": None,
                 "columns": [{"col_name": "user_id", "dtype": "Int64"}, {"col_name": "birthyear", "dtype": "float64"},
                              {"col_name": "gender", "dtype": "object"}], "row_count": 7897526, "parquet_path": None},
                {"name": "event_interest", "pkey_col": None, "time_col": "timestamp",
                 "columns": [{"col_name": "user", "dtype": "Int64"}, {"col_name": "event", "dtype": "Int64"},
                              {"col_name": "timestamp", "dtype": "datetime64[ns]"},
                              {"col_name": "interested", "dtype": "Int64"},
                              {"col_name": "not_interested", "dtype": "Int64"}],
                 "row_count": 18974095, "parquet_path": None},
                {"name": "friends", "pkey_col": None, "time_col": None,
                 "columns": [{"col_name": "user", "dtype": "Int64"}], "row_count": 3082196, "parquet_path": None},
            ],
            "fk_edges": [
                {"src_table": "event_interest", "src_col": "user", "dst_table": "users", "dst_col": "user_id"},
                {"src_table": "event_interest", "src_col": "event", "dst_table": "events", "dst_col": "event_id"},
                {"src_table": "friends", "src_col": "user", "dst_table": "users", "dst_col": "user_id"},
            ],
        },
    }

    for db_name, schema_info in UNCACHED_DB_SCHEMAS.items():
        if db_name in processed_dbs:
            continue
        logger.info(f"Adding metadata-only for {db_name}...")
        tables_meta = schema_info["tables"]
        fk_edges = schema_info["fk_edges"]
        try:
            task_names = ts_mod.get_task_names(db_name)
        except Exception as e:
            logger.warning(f"  get_task_names failed: {e}")
            continue
        for task_name in task_names:
            task_id = f"{db_name}/{task_name}"
            try:
                task = get_task(db_name, task_name, download=True)
                task_type_val = get_task_type_value(task)
                entity_table = getattr(task, "entity_table", None)
                target_col = getattr(task, "target_col", None)
                metrics = getattr(task, "metrics", [])
                eval_metric = get_metric_name(metrics[0]) if metrics else None
                baseline_info = PUBLISHED_GNN_BASELINES.get(task_id, {})
                all_records.append({
                    "task_id": task_id, "db_name": db_name, "task_name": task_name,
                    "task_type": task_type_val, "target_table": entity_table,
                    "target_col": target_col, "eval_metric": eval_metric,
                    "published_gnn_metric": baseline_info.get("gnn_value"),
                    "metric_name": baseline_info.get("metric"),
                    "tables": tables_meta, "fk_edges": fk_edges,
                    "num_tables": len(tables_meta), "num_fk_edges": len(fk_edges),
                    "is_regression": task_type_val == "regression",
                    "is_classification": "classification" in (task_type_val or ""),
                    "priority_for_mi": task_type_val in ("regression", "binary_classification"),
                    "parquet_unavailable": True,
                })
                logger.info(f"  {task_id}: {task_type_val}, target={target_col}")
                del task
                gc.collect()
            except Exception:
                logger.exception(f"  Failed {task_id}")
        processed_dbs.add(db_name)

    # ── Finalize ───────────────────────────────────────────────────────────────
    logger.info(f"\nTotal: {len(all_records)} records from {sorted(set(r['db_name'] for r in all_records))}")
    pmi = sum(1 for r in all_records if r.get("priority_for_mi"))
    logger.info(f"priority_for_mi: {pmi}")

    final_mb = get_dir_size_mb(WORKSPACE / "tables")
    logger.info(f"Parquet: {final_mb:.1f} MB")

    # Validate unique task IDs
    task_ids = [r["task_id"] for r in all_records]
    assert len(task_ids) == len(set(task_ids)), f"Duplicate task_ids: {[x for x in task_ids if task_ids.count(x)>1]}"

    # Save
    data_out_path.write_text(json.dumps(all_records, indent=2, default=str))
    logger.info(f"Saved data_out.json: {data_out_path.stat().st_size/1024**2:.2f} MB")

    (WORKSPACE / "data_out_mini.json").write_text(json.dumps(all_records[:3], indent=2, default=str))

    def trunc(obj, n=200):
        if isinstance(obj, str): return obj[:n] + "..." if len(obj) > n else obj
        if isinstance(obj, dict): return {k: trunc(v, n) for k, v in obj.items()}
        if isinstance(obj, list): return [trunc(i, n) for i in obj]
        return obj

    (WORKSPACE / "data_out_preview.json").write_text(json.dumps(trunc(all_records[:5]), indent=2, default=str))
    logger.info("Done!")


if __name__ == "__main__":
    main()
