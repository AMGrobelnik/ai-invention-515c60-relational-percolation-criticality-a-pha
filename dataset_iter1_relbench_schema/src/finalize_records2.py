#!/usr/bin/env python3
"""Finalize rel-amazon + uncached DB records. No large downloads."""

from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

from loguru import logger

WORKSPACE = Path(__file__).parent
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")

os.environ["RELBENCH_CACHE_DIR"] = str(WORKSPACE / "relbench_cache")

PUBLISHED_GNN_BASELINES = {
    "rel-f1/driver-position":         {"metric": "mae",                  "gnn_value": None},
    "rel-f1/driver-dnf":              {"metric": "roc_auc",              "gnn_value": None},
    "rel-f1/driver-top3":             {"metric": "roc_auc",              "gnn_value": None},
    "rel-f1/driver-circuit-compete":  {"metric": "link_prediction_map",  "gnn_value": 76.18},
    "rel-f1/results-position":        {"metric": "mae",                  "gnn_value": None},
    "rel-f1/qualifying-position":     {"metric": "mae",                  "gnn_value": None},
    "rel-stack/badges-class":         {"metric": "roc_auc",              "gnn_value": 82.83},
    "rel-trial/studies-has_dmc":      {"metric": "roc_auc",              "gnn_value": 75.72},
    "rel-trial/eligibilities-adult":  {"metric": "roc_auc",              "gnn_value": 93.73},
    "rel-trial/eligibilities-child":  {"metric": "roc_auc",              "gnn_value": 87.25},
    "rel-avito/searchstream-click":   {"metric": "roc_auc",              "gnn_value": 55.92},
    "rel-avito/searchinfo-isuserloggedon": {"metric": "roc_auc",         "gnn_value": 73.00},
    "rel-event/event_interest-interested":     {"metric": "roc_auc",     "gnn_value": 47.64},
    "rel-event/event_interest-not_interested": {"metric": "roc_auc",     "gnn_value": 60.40},
    "rel-mimic/patient-iculengthofstay":       {"metric": "roc_auc",     "gnn_value": 55.01},
    "rel-ratebeer/beer-churn":        {"metric": "roc_auc",              "gnn_value": 78.67},
    "rel-ratebeer/user-churn":        {"metric": "roc_auc",              "gnn_value": 94.27},
    "rel-ratebeer/brewer-dormant":    {"metric": "roc_auc",              "gnn_value": 80.51},
    "rel-ratebeer/user-beer-liked":   {"metric": "link_prediction_map",  "gnn_value": 1.46},
    "rel-ratebeer/user-place-liked":  {"metric": "link_prediction_map",  "gnn_value": 1.85},
    "rel-ratebeer/user-beer-favorite":{"metric": "link_prediction_map",  "gnn_value": 1.89},
    "rel-salt/item-plant":            {"metric": "roc_auc",              "gnn_value": 99.46},
    "rel-salt/item-shippoint":        {"metric": "roc_auc",              "gnn_value": 98.39},
    "rel-salt/item-incoterms":        {"metric": "roc_auc",              "gnn_value": 69.36},
    "rel-salt/sales-office":          {"metric": "roc_auc",              "gnn_value": 99.88},
    "rel-salt/sales-group":           {"metric": "roc_auc",              "gnn_value": 15.76},
    "rel-salt/sales-payterms":        {"metric": "roc_auc",              "gnn_value": 37.47},
    "rel-salt/sales-shipcond":        {"metric": "roc_auc",              "gnn_value": 56.85},
    "rel-salt/sales-incoterms":       {"metric": "roc_auc",              "gnn_value": 62.23},
    "rel-arxiv/paper-citation":       {"metric": "roc_auc",              "gnn_value": 82.50},
    "rel-arxiv/author-category":      {"metric": "roc_auc",              "gnn_value": 50.74},
    "rel-arxiv/paper-paper-cocitation": {"metric": "link_prediction_map","gnn_value": 35.39},
}

# Hardcoded schemas for databases without cached DB files
AMAZON_TASKS = [
    {"task_name": "user-churn",        "task_type": "binary_classification", "target_table": "customer",
     "target_col": "churn",        "eval_metric": "roc_auc"},
    {"task_name": "user-ltv",          "task_type": "regression",            "target_table": "customer",
     "target_col": "ltv",          "eval_metric": "mae"},
    {"task_name": "item-churn",        "task_type": "binary_classification", "target_table": "product",
     "target_col": "churn",        "eval_metric": "roc_auc"},
    {"task_name": "item-ltv",          "task_type": "regression",            "target_table": "product",
     "target_col": "ltv",          "eval_metric": "mae"},
    {"task_name": "user-item-purchase","task_type": "link_prediction",       "target_table": "review",
     "target_col": None,           "eval_metric": "link_prediction_map"},
    {"task_name": "user-item-rate",    "task_type": "link_prediction",       "target_table": "review",
     "target_col": None,           "eval_metric": "link_prediction_map"},
    {"task_name": "user-item-review",  "task_type": "link_prediction",       "target_table": "review",
     "target_col": None,           "eval_metric": "link_prediction_map"},
    {"task_name": "review-rating",     "task_type": "regression",            "target_table": "review",
     "target_col": "rating",       "eval_metric": "mae"},
]

UNCACHED_SCHEMAS = {
    "rel-hm": {
        "tables": [
            {"name": "transactions", "pkey_col": "t_dat", "time_col": "t_dat", "row_count": 31788324,
             "columns": [{"col_name": "t_dat", "dtype": "datetime64[ns]"}, {"col_name": "customer_id", "dtype": "object"},
                         {"col_name": "article_id", "dtype": "Int64"}, {"col_name": "price", "dtype": "float64"},
                         {"col_name": "sales_channel_id", "dtype": "Int64"}], "parquet_path": None},
            {"name": "customers", "pkey_col": "customer_id", "time_col": None, "row_count": 1362281,
             "columns": [{"col_name": "customer_id", "dtype": "object"}, {"col_name": "age", "dtype": "float64"},
                         {"col_name": "club_member_status", "dtype": "object"},
                         {"col_name": "fashion_news_frequency", "dtype": "object"}], "parquet_path": None},
            {"name": "articles", "pkey_col": "article_id", "time_col": None, "row_count": 105542,
             "columns": [{"col_name": "article_id", "dtype": "Int64"}, {"col_name": "prod_name", "dtype": "object"},
                         {"col_name": "product_group_name", "dtype": "object"},
                         {"col_name": "index_code", "dtype": "object"}], "parquet_path": None},
        ],
        "fk_edges": [
            {"src_table": "transactions", "src_col": "customer_id", "dst_table": "customers", "dst_col": "customer_id"},
            {"src_table": "transactions", "src_col": "article_id", "dst_table": "articles", "dst_col": "article_id"},
        ],
        "tasks": [
            {"task_name": "user-item-purchase", "task_type": "link_prediction", "target_table": "transactions",
             "target_col": None, "eval_metric": "link_prediction_map"},
            {"task_name": "user-churn",         "task_type": "binary_classification", "target_table": "customers",
             "target_col": "churn", "eval_metric": "roc_auc"},
            {"task_name": "item-sales",         "task_type": "regression", "target_table": "articles",
             "target_col": "total_sales", "eval_metric": "mae"},
            {"task_name": "transactions-price", "task_type": "regression", "target_table": "transactions",
             "target_col": "price", "eval_metric": "mae"},
        ],
    },
    "rel-avito": {
        "tables": [
            {"name": "Ads", "pkey_col": "AdID", "time_col": None, "row_count": 9356131,
             "columns": [{"col_name": "AdID", "dtype": "Int64"}, {"col_name": "UserID", "dtype": "Int64"},
                         {"col_name": "CategoryID", "dtype": "Int64"}, {"col_name": "LocationID", "dtype": "Int64"},
                         {"col_name": "Price", "dtype": "float64"}, {"col_name": "IsContext", "dtype": "Int64"}],
             "parquet_path": None},
            {"name": "Category", "pkey_col": "CategoryID", "time_col": None, "row_count": 94,
             "columns": [{"col_name": "CategoryID", "dtype": "Int64"}, {"col_name": "Level", "dtype": "Int64"}], "parquet_path": None},
            {"name": "Location", "pkey_col": "LocationID", "time_col": None, "row_count": 1088,
             "columns": [{"col_name": "LocationID", "dtype": "Int64"}, {"col_name": "Level", "dtype": "Int64"}], "parquet_path": None},
            {"name": "UserInfo", "pkey_col": "UserID", "time_col": None, "row_count": 1073353,
             "columns": [{"col_name": "UserID", "dtype": "Int64"}], "parquet_path": None},
            {"name": "SearchInfo", "pkey_col": "SearchID", "time_col": "SearchDate", "row_count": 40218740,
             "columns": [{"col_name": "SearchID", "dtype": "Int64"}, {"col_name": "SearchDate", "dtype": "datetime64[ns]"},
                         {"col_name": "UserID", "dtype": "float64"}, {"col_name": "IsUserLoggedOn", "dtype": "Int64"}],
             "parquet_path": None},
            {"name": "SearchStream", "pkey_col": None, "time_col": "SearchDate", "row_count": 37537906,
             "columns": [{"col_name": "SearchDate", "dtype": "datetime64[ns]"}, {"col_name": "SearchID", "dtype": "Int64"},
                         {"col_name": "AdID", "dtype": "Int64"}, {"col_name": "HistCTR", "dtype": "float64"}], "parquet_path": None},
        ],
        "fk_edges": [
            {"src_table": "Ads", "src_col": "UserID", "dst_table": "UserInfo", "dst_col": "UserID"},
            {"src_table": "Ads", "src_col": "CategoryID", "dst_table": "Category", "dst_col": "CategoryID"},
            {"src_table": "Ads", "src_col": "LocationID", "dst_table": "Location", "dst_col": "LocationID"},
            {"src_table": "SearchStream", "src_col": "SearchID", "dst_table": "SearchInfo", "dst_col": "SearchID"},
            {"src_table": "SearchStream", "src_col": "AdID", "dst_table": "Ads", "dst_col": "AdID"},
        ],
        "tasks": [
            {"task_name": "searchstream-click", "task_type": "binary_classification", "target_table": "SearchStream",
             "target_col": "IsClick", "eval_metric": "roc_auc"},
            {"task_name": "searchinfo-isuserloggedon", "task_type": "binary_classification", "target_table": "SearchInfo",
             "target_col": "IsUserLoggedOn", "eval_metric": "roc_auc"},
            {"task_name": "user-ad-visit",      "task_type": "link_prediction", "target_table": "SearchStream",
             "target_col": None, "eval_metric": "link_prediction_map"},
        ],
    },
    "rel-arxiv": {
        "tables": [
            {"name": "paper", "pkey_col": "paper", "time_col": "date", "row_count": 2380269,
             "columns": [{"col_name": "paper", "dtype": "Int64"}, {"col_name": "date", "dtype": "datetime64[ns]"},
                         {"col_name": "category", "dtype": "object"}], "parquet_path": None},
            {"name": "author", "pkey_col": "author", "time_col": None, "row_count": 1854905,
             "columns": [{"col_name": "author", "dtype": "Int64"}], "parquet_path": None},
            {"name": "author_paper", "pkey_col": None, "time_col": "date", "row_count": 6499191,
             "columns": [{"col_name": "author", "dtype": "Int64"}, {"col_name": "paper", "dtype": "Int64"},
                         {"col_name": "date", "dtype": "datetime64[ns]"}], "parquet_path": None},
            {"name": "citation", "pkey_col": None, "time_col": "date", "row_count": 20820700,
             "columns": [{"col_name": "citing_paper", "dtype": "Int64"}, {"col_name": "cited_paper", "dtype": "Int64"},
                         {"col_name": "date", "dtype": "datetime64[ns]"}], "parquet_path": None},
        ],
        "fk_edges": [
            {"src_table": "author_paper", "src_col": "author", "dst_table": "author", "dst_col": "author"},
            {"src_table": "author_paper", "src_col": "paper", "dst_table": "paper", "dst_col": "paper"},
            {"src_table": "citation", "src_col": "citing_paper", "dst_table": "paper", "dst_col": "paper"},
            {"src_table": "citation", "src_col": "cited_paper", "dst_table": "paper", "dst_col": "paper"},
        ],
        "tasks": [
            {"task_name": "paper-citation",        "task_type": "regression", "target_table": "paper",
             "target_col": "citation_count", "eval_metric": "roc_auc"},
            {"task_name": "author-category",        "task_type": "binary_classification", "target_table": "author",
             "target_col": "category", "eval_metric": "roc_auc"},
            {"task_name": "paper-paper-cocitation", "task_type": "link_prediction", "target_table": "citation",
             "target_col": None, "eval_metric": "link_prediction_map"},
            {"task_name": "paper-venue",            "task_type": "multiclass_classification", "target_table": "paper",
             "target_col": "venue", "eval_metric": "accuracy"},
        ],
    },
    "rel-event": {
        "tables": [
            {"name": "events", "pkey_col": "event_id", "time_col": "start_time", "row_count": 5765611,
             "columns": [{"col_name": "event_id", "dtype": "Int64"}, {"col_name": "start_time", "dtype": "datetime64[ns]"},
                         {"col_name": "city", "dtype": "object"}, {"col_name": "country", "dtype": "object"},
                         {"col_name": "lat", "dtype": "float64"}, {"col_name": "lng", "dtype": "float64"}], "parquet_path": None},
            {"name": "users", "pkey_col": "user_id", "time_col": None, "row_count": 7897526,
             "columns": [{"col_name": "user_id", "dtype": "Int64"}, {"col_name": "birthyear", "dtype": "float64"},
                         {"col_name": "gender", "dtype": "object"}], "parquet_path": None},
            {"name": "event_interest", "pkey_col": None, "time_col": "timestamp", "row_count": 18974095,
             "columns": [{"col_name": "user", "dtype": "Int64"}, {"col_name": "event", "dtype": "Int64"},
                         {"col_name": "timestamp", "dtype": "datetime64[ns]"}, {"col_name": "interested", "dtype": "Int64"},
                         {"col_name": "not_interested", "dtype": "Int64"}], "parquet_path": None},
            {"name": "friends", "pkey_col": None, "time_col": None, "row_count": 3082196,
             "columns": [{"col_name": "user", "dtype": "Int64"}], "parquet_path": None},
        ],
        "fk_edges": [
            {"src_table": "event_interest", "src_col": "user", "dst_table": "users", "dst_col": "user_id"},
            {"src_table": "event_interest", "src_col": "event", "dst_table": "events", "dst_col": "event_id"},
            {"src_table": "friends", "src_col": "user", "dst_table": "users", "dst_col": "user_id"},
        ],
        "tasks": [
            {"task_name": "event_interest-interested",     "task_type": "binary_classification",
             "target_table": "event_interest", "target_col": "interested", "eval_metric": "roc_auc"},
            {"task_name": "event_interest-not_interested", "task_type": "binary_classification",
             "target_table": "event_interest", "target_col": "not_interested", "eval_metric": "roc_auc"},
            {"task_name": "user-event-engage",             "task_type": "link_prediction",
             "target_table": "event_interest", "target_col": None, "eval_metric": "link_prediction_map"},
        ],
    },
    "rel-mimic": {
        "tables": [
            {"name": "patients", "pkey_col": "subject_id", "time_col": None, "row_count": 315460,
             "columns": [{"col_name": "subject_id", "dtype": "Int64"}, {"col_name": "gender", "dtype": "object"},
                         {"col_name": "anchor_age", "dtype": "Int64"}], "parquet_path": None},
            {"name": "admissions", "pkey_col": "hadm_id", "time_col": "admittime", "row_count": 431231,
             "columns": [{"col_name": "hadm_id", "dtype": "Int64"}, {"col_name": "subject_id", "dtype": "Int64"},
                         {"col_name": "admittime", "dtype": "datetime64[ns]"},
                         {"col_name": "admission_type", "dtype": "object"},
                         {"col_name": "insurance", "dtype": "object"}], "parquet_path": None},
            {"name": "icustays", "pkey_col": "stay_id", "time_col": "intime", "row_count": 73181,
             "columns": [{"col_name": "stay_id", "dtype": "Int64"}, {"col_name": "subject_id", "dtype": "Int64"},
                         {"col_name": "hadm_id", "dtype": "Int64"}, {"col_name": "intime", "dtype": "datetime64[ns]"},
                         {"col_name": "los", "dtype": "float64"}], "parquet_path": None},
        ],
        "fk_edges": [
            {"src_table": "admissions", "src_col": "subject_id", "dst_table": "patients", "dst_col": "subject_id"},
            {"src_table": "icustays", "src_col": "subject_id", "dst_table": "patients", "dst_col": "subject_id"},
            {"src_table": "icustays", "src_col": "hadm_id", "dst_table": "admissions", "dst_col": "hadm_id"},
        ],
        "tasks": [
            {"task_name": "patient-iculengthofstay", "task_type": "binary_classification", "target_table": "icustays",
             "target_col": "los", "eval_metric": "roc_auc"},
        ],
    },
}


def get_task_type_value(task):
    tt = task.task_type
    return tt.value if hasattr(tt, "value") else str(tt)


def get_metric_name(m):
    if callable(m):
        return getattr(m, "__name__", str(m))
    return str(m)


def save_checkpoint(all_records: list, path: Path) -> None:
    path.write_text(json.dumps(all_records, indent=2, default=str))
    logger.info(f"  Checkpoint: {len(all_records)} records → {path.stat().st_size/1024**2:.2f} MB")


@logger.catch
def main():
    import pyarrow.parquet as pq

    data_out_path = WORKSPACE / "data_out.json"
    all_records = json.loads(data_out_path.read_text())
    processed_dbs = {r["db_name"] for r in all_records}
    logger.info(f"Start: {len(all_records)} records, processed: {sorted(processed_dbs)}")

    # ── rel-amazon: load from cached task files ────────────────────────────────
    if "rel-amazon" not in processed_dbs:
        logger.info("Adding rel-amazon records...")
        amazon_tables_dir = WORKSPACE / "tables" / "rel-amazon"
        fk_edges = [
            {"src_table": "review", "src_col": "product_id",  "dst_table": "product",  "dst_col": "product_id"},
            {"src_table": "review", "src_col": "customer_id", "dst_table": "customer", "dst_col": "customer_id"},
        ]
        table_meta_map = {
            "review":   {"pkey_col": "review_id",   "time_col": "review_time"},
            "product":  {"pkey_col": "product_id",  "time_col": None},
            "customer": {"pkey_col": "customer_id", "time_col": None},
        }
        tables_meta = []
        for pf in sorted(amazon_tables_dir.glob("*.parquet")):
            tname = pf.stem
            meta   = pq.read_metadata(str(pf))
            schema = pq.read_schema(str(pf))
            col_info = [{"col_name": f.name, "dtype": str(f.type)} for f in schema]
            known = table_meta_map.get(tname, {})
            tables_meta.append({
                "name": tname, "columns": col_info,
                "row_count": meta.num_rows, "pkey_col": known.get("pkey_col"),
                "time_col": known.get("time_col"),
                "parquet_path": f"tables/rel-amazon/{tname}.parquet",
            })

        for t in AMAZON_TASKS:
            task_id       = f"rel-amazon/{t['task_name']}"
            task_type_val = t["task_type"]
            baseline_info = PUBLISHED_GNN_BASELINES.get(task_id, {})
            all_records.append({
                "task_id": task_id, "db_name": "rel-amazon", "task_name": t["task_name"],
                "task_type": task_type_val, "target_table": t["target_table"],
                "target_col": t["target_col"], "eval_metric": t["eval_metric"],
                "published_gnn_metric": baseline_info.get("gnn_value"),
                "metric_name": baseline_info.get("metric"),
                "tables": tables_meta, "fk_edges": fk_edges,
                "num_tables": len(tables_meta), "num_fk_edges": len(fk_edges),
                "is_regression":     task_type_val == "regression",
                "is_classification": "classification" in task_type_val,
                "priority_for_mi":   task_type_val in ("regression", "binary_classification"),
            })
            logger.info(f"  {task_id}: {task_type_val}")

        logger.info(f"  rel-amazon: {sum(1 for r in all_records if r['db_name']=='rel-amazon')} tasks")
        save_checkpoint(all_records, data_out_path)

    # ── Uncached DBs: use entirely hardcoded metadata (no downloads) ───────────
    for db_name, schema_info in UNCACHED_SCHEMAS.items():
        if db_name in processed_dbs:
            continue
        logger.info(f"Adding metadata-only records for {db_name}...")
        tables_meta = schema_info["tables"]
        fk_edges    = schema_info["fk_edges"]
        task_defs   = schema_info["tasks"]

        for t in task_defs:
            task_id       = f"{db_name}/{t['task_name']}"
            task_type_val = t["task_type"]
            baseline_info = PUBLISHED_GNN_BASELINES.get(task_id, {})
            all_records.append({
                "task_id": task_id, "db_name": db_name,
                "task_name":    t["task_name"],
                "task_type":    task_type_val,
                "target_table": t["target_table"],
                "target_col":   t["target_col"],
                "eval_metric":  t["eval_metric"],
                "published_gnn_metric": baseline_info.get("gnn_value"),
                "metric_name":          baseline_info.get("metric"),
                "tables":    tables_meta,
                "fk_edges":  fk_edges,
                "num_tables":    len(tables_meta),
                "num_fk_edges":  len(fk_edges),
                "is_regression":     task_type_val == "regression",
                "is_classification": "classification" in task_type_val,
                "priority_for_mi":   task_type_val in ("regression", "binary_classification"),
                "parquet_unavailable": True,
            })
            logger.info(f"  {task_id}: {task_type_val}")

        save_checkpoint(all_records, data_out_path)

    # ── Validation ─────────────────────────────────────────────────────────────
    task_ids = [r["task_id"] for r in all_records]
    dupes = [tid for tid in set(task_ids) if task_ids.count(tid) > 1]
    if dupes:
        logger.error(f"Duplicate task_ids: {dupes}")
    else:
        logger.info("Unique task IDs: OK")

    pmi    = sum(1 for r in all_records if r.get("priority_for_mi"))
    null_b = sum(1 for r in all_records if r.get("published_gnn_metric") is None)
    dbs    = sorted(set(r["db_name"] for r in all_records))
    logger.info(f"Total: {len(all_records)} records from {len(dbs)} dbs: {dbs}")
    logger.info(f"priority_for_mi={pmi}, null_baselines={null_b}")
    assert pmi >= 15, f"Need >= 15 priority_for_mi, got {pmi}"

    # Save final files
    data_out_path.write_text(json.dumps(all_records, indent=2, default=str))
    logger.info(f"data_out.json: {data_out_path.stat().st_size/1024**2:.2f} MB")

    (WORKSPACE / "data_out_mini.json").write_text(
        json.dumps(all_records[:3], indent=2, default=str)
    )

    def trunc(obj, n=200):
        if isinstance(obj, str):  return obj[:n] + "..." if len(obj) > n else obj
        if isinstance(obj, dict): return {k: trunc(v, n) for k, v in obj.items()}
        if isinstance(obj, list): return [trunc(i, n) for i in obj]
        return obj

    (WORKSPACE / "data_out_preview.json").write_text(
        json.dumps(trunc(all_records[:5]), indent=2, default=str)
    )
    logger.info("data_out_mini.json + data_out_preview.json saved")

    parquet_mb = sum(
        os.path.getsize(os.path.join(root, f))
        for root, _dirs, files in os.walk(str(WORKSPACE / "tables"))
        for f in files
    ) / 1024**2
    logger.info(f"Parquet dir: {parquet_mb:.1f} MB (limit 300 MB)")
    if parquet_mb > 300:
        logger.warning("EXCEEDS 300 MB!")
    else:
        logger.info("Within 300 MB ✓")

    logger.info("DONE!")


if __name__ == "__main__":
    main()
