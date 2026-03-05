#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "pyarrow", "loguru"]
# ///
"""
Convert RelBench task parquets + train splits to exp_sel_data_out.json format.
Each (entity, timestamp, label) triple → one example.
Input = JSON of entity feature columns; Output = label as string.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import pandas as pd
from loguru import logger

WORKSPACE = Path(__file__).parent
DATA_OUT = WORKSPACE / "data_out.json"
RELBENCH_CACHE = WORKSPACE / "relbench_cache"
TABLES_DIR = WORKSPACE / "tables"
MAX_EXAMPLES = 2000          # per task (sampled randomly, seed=42)
TEXT_COL_MAX_LEN = 300       # truncate long text fields

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")


# ── Task selection ────────────────────────────────────────────────────────────
# Best 10 priority_for_mi tasks: diverse databases, rich features, clean labels
TOP_TASKS = [
    "rel-f1/results-position",               # regression,  n=20 323, race result features → finish position
    "rel-trial/studies-has_dmc",             # binary,      n=13 057, clinical trial metadata → has DMC?
    "rel-trial/studies-enrollment",          # regression,  n=13 057, clinical trial metadata → enrollment count
    "rel-trial/eligibilities-adult",         # binary,      n=21 124, eligibility criteria → adult-eligible?
    "rel-trial/eligibilities-child",         # binary,      n=21 124, eligibility criteria → child-eligible?
    "rel-ratebeer/beer_ratings-total_score", # regression,  n=76 983, beer rating features → total score
    "rel-amazon/review-rating",              # regression,  n= 1 498, review features → star rating
    "rel-trial/study-adverse",               # regression,  n=13 057, study features → adverse event count
    "rel-ratebeer/brewer-dormant",           # binary,      n=50 013, brewer features → dormant?
    "rel-stack/post-votes",                  # regression,  n=20 821, post features → vote count
]

# Columns to drop per task (leaky: derived from / highly correlated with target)
LEAKY_COLS: dict[str, list[str]] = {
    "rel-f1/results-position": ["positionOrder", "points", "fastestLapSpeed",
                                  "fastestLapTime", "rank", "statusId"],
}


def clean_val(v):
    """Convert a value to a JSON-serialisable Python scalar."""
    if pd.isna(v) if not isinstance(v, (list, dict)) else False:
        return None
    if isinstance(v, (pd.Timestamp,)):
        return str(v)[:19]
    if isinstance(v, str) and len(v) > TEXT_COL_MAX_LEN:
        return v[:TEXT_COL_MAX_LEN]
    if isinstance(v, bool):
        return v
    # numpy / pandas integers/floats → native Python
    try:
        return v.item()
    except AttributeError:
        return v


def format_output(v, task_type: str) -> str:
    """Standardise label to a string. Binary labels → '0'/'1'."""
    if isinstance(v, bool):
        return "1" if v else "0"
    s = str(v)
    # Normalise RelBench boolean columns (stored as 't'/'f')
    if task_type == "binary_classification" and s in ("t", "f", "True", "False"):
        return "1" if s in ("t", "True") else "0"
    return s


def make_examples(
    entity_df: pd.DataFrame,
    target_col: str,
    pkey_col: str | None,
    task_type: str,
    feature_names: list[str],
    train_df: pd.DataFrame | None = None,
    entity_col_in_train: str | None = None,
) -> list[dict]:
    """
    Build examples list.  Two modes:
    1. Direct: target_col is already in entity_df.
    2. Join: target_col comes from train_df; join on pkey_col / entity_col_in_train.
    """
    if train_df is not None:
        # Rename entity col in train → pkey_col of entity table
        if entity_col_in_train and entity_col_in_train != pkey_col and pkey_col:
            train_df = train_df.rename(columns={entity_col_in_train: pkey_col})
        join_col = pkey_col if pkey_col else (entity_col_in_train or "")
        label_cols = [c for c in train_df.columns if c not in ["timestamp", join_col, "date"]]
        if not label_cols or not join_col:
            logger.warning("Cannot join: missing label or join column")
            return []
        label_col = label_cols[0]
        # Merge entity features ← train labels
        merged = entity_df[[c for c in entity_df.columns if c != label_col]].merge(
            train_df[[join_col, label_col]].rename(columns={label_col: target_col}),
            on=join_col, how="inner",
        )
        df = merged
    else:
        df = entity_df

    if target_col not in df.columns:
        logger.warning(f"target_col '{target_col}' not found in merged df")
        return []

    # Drop rows with missing labels
    df = df[df[target_col].notna()].reset_index(drop=True)
    if len(df) == 0:
        return []

    # Sample
    if len(df) > MAX_EXAMPLES:
        df = df.sample(n=MAX_EXAMPLES, random_state=42).reset_index(drop=True)

    feat_cols = [c for c in df.columns if c != target_col]
    feature_names_clean = feat_cols

    examples = []
    for idx, row in df.iterrows():
        input_d = {c: clean_val(row[c]) for c in feat_cols}
        # Remove None values for cleanliness
        input_d = {k: v for k, v in input_d.items() if v is not None}
        raw_out = clean_val(row[target_col])
        if raw_out is None:
            continue
        examples.append({
            "input": json.dumps(input_d, ensure_ascii=False),
            "output": format_output(raw_out, task_type),
            "metadata_task_type": task_type,
            "metadata_feature_names": feature_names_clean,
            "metadata_row_index": int(idx),
        })
    return examples


@logger.catch
def main():
    records_all = json.loads(DATA_OUT.read_text())
    rec_by_id = {r["task_id"]: r for r in records_all}

    datasets_out = []

    for task_id in TOP_TASKS:
        rec = rec_by_id.get(task_id)
        if rec is None:
            logger.warning(f"Task {task_id} not in data_out.json — skipping")
            continue

        db_name    = rec["db_name"]
        task_name  = rec["task_name"]
        task_type  = rec["task_type"]
        target_col = rec["target_col"]
        tgt_table  = rec["target_table"]

        # Find entity table metadata
        tbl_meta = next((t for t in rec["tables"] if t["name"] == tgt_table), None)
        if tbl_meta is None:
            logger.warning(f"{task_id}: entity table '{tgt_table}' not in metadata")
            continue
        pp = tbl_meta.get("parquet_path")
        if not pp:
            logger.warning(f"{task_id}: no parquet_path for entity table")
            continue
        entity_parquet = WORKSPACE / pp
        if not entity_parquet.exists():
            logger.warning(f"{task_id}: parquet missing: {entity_parquet}")
            continue

        logger.info(f"Processing {task_id} ...")
        entity_df = pd.read_parquet(entity_parquet)
        # Drop leaky columns (derived from / highly correlated with target)
        leaky = LEAKY_COLS.get(task_id, [])
        drop_cols = [c for c in leaky if c in entity_df.columns]
        if drop_cols:
            entity_df = entity_df.drop(columns=drop_cols)
            logger.info(f"  Dropped leaky cols: {drop_cols}")
        pkey_col  = tbl_meta.get("pkey_col")

        feature_names = list(entity_df.columns)

        # ── Mode 1: target_col already in entity table ────────────────────
        if target_col and target_col in entity_df.columns:
            examples = make_examples(
                entity_df, target_col, pkey_col, task_type, feature_names
            )

        # ── Mode 2: join with train split ─────────────────────────────────
        else:
            train_p = RELBENCH_CACHE / db_name / "tasks" / task_name / "train.parquet"
            if not train_p.exists():
                logger.warning(f"{task_id}: no train split found at {train_p}")
                del entity_df; gc.collect()
                continue
            train_df = pd.read_parquet(train_p)
            # Determine entity id col in train (exclude timestamp, date, target)
            entity_col_in_train = next(
                (c for c in train_df.columns if c not in ["timestamp", "date", target_col]),
                None,
            )
            examples = make_examples(
                entity_df, target_col, pkey_col, task_type, feature_names,
                train_df=train_df, entity_col_in_train=entity_col_in_train,
            )
            del train_df; gc.collect()

        del entity_df; gc.collect()

        if not examples:
            logger.warning(f"{task_id}: 0 examples — skipping")
            continue

        datasets_out.append({
            "dataset": task_id.replace("/", "__"),
            "examples": examples,
        })
        logger.info(f"  → {len(examples)} examples")

    # ── Save ─────────────────────────────────────────────────────────────────
    output = {"datasets": datasets_out}
    out_path = WORKSPACE / "full_data_out.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False, default=str))
    total_ex = sum(len(d["examples"]) for d in datasets_out)
    logger.info(f"Saved {len(datasets_out)} datasets, {total_ex} total examples → {out_path}")
    logger.info(f"File size: {out_path.stat().st_size/1024:.1f} KB")


if __name__ == "__main__":
    main()
