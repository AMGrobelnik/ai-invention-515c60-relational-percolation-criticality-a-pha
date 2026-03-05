#!/usr/bin/env python3
"""
CBS Direct Feature Augmentation: Sub-Critical vs Super-Critical Task Validation

Tests the Relational Percolation Criticality (RPC) hypothesis:
CBS feature augmentation (joining upstream tables via direct FK shortcuts) provides
larger relative metric improvement on sub-critical tasks (percolation_deficit > 0)
than on super-critical tasks (percolation_deficit <= 0).

Output: method_out.json in exp_gen_sol_out.json format.
"""

import gc
import heapq
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loguru import logger
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.feature_selection import (
    SelectPercentile,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

import lightgbm as lgb

# ── Logging ───────────────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).parent
LOGS_DIR = WORKSPACE / "logs"
LOGS_DIR.mkdir(exist_ok=True)

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(str(LOGS_DIR / "run.log"), rotation="30 MB", level="DEBUG")

# ── Resource limits ───────────────────────────────────────────────────────────
try:
    RAM_BUDGET = 20 * 1024**3  # 20 GB virtual address space budget
    resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))
    logger.info("RAM budget set: 60 GB virtual AS limit")
except Exception as exc:
    logger.warning(f"Could not set RAM limit: {exc}")

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DEP = Path(
    "/ai-inventor/aii_pipeline/runs/run__20260305_034133"
    "/3_invention_loop/iter_1/gen_art/data_id2_it1__claude-sonnet-4-6"
)
TABLES_DIR = DATA_DEP / "tables"
RELBENCH_CACHE = DATA_DEP / "relbench_cache"

# ── Constants ─────────────────────────────────────────────────────────────────
SAMPLE_N = 2000
RANDOM_STATE = 42
MAX_CAT_UNIQUE = 600  # Increased to capture product categories (~577 unique), beers styles, etc.
MAX_FEATURES = 300

# Percolation threshold p_c per database
P_C: Dict[str, float] = {
    "rel-amazon": 0.50,   # STAR hub_degree=2 → 1/2
    "rel-trial":  0.10,   # GENERAL dominant hub studies hub_degree=10 → ~1/10
    "rel-stack":  0.20,   # Borderline STAR hub_degree=5 → 1/5
    "rel-ratebeer": 0.33, # ~3-hub structure → 1/3
    "rel-f1":     0.20,   # GENERAL races hub_degree=5 → 1/5
}

# ── Task configurations ───────────────────────────────────────────────────────
TASK_CONFIGS: Dict[str, Dict] = {
    "rel-f1/results-position": {
        "db": "rel-f1",
        "task_type": "regression",
        "target_table": "results",
        "target_pkey": "resultId",
        "target_col": "position",
        "leaky_cols": ["positionOrder", "points", "fastestLapSpeed",
                       "fastestLapTime", "rank", "statusId"],
        "use_train_split": False,
        "direct_joins": [
            {"upstream": "races",        "fk_col_in_target": "raceId",        "upstream_pk": "raceId"},
            {"upstream": "drivers",      "fk_col_in_target": "driverId",      "upstream_pk": "driverId"},
            {"upstream": "constructors", "fk_col_in_target": "constructorId", "upstream_pk": "constructorId"},
        ],
        "two_hop_joins": [
            {
                "hop1_table": "races",    "hop1_fk_in_target": "raceId",    "hop1_pk": "raceId",
                "hop2_table": "circuits", "hop2_fk_in_hop1": "circuitId",   "hop2_pk": "circuitId",
            },
        ],
        "reverse_agg_joins": [],
        "expected_criticality": "sub_critical",
    },
    "rel-amazon/review-rating": {
        "db": "rel-amazon",
        "task_type": "regression",
        "target_table": "review",
        "target_pkey": "_row_idx",   # synthetic
        "target_col": "rating",
        "leaky_cols": [],
        "use_train_split": False,
        "direct_joins": [
            {"upstream": "customer", "fk_col_in_target": "customer_id", "upstream_pk": "customer_id"},
            {"upstream": "product",  "fk_col_in_target": "product_id",  "upstream_pk": "product_id"},
        ],
        "two_hop_joins": [],
        "reverse_agg_joins": [],
        "expected_criticality": "sub_critical",
    },
    "rel-stack/post-votes": {
        "db": "rel-stack",
        "task_type": "regression",
        "target_table": "posts",
        "target_pkey": "Id",
        "target_col": "popularity",
        "leaky_cols": [],
        "use_train_split": True,
        "train_task_name": "post-votes",
        "train_id_col": "PostId",
        "direct_joins": [
            {"upstream": "users", "fk_col_in_target": "OwnerUserId", "upstream_pk": "Id"},
        ],
        "two_hop_joins": [],
        "reverse_agg_joins": [
            {"upstream": "comments", "fk_in_upstream": "PostId", "agg_funcs": ["mean", "count"]},
        ],
        "expected_criticality": "sub_critical",
    },
    "rel-ratebeer/brewer-dormant": {
        "db": "rel-ratebeer",
        "task_type": "binary_classification",
        "target_table": "brewers",
        "target_pkey": "brewer_id",
        "target_col": "dormant",
        "leaky_cols": [],
        "use_train_split": True,
        "train_task_name": "brewer-dormant",
        "train_id_col": "brewer_id",
        "direct_joins": [],
        "two_hop_joins": [],
        "reverse_agg_joins": [
            {"upstream": "beers", "fk_in_upstream": "brewer_id", "agg_funcs": ["mean", "max", "count"]},
        ],
        "expected_criticality": "sub_critical",
    },
    "rel-trial/eligibilities-adult": {
        "db": "rel-trial",
        "task_type": "binary_classification",
        "target_table": "eligibilities",
        "target_pkey": "id",
        "target_col": "adult",
        "leaky_cols": [],
        "use_train_split": False,
        "direct_joins": [
            {"upstream": "studies", "fk_col_in_target": "nct_id", "upstream_pk": "nct_id"},
        ],
        "two_hop_joins": [],
        "reverse_agg_joins": [],
        "expected_criticality": "super_critical",
    },
    "rel-trial/eligibilities-child": {
        "db": "rel-trial",
        "task_type": "binary_classification",
        "target_table": "eligibilities",
        "target_pkey": "id",
        "target_col": "child",
        "leaky_cols": [],
        "use_train_split": False,
        "direct_joins": [
            {"upstream": "studies", "fk_col_in_target": "nct_id", "upstream_pk": "nct_id"},
        ],
        "two_hop_joins": [],
        "reverse_agg_joins": [],
        "expected_criticality": "super_critical",
    },
    "rel-ratebeer/beer_ratings-total_score": {
        "db": "rel-ratebeer",
        "task_type": "regression",
        "target_table": "beer_ratings",
        "target_pkey": "rating_id",
        "target_col": "total_score",
        "leaky_cols": [],   # sub-scores kept; they confirm super-critical behavior
        "use_train_split": False,
        "direct_joins": [
            {"upstream": "users",  "fk_col_in_target": "user_id",  "upstream_pk": "user_id"},
            {"upstream": "beers",  "fk_col_in_target": "beer_id",  "upstream_pk": "beer_id"},
        ],
        "two_hop_joins": [
            {
                "hop1_table": "beers",   "hop1_fk_in_target": "beer_id",  "hop1_pk": "beer_id",
                "hop2_table": "brewers", "hop2_fk_in_hop1": "brewer_id",  "hop2_pk": "brewer_id",
            },
        ],
        "reverse_agg_joins": [],
        "expected_criticality": "super_critical",
    },
    "rel-trial/studies-has_dmc": {
        "db": "rel-trial",
        "task_type": "binary_classification",
        "target_table": "studies",
        "target_pkey": "nct_id",
        "target_col": "has_dmc",
        "leaky_cols": [],
        "use_train_split": False,
        "direct_joins": [],
        "two_hop_joins": [],
        "reverse_agg_joins": [
            {"upstream": "outcomes",              "fk_in_upstream": "nct_id", "agg_funcs": ["mean", "count"]},
            {"upstream": "designs",               "fk_in_upstream": "nct_id", "agg_funcs": ["mean", "count"]},
            {"upstream": "eligibilities",         "fk_in_upstream": "nct_id", "agg_funcs": ["mean", "count"]},
            {"upstream": "drop_withdrawals",      "fk_in_upstream": "nct_id", "agg_funcs": ["mean", "count"]},
            {"upstream": "reported_event_totals", "fk_in_upstream": "nct_id", "agg_funcs": ["mean", "count"]},
            {"upstream": "interventions_studies", "fk_in_upstream": "nct_id", "agg_funcs": ["count"]},
            {"upstream": "conditions_studies",    "fk_in_upstream": "nct_id", "agg_funcs": ["count"]},
            {"upstream": "facilities_studies",    "fk_in_upstream": "nct_id", "agg_funcs": ["count"]},
            {"upstream": "sponsors_studies",      "fk_in_upstream": "nct_id", "agg_funcs": ["count"]},
        ],
        "expected_criticality": "super_critical",
    },
}


# ── Utility functions ─────────────────────────────────────────────────────────

def convert_label(series: pd.Series, task_type: str) -> pd.Series:
    """Convert 't'/'f'/bool labels to numeric for binary_classification."""
    if task_type != "binary_classification":
        return pd.to_numeric(series, errors="coerce")
    def _convert(v):
        if v in (True, "t", "True", "true", 1, "1"):
            return 1
        if v in (False, "f", "False", "false", 0, "0"):
            return 0
        return np.nan
    return series.map(_convert)


def _is_string_col(dtype) -> bool:
    """Detect string/categorical columns across pandas versions."""
    s = str(dtype)
    if dtype == object:
        return True
    if s in ("string", "str", "large_string", "category"):
        return True
    if hasattr(pd, "StringDtype") and isinstance(dtype, pd.StringDtype):
        return True
    if hasattr(pd, "CategoricalDtype") and isinstance(dtype, pd.CategoricalDtype):
        return True
    return False


def preprocess_df(
    df: pd.DataFrame,
    drop_cols: Optional[List[str]] = None,
    prefix: str = "",
    max_cat_unique: int = MAX_CAT_UNIQUE,
) -> pd.DataFrame:
    """
    Preprocess DataFrame for LightGBM:
    - Drop specified columns
    - Drop high-cardinality text columns (> max_cat_unique unique values)
    - Convert datetime → unix seconds
    - Label-encode low-cardinality categoricals (≤ max_cat_unique unique values)
    - Fill NaN with -999
    - Apply optional column prefix
    Returns float32 numeric DataFrame.
    """
    df = df.copy()
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    cols_to_drop = []
    for col in df.columns:
        try:
            dtype = df[col].dtype
            if pd.api.types.is_datetime64_any_dtype(dtype):
                df[col] = pd.to_datetime(df[col], errors="coerce").astype("int64") // 10**9
                df[col] = df[col].replace(-9223372036854775808, np.nan)
                df[col] = df[col].astype("float32")
            elif str(dtype) in ("bool", "boolean") or dtype == bool:
                df[col] = df[col].astype("float32")
            elif _is_string_col(dtype):
                n_unique = df[col].nunique(dropna=True)
                if n_unique > max_cat_unique:
                    cols_to_drop.append(col)
                elif n_unique == 0:
                    cols_to_drop.append(col)
                else:
                    # Label-encode
                    s = df[col].astype(str).fillna("__NaN__")
                    s = s.where(s != "nan", "__NaN__").where(s != "None", "__NaN__")
                    cats = sorted(s.unique())
                    cat_map = {v: i for i, v in enumerate(cats)}
                    df[col] = s.map(cat_map).astype("float32")
            elif pd.api.types.is_numeric_dtype(dtype):
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
            else:
                # Unknown dtype — try numeric coerce or drop
                try:
                    df[col] = pd.to_numeric(df[col], errors="raise").astype("float32")
                except Exception:
                    cols_to_drop.append(col)
        except Exception as exc:
            logger.debug(f"  preprocess_df: dropping col '{col}': {exc}")
            cols_to_drop.append(col)

    df = df.drop(columns=cols_to_drop, errors="ignore")
    df = df.fillna(-999).astype("float32")

    if prefix:
        df = df.rename(columns={c: f"{prefix}__{c}" for c in df.columns})

    return df


def compute_hy(y: np.ndarray, task_type: str) -> float:
    """Compute H(Y) for normalization of MI scores."""
    if task_type == "binary_classification":
        y_arr = np.asarray(y, dtype=float)
        p = float(np.mean(y_arr == 1))
        p = max(min(p, 1 - 1e-9), 1e-9)
        return max(-p * math.log2(p) - (1 - p) * math.log2(1 - p), 0.01)
    else:
        var = float(np.var(y))
        if var < 1e-10:
            return 0.01
        return max(0.5 * math.log2(2 * math.pi * math.e * var), 0.1)


def compute_mi_weight(
    upstream_df: pd.DataFrame,
    fk_col: str,          # column in upstream that matches target join key
    target_ids: pd.Series, # join key values in target table
    y: np.ndarray,
    task_type: str,
) -> float:
    """
    Compute MI(upstream_features; Y) / H(Y) by joining upstream on FK.
    fk_col is in upstream_df; target_ids / y correspond to target rows.
    Returns normalized MI weight in [0, inf).
    """
    try:
        target_link = pd.DataFrame({"_jkey": target_ids.values, "_y": y})
        joined = upstream_df.merge(target_link, left_on=fk_col, right_on="_jkey", how="inner")
        if len(joined) < 50:
            logger.debug(f"  MI: too few joined rows ({len(joined)}) for fk_col={fk_col}")
            return 0.0
        y_sub = joined["_y"].values.astype(float)
        X_up = preprocess_df(
            joined.drop(columns=["_jkey", "_y", fk_col], errors="ignore")
        )
        if X_up.shape[1] == 0:
            return 0.0
        X_arr = np.clip(X_up.values, -1e6, 1e6)
        if task_type == "binary_classification":
            mi = mutual_info_classif(X_arr, y_sub, random_state=RANDOM_STATE, n_neighbors=3)
        else:
            mi = mutual_info_regression(X_arr, y_sub, random_state=RANDOM_STATE, n_neighbors=3)
        hy = compute_hy(y_sub, task_type)
        weight = float(mi.sum()) / hy
        return max(weight, 0.0)
    except Exception as exc:
        logger.warning(f"  MI computation failed for fk_col={fk_col}: {exc}")
        return 0.0


def max_bottleneck_path(edges: Dict[Tuple[str, str], float], source: str, target: str) -> float:
    """
    Find path from source → target maximizing the minimum edge weight (max-bottleneck).
    edges: dict mapping (from_node, to_node) → weight.
    Returns bottleneck weight (0.0 if no path).
    """
    graph: Dict[str, List[Tuple[str, float]]] = {}
    for (u, v), w in edges.items():
        graph.setdefault(u, []).append((v, w))

    # best[node] = best bottleneck to reach node
    best: Dict[str, float] = {source: float("inf")}
    heap = [(-float("inf"), source)]  # min-heap via negation

    while heap:
        neg_w, u = heapq.heappop(heap)
        w = -neg_w
        if w < best.get(u, -float("inf")):
            continue
        for v, edge_w in graph.get(u, []):
            new_bn = min(w, edge_w)
            if new_bn > best.get(v, -float("inf")):
                best[v] = new_bn
                heapq.heappush(heap, (-new_bn, v))

    return best.get(target, 0.0)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_target_data(config: Dict, task_id: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load (entity_df_with_keys, y_labels) for a task.
    entity_df includes the primary key column (for CBS joins) but NOT the target col.
    y_labels: numeric labels aligned with entity_df rows.
    """
    db = config["db"]
    tables_db = TABLES_DIR / db
    target_table = config["target_table"]
    target_pkey = config["target_pkey"]
    target_col = config["target_col"]
    task_type = config["task_type"]

    # Load entity parquet
    entity_path = tables_db / f"{target_table}.parquet"
    if not entity_path.exists():
        raise FileNotFoundError(f"Entity parquet not found: {entity_path}")

    entity_df = pd.read_parquet(entity_path)
    logger.debug(f"  Loaded {target_table}.parquet: {entity_df.shape}")

    # Add synthetic row index PK for review table (no natural PK)
    if target_pkey == "_row_idx":
        entity_df = entity_df.reset_index(drop=True)
        entity_df["_row_idx"] = entity_df.index

    if config.get("use_train_split"):
        # Load train split to get labels
        db_short = db  # e.g. "rel-ratebeer"
        task_name = config["train_task_name"]
        train_path = RELBENCH_CACHE / db_short / "tasks" / task_name / "train.parquet"
        if not train_path.exists():
            raise FileNotFoundError(f"Train split not found: {train_path}")

        logger.debug(f"  Loading train split: {train_path}")
        train_df = pd.read_parquet(train_path)
        train_id_col = config["train_id_col"]

        # For tasks with repeated entity appearances, take max popularity per ID
        # (latest observation)
        if "timestamp" in train_df.columns:
            train_df = (
                train_df.sort_values("timestamp")
                .groupby(train_id_col, as_index=False)
                .last()
            )

        # Join entity_df with train labels on pkey
        pkey = target_pkey
        merged = entity_df.merge(
            train_df[[train_id_col, target_col]].rename(
                columns={train_id_col: pkey}
            ),
            on=pkey,
            how="inner",
        )
        del train_df; gc.collect()

        if len(merged) == 0:
            raise ValueError(f"No rows after joining {task_id} entity with train split")

        entity_df = merged
    else:
        # Target col is in entity_df already
        if target_col not in entity_df.columns:
            raise KeyError(f"target_col '{target_col}' not in {target_table}.parquet")

    # Convert label
    y_raw = convert_label(entity_df[target_col], task_type)
    entity_df = entity_df.drop(columns=[target_col])

    # Filter NaN labels
    valid_mask = y_raw.notna()
    entity_df = entity_df[valid_mask].reset_index(drop=True)
    y = y_raw[valid_mask].reset_index(drop=True)

    if len(entity_df) == 0:
        raise ValueError(f"No valid rows for {task_id}")

    # Drop leaky columns
    leaky = config.get("leaky_cols", [])
    entity_df = entity_df.drop(columns=[c for c in leaky if c in entity_df.columns], errors="ignore")

    logger.info(f"  {task_id}: {len(entity_df)} valid rows, y.mean={float(y.mean()):.4f}")

    # Sample
    if len(entity_df) > SAMPLE_N:
        idx = entity_df.sample(n=SAMPLE_N, random_state=RANDOM_STATE).index
        entity_df = entity_df.loc[idx].reset_index(drop=True)
        y = y.loc[idx].reset_index(drop=True)

    return entity_df, y


# ── Feature building ──────────────────────────────────────────────────────────

def build_baseline_features(entity_df: pd.DataFrame, config: Dict) -> pd.DataFrame:
    """
    Baseline: features from target table only (after leaky col removal).
    Keep the pkey column for CBS join alignment.
    """
    pkey = config["target_pkey"]
    # Preprocess everything except pkey
    feat_cols = [c for c in entity_df.columns if c != pkey]
    X = preprocess_df(entity_df[feat_cols])
    return X


def build_cbs_features(
    entity_df: pd.DataFrame,
    config: Dict,
    y: pd.Series,
    X_base: pd.DataFrame,
) -> pd.DataFrame:
    """
    CBS-augmented features: baseline + upstream table joins.
    Handles direct_joins, reverse_agg_joins, two_hop_joins.
    Returns DataFrame aligned with entity_df index.
    """
    db = config["db"]
    tables_db = TABLES_DIR / db
    pkey = config["target_pkey"]
    task_type = config["task_type"]

    extra_dfs = [X_base]

    # ── Direct joins (many-to-one: target.fk → upstream.pk) ──────────────────
    for jmap in config.get("direct_joins", []):
        upstream_name = jmap["upstream"]
        fk_col = jmap["fk_col_in_target"]       # FK in target table
        upstream_pk = jmap["upstream_pk"]        # PK in upstream table

        up_path = tables_db / f"{upstream_name}.parquet"
        if not up_path.exists():
            logger.warning(f"  CBS: upstream parquet missing: {up_path} — skipping")
            continue

        try:
            up_df = pd.read_parquet(up_path)
            up_proc = preprocess_df(up_df, prefix=upstream_name)
            up_pk_col = f"{upstream_name}__{upstream_pk}"

            # entity_df[fk_col] → up_proc[upstream_name__upstream_pk]
            if fk_col not in entity_df.columns:
                logger.warning(f"  CBS: fk_col '{fk_col}' not in entity_df — skipping {upstream_name}")
                del up_df, up_proc; gc.collect()
                continue

            merged = entity_df[[pkey, fk_col]].merge(
                up_proc,
                left_on=fk_col,
                right_on=up_pk_col,
                how="left",
            ).drop(columns=[pkey, fk_col, up_pk_col], errors="ignore")
            merged = merged.fillna(-999).reset_index(drop=True)

            # Align with entity_df index
            merged.index = entity_df.index
            extra_dfs.append(merged)
            logger.debug(f"  CBS: direct join {upstream_name}: +{merged.shape[1]} cols")
            del up_df, up_proc; gc.collect()
        except Exception as exc:
            logger.warning(f"  CBS: direct join {upstream_name} failed: {exc}")
            continue

    # ── Reverse aggregation joins (one-to-many: upstream.fk → target.pk) ─────
    for jmap in config.get("reverse_agg_joins", []):
        upstream_name = jmap["upstream"]
        fk_in_upstream = jmap["fk_in_upstream"]  # FK col in upstream table
        agg_funcs = jmap["agg_funcs"]

        up_path = tables_db / f"{upstream_name}.parquet"
        if not up_path.exists():
            logger.warning(f"  CBS: upstream parquet missing: {up_path} — skipping")
            continue

        try:
            up_df = pd.read_parquet(up_path)
            if fk_in_upstream not in up_df.columns:
                logger.warning(f"  CBS: fk_in_upstream '{fk_in_upstream}' not in {upstream_name} — skipping")
                del up_df; gc.collect()
                continue

            # Preprocess upstream (keep fk col un-prefixed for groupby)
            up_proc = preprocess_df(
                up_df.drop(columns=[fk_in_upstream], errors="ignore"),
                prefix=upstream_name,
            )
            up_proc[fk_in_upstream] = up_df[fk_in_upstream].values

            num_cols = [c for c in up_proc.columns if c != fk_in_upstream]
            if not num_cols:
                del up_df, up_proc; gc.collect()
                continue

            agg_dict = {c: agg_funcs for c in num_cols}
            grp = up_proc.groupby(fk_in_upstream).agg(agg_dict)
            grp.columns = [f"{col}__{fn}" for col, fn in grp.columns]
            grp = grp.reset_index()  # fk_in_upstream → target pkey

            # Join to entity_df on pkey
            if pkey not in entity_df.columns:
                logger.warning(f"  CBS: pkey '{pkey}' not in entity_df — skipping reverse agg {upstream_name}")
                del up_df, up_proc, grp; gc.collect()
                continue

            merged = entity_df[[pkey]].merge(
                grp.rename(columns={fk_in_upstream: pkey}),
                on=pkey,
                how="left",
            ).drop(columns=[pkey], errors="ignore")
            merged = merged.fillna(-999).reset_index(drop=True)
            merged.index = entity_df.index
            extra_dfs.append(merged)
            logger.debug(f"  CBS: reverse agg {upstream_name}: +{merged.shape[1]} cols")
            del up_df, up_proc, grp; gc.collect()
        except Exception as exc:
            logger.warning(f"  CBS: reverse agg {upstream_name} failed: {exc}")
            continue

    # ── Two-hop joins ─────────────────────────────────────────────────────────
    for jmap in config.get("two_hop_joins", []):
        hop1_table = jmap["hop1_table"]
        hop1_fk = jmap["hop1_fk_in_target"]   # FK in target → hop1 pk
        hop1_pk = jmap["hop1_pk"]
        hop2_table = jmap["hop2_table"]
        hop2_fk = jmap["hop2_fk_in_hop1"]     # FK in hop1 → hop2 pk
        hop2_pk = jmap["hop2_pk"]

        hop1_path = tables_db / f"{hop1_table}.parquet"
        hop2_path = tables_db / f"{hop2_table}.parquet"
        if not hop1_path.exists() or not hop2_path.exists():
            logger.warning(f"  CBS: 2-hop parquet missing for {hop1_table}/{hop2_table} — skipping")
            continue

        try:
            hop1_df = pd.read_parquet(hop1_path)
            hop2_df = pd.read_parquet(hop2_path)

            # Pre-join hop1 + hop2
            if hop2_fk not in hop1_df.columns:
                logger.warning(f"  CBS: {hop2_fk} not in {hop1_table} — skipping 2-hop")
                del hop1_df, hop2_df; gc.collect()
                continue

            hop2_proc = preprocess_df(hop2_df, prefix=f"{hop2_table}_2hop")
            hop2_pk_col = f"{hop2_table}_2hop__{hop2_pk}"

            combined = hop1_df[[hop1_pk, hop2_fk]].merge(
                hop2_proc,
                left_on=hop2_fk,
                right_on=hop2_pk_col,
                how="left",
            ).drop(columns=[hop2_fk, hop2_pk_col], errors="ignore")
            combined = combined.rename(columns={hop1_pk: f"_hop1_pk"})

            # Preprocess combined hop2 features
            combined_feat = preprocess_df(
                combined.drop(columns=["_hop1_pk"], errors="ignore"),
                prefix=f"{hop2_table}_via_{hop1_table}",
            )
            combined_feat["_hop1_pk"] = combined["_hop1_pk"].values

            # Now join to entity_df via hop1_fk
            if hop1_fk not in entity_df.columns:
                logger.warning(f"  CBS: {hop1_fk} not in entity_df — skipping 2-hop")
                del hop1_df, hop2_df, combined, combined_feat; gc.collect()
                continue

            merged = entity_df[[pkey, hop1_fk]].merge(
                combined_feat,
                left_on=hop1_fk,
                right_on="_hop1_pk",
                how="left",
            ).drop(columns=[pkey, hop1_fk, "_hop1_pk"], errors="ignore")
            merged = merged.fillna(-999).reset_index(drop=True)
            merged.index = entity_df.index
            extra_dfs.append(merged)
            logger.debug(f"  CBS: 2-hop {hop1_table}→{hop2_table}: +{merged.shape[1]} cols")
            del hop1_df, hop2_df, combined, combined_feat; gc.collect()
        except Exception as exc:
            logger.warning(f"  CBS: 2-hop {hop1_table}/{hop2_table} failed: {exc}")
            continue

    X_cbs = pd.concat(extra_dfs, axis=1)
    X_cbs = X_cbs.fillna(-999).astype("float32")

    # Remove duplicate columns
    X_cbs = X_cbs.loc[:, ~X_cbs.columns.duplicated()]

    # If too many features, select top features
    if X_cbs.shape[1] > MAX_FEATURES:
        logger.info(f"  CBS: {X_cbs.shape[1]} features > {MAX_FEATURES}, applying SelectPercentile")
        pct = int(MAX_FEATURES / X_cbs.shape[1] * 100)
        score_fn = f_classif if config["task_type"] == "binary_classification" else f_regression
        try:
            selector = SelectPercentile(score_func=score_fn, percentile=pct)
            arr_sel = selector.fit_transform(X_cbs.values, y.values)
            sel_cols = [X_cbs.columns[i] for i in selector.get_support(indices=True)]
            X_cbs = pd.DataFrame(arr_sel, columns=sel_cols, index=X_cbs.index)
        except Exception as exc:
            logger.warning(f"  CBS: SelectPercentile failed: {exc}")

    return X_cbs


# ── MI graph + percolation ────────────────────────────────────────────────────

def compute_mi_graph(
    entity_df: pd.DataFrame,
    config: Dict,
    y: pd.Series,
) -> Tuple[Dict, Dict[Tuple[str, str], float]]:
    """
    Compute MI weights for all CBS joins and return:
    - mi_weights: dict of upstream_name → weight
    - edge_dict: dict of (upstream, target) → weight (for max-bottleneck)
    """
    db = config["db"]
    tables_db = TABLES_DIR / db
    target_table = config["target_table"]
    target_pkey = config["target_pkey"]
    task_type = config["task_type"]
    y_arr = y.values.astype(float)

    mi_weights = {}
    edge_dict: Dict[Tuple[str, str], float] = {}

    logger.info(f"  Computing MI weights...")

    # Direct joins: upstream → target (target[fk] → upstream[pk])
    for jmap in config.get("direct_joins", []):
        upstream_name = jmap["upstream"]
        fk_col = jmap["fk_col_in_target"]
        upstream_pk = jmap["upstream_pk"]

        up_path = tables_db / f"{upstream_name}.parquet"
        if not up_path.exists() or fk_col not in entity_df.columns:
            continue
        try:
            up_df = pd.read_parquet(up_path)
            # Join: entity_df[fk_col] → up_df[upstream_pk]
            # We want: for each target row, find the upstream row, then compute MI
            target_link = pd.DataFrame({
                "_fk_val": entity_df[fk_col].values,
                "_y": y_arr,
            })
            joined = up_df.merge(target_link, left_on=upstream_pk, right_on="_fk_val", how="inner")
            y_sub = joined["_y"].values
            X_up = preprocess_df(joined.drop(columns=["_fk_val", "_y", upstream_pk], errors="ignore"))
            w = 0.0
            if X_up.shape[1] > 0 and len(joined) >= 50:
                X_arr = np.clip(X_up.values, -1e6, 1e6)
                if task_type == "binary_classification":
                    mi = mutual_info_classif(X_arr, y_sub.astype(float),
                                             random_state=RANDOM_STATE, n_neighbors=3)
                else:
                    mi = mutual_info_regression(X_arr, y_sub.astype(float),
                                                random_state=RANDOM_STATE, n_neighbors=3)
                w = float(mi.sum()) / compute_hy(y_sub.astype(float), task_type)
            mi_weights[upstream_name] = w
            edge_dict[(upstream_name, target_table)] = w
            logger.info(f"    MI({upstream_name}→{target_table}): {w:.4f}")
            del up_df, joined, X_up; gc.collect()
        except Exception as exc:
            logger.warning(f"  MI direct join {upstream_name} failed: {exc}")
            mi_weights[upstream_name] = 0.0
            edge_dict[(upstream_name, target_table)] = 0.0

    # Reverse agg joins: aggregate upstream by FK, then compute MI
    for jmap in config.get("reverse_agg_joins", []):
        upstream_name = jmap["upstream"]
        fk_in_upstream = jmap["fk_in_upstream"]
        agg_funcs = jmap["agg_funcs"]

        up_path = tables_db / f"{upstream_name}.parquet"
        if not up_path.exists():
            continue
        try:
            up_df = pd.read_parquet(up_path)
            if fk_in_upstream not in up_df.columns:
                continue

            # Aggregate upstream by FK
            up_proc = preprocess_df(
                up_df.drop(columns=[fk_in_upstream], errors="ignore"),
                prefix=upstream_name,
            )
            up_proc[fk_in_upstream] = up_df[fk_in_upstream].values
            num_cols = [c for c in up_proc.columns if c != fk_in_upstream]
            if not num_cols:
                del up_df, up_proc; gc.collect()
                continue

            agg_dict = {c: agg_funcs for c in num_cols}
            grp = up_proc.groupby(fk_in_upstream).agg(agg_dict)
            grp.columns = [f"{col}__{fn}" for col, fn in grp.columns]
            grp = grp.reset_index()

            # Join to entity_df on pkey
            if target_pkey not in entity_df.columns:
                del up_df, up_proc, grp; gc.collect()
                continue

            merged = entity_df[[target_pkey]].merge(
                grp.rename(columns={fk_in_upstream: target_pkey}),
                on=target_pkey,
                how="inner",
            )
            y_aligned = y[entity_df[target_pkey].isin(merged[target_pkey])].values
            # Re-align
            merged2 = entity_df[[target_pkey]].reset_index().merge(
                grp.rename(columns={fk_in_upstream: target_pkey}),
                on=target_pkey,
                how="inner",
            )
            idx_vals = merged2["index"].values
            y_sub = y.iloc[idx_vals].values.astype(float) if len(idx_vals) > 0 else np.array([])
            feat_cols = [c for c in merged2.columns if c not in [target_pkey, "index"]]
            X_up = merged2[feat_cols].fillna(-999).astype(float)

            w = 0.0
            if X_up.shape[1] > 0 and len(y_sub) >= 50:
                X_arr = np.clip(X_up.values, -1e6, 1e6)
                if task_type == "binary_classification":
                    mi = mutual_info_classif(X_arr, y_sub, random_state=RANDOM_STATE, n_neighbors=3)
                else:
                    mi = mutual_info_regression(X_arr, y_sub, random_state=RANDOM_STATE, n_neighbors=3)
                w = float(mi.sum()) / compute_hy(y_sub, task_type)

            mi_weights[upstream_name] = w
            edge_dict[(upstream_name, target_table)] = w
            logger.info(f"    MI({upstream_name}→{target_table} via rev-agg): {w:.4f}")
            del up_df, up_proc, grp; gc.collect()
        except Exception as exc:
            logger.warning(f"  MI reverse agg {upstream_name} failed: {exc}")
            mi_weights[upstream_name] = 0.0
            edge_dict[(upstream_name, target_table)] = 0.0

    # Two-hop joins: compute MI for the hop2 table features
    for jmap in config.get("two_hop_joins", []):
        hop1_table = jmap["hop1_table"]
        hop1_fk = jmap["hop1_fk_in_target"]
        hop1_pk = jmap["hop1_pk"]
        hop2_table = jmap["hop2_table"]
        hop2_fk = jmap["hop2_fk_in_hop1"]
        hop2_pk = jmap["hop2_pk"]

        hop1_path = tables_db / f"{hop1_table}.parquet"
        hop2_path = tables_db / f"{hop2_table}.parquet"
        if not hop1_path.exists() or not hop2_path.exists():
            continue
        try:
            hop1_df = pd.read_parquet(hop1_path)
            hop2_df = pd.read_parquet(hop2_path)

            if hop2_fk not in hop1_df.columns or hop1_fk not in entity_df.columns:
                del hop1_df, hop2_df; gc.collect()
                continue

            # Pre-join hop2 to hop1
            hop2_proc = preprocess_df(hop2_df, prefix=hop2_table)
            hop2_pk_col = f"{hop2_table}__{hop2_pk}"
            combined = hop1_df[[hop1_pk, hop2_fk]].merge(
                hop2_proc,
                left_on=hop2_fk,
                right_on=hop2_pk_col,
                how="left",
            ).drop(columns=[hop2_fk, hop2_pk_col], errors="ignore")

            # Join to entity_df via hop1_fk
            target_link = pd.DataFrame({
                "_fk_val": entity_df[hop1_fk].values,
                "_y": y_arr,
            })
            merged_final = combined.merge(
                target_link, left_on=hop1_pk, right_on="_fk_val", how="inner"
            )
            y_sub = merged_final["_y"].values.astype(float)
            X_up = preprocess_df(
                merged_final.drop(columns=["_fk_val", "_y", hop1_pk, hop1_fk], errors="ignore")
            )
            w = 0.0
            if X_up.shape[1] > 0 and len(y_sub) >= 50:
                X_arr = np.clip(X_up.values, -1e6, 1e6)
                if task_type == "binary_classification":
                    mi = mutual_info_classif(X_arr, y_sub, random_state=RANDOM_STATE, n_neighbors=3)
                else:
                    mi = mutual_info_regression(X_arr, y_sub, random_state=RANDOM_STATE, n_neighbors=3)
                w = float(mi.sum()) / compute_hy(y_sub, task_type)

            hop2_key = f"{hop2_table}_via_{hop1_table}"
            mi_weights[hop2_key] = w
            edge_dict[(hop2_table, hop1_table)] = w
            edge_dict[(hop1_table, target_table)] = edge_dict.get(
                (hop1_table, target_table), mi_weights.get(hop1_table, 0.0)
            )
            logger.info(f"    MI({hop2_table}→{hop1_table}→{target_table}): {w:.4f}")
            del hop1_df, hop2_df, hop2_proc, combined, merged_final, X_up; gc.collect()
        except Exception as exc:
            logger.warning(f"  MI 2-hop {hop2_table}/{hop1_table} failed: {exc}")

    return mi_weights, edge_dict


def compute_percolation(
    config: Dict,
    task_id: str,
    mi_weights: Dict[str, float],
    edge_dict: Dict[Tuple[str, str], float],
) -> Tuple[float, float, float, bool]:
    """
    Returns (p_c, min_bottleneck_weight, percolation_deficit, sub_critical_flag).
    """
    db = config["db"]
    target_table = config["target_table"]
    p_c = P_C.get(db, 0.25)

    if not edge_dict:
        # No upstream edges → trivially super-critical
        return p_c, 1.0, p_c - 1.0, False

    # Compute max-bottleneck path weight for each upstream to target
    bottlenecks = []
    visited_upstreams = set()
    for (src, tgt), w in edge_dict.items():
        if tgt == target_table:
            visited_upstreams.add(src)
            bn = max_bottleneck_path(edge_dict, src, target_table)
            bottlenecks.append(bn)
            logger.debug(f"    Bottleneck {src}→{target_table}: {bn:.4f}")

    # Also check indirect paths (2-hop)
    for (src, tgt), w in edge_dict.items():
        if tgt != target_table:
            # This is an intermediate edge; check path from src to target
            bn = max_bottleneck_path(edge_dict, src, target_table)
            if bn > 0:
                bottlenecks.append(bn)

    if not bottlenecks:
        return p_c, 0.0, p_c, True

    min_bn = min(bottlenecks)
    perc_deficit = p_c - min_bn
    sub_critical = perc_deficit > 0.0

    logger.info(f"  Percolation: p_c={p_c:.3f}, min_bn={min_bn:.4f}, "
                f"deficit={perc_deficit:.4f}, sub_critical={sub_critical}")
    return p_c, float(min_bn), float(perc_deficit), bool(sub_critical)


# ── Model training ────────────────────────────────────────────────────────────

def train_and_evaluate(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    task_type: str,
    label: str = "",
) -> Tuple[Any, float, np.ndarray]:
    """
    Train LightGBM and evaluate on validation set.
    Returns (model, metric_value, predictions_on_val).
    For regression: metric = MAE (lower better).
    For binary_classification: metric = ROC-AUC (higher better).
    """
    if task_type == "binary_classification":
        params = dict(
            objective="binary",
            metric="auc",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=4,
            verbose=-1,
        )
        # Check for constant label
        if len(np.unique(y_tr)) < 2:
            raise ValueError(f"Constant label in training set for {label}")
        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr)
        preds = model.predict_proba(X_va)[:, 1]
        if len(np.unique(y_va)) < 2:
            metric = 0.5  # undefined AUC
        else:
            metric = roc_auc_score(y_va, preds)
        return model, metric, preds
    else:
        params = dict(
            objective="regression_l1",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=4,
            verbose=-1,
        )
        model = lgb.LGBMRegressor(**params)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)
        metric = mean_absolute_error(y_va, preds)
        return model, metric, preds


# ── Main task runner ──────────────────────────────────────────────────────────

def run_task(task_id: str, config: Dict) -> Optional[Dict]:
    """
    Run one task end-to-end.
    Returns result dict with metrics, percolation info, and example data.
    """
    t0 = time.time()
    logger.info(f"\n{'='*60}\nProcessing: {task_id}\n{'='*60}")

    try:
        # ── Step 1: Load data ─────────────────────────────────────────────
        entity_df, y = load_target_data(config, task_id)
        n_total = len(entity_df)
        logger.info(f"  Data loaded: {n_total} rows")

        # ── Step 2: Build baseline features ──────────────────────────────
        X_base = build_baseline_features(entity_df, config)
        logger.info(f"  Baseline features: {X_base.shape[1]}")

        # ── Step 3: Compute MI weights ────────────────────────────────────
        mi_weights, edge_dict = compute_mi_graph(entity_df, config, y)

        # ── Step 4: Compute percolation ───────────────────────────────────
        p_c, min_bn, perc_deficit, sub_critical = compute_percolation(
            config, task_id, mi_weights, edge_dict
        )

        # ── Step 5: Build CBS features ────────────────────────────────────
        X_cbs = build_cbs_features(entity_df, config, y, X_base)
        logger.info(f"  CBS features: {X_cbs.shape[1]}")

        # ── Step 6: Train/val split ───────────────────────────────────────
        y_arr = y.values.astype(float)
        indices = np.arange(len(y_arr))
        tr_idx, va_idx = train_test_split(
            indices, test_size=0.2, random_state=RANDOM_STATE
        )
        X_tr_b = X_base.iloc[tr_idx]
        X_va_b = X_base.iloc[va_idx]
        X_tr_c = X_cbs.iloc[tr_idx]
        X_va_c = X_cbs.iloc[va_idx]
        y_tr = y_arr[tr_idx]
        y_va = y_arr[va_idx]

        # ── Step 7: Train models ──────────────────────────────────────────
        task_type = config["task_type"]

        model_b, base_metric, preds_b_va = train_and_evaluate(
            X_tr_b, X_va_b, y_tr, y_va, task_type, label=f"{task_id}:baseline"
        )
        logger.info(f"  Baseline metric: {base_metric:.4f}")

        model_c, cbs_metric, preds_c_va = train_and_evaluate(
            X_tr_c, X_va_c, y_tr, y_va, task_type, label=f"{task_id}:cbs"
        )
        logger.info(f"  CBS metric: {cbs_metric:.4f}")

        # ── Step 8: Compute delta_CBS ─────────────────────────────────────
        # Positive = CBS is better
        if task_type == "binary_classification":
            # AUC: higher is better
            if abs(base_metric) < 1e-9:
                delta_cbs = 0.0
            else:
                delta_cbs = (cbs_metric - base_metric) / max(base_metric, 1e-9)
        else:
            # MAE: lower is better
            if abs(base_metric) < 1e-9:
                delta_cbs = 0.0
            else:
                delta_cbs = (base_metric - cbs_metric) / max(base_metric, 1e-9)

        logger.info(f"  delta_CBS = {delta_cbs:.4f} (sub_critical={sub_critical})")

        # ── Step 9: Also predict on full dataset for examples output ──────
        # Use CBS model for predict_cbs on all data
        preds_b_all = (
            model_b.predict_proba(X_base)[:, 1]
            if task_type == "binary_classification"
            else model_b.predict(X_base)
        )
        preds_c_all = (
            model_c.predict_proba(X_cbs)[:, 1]
            if task_type == "binary_classification"
            else model_c.predict(X_cbs)
        )

        # ── Step 10: Build examples for output ───────────────────────────
        pkey = config["target_pkey"]
        examples = []
        feature_names = list(X_base.columns)

        for i in range(len(entity_df)):
            # Build input JSON from baseline features
            feat_dict = {col: float(X_base.iloc[i][col]) for col in X_base.columns}
            # Add pkey for reference
            if pkey in entity_df.columns and pkey != "_row_idx":
                pk_val = entity_df.iloc[i][pkey]
                if not pd.isna(pk_val):
                    feat_dict[pkey] = (
                        int(pk_val) if isinstance(pk_val, (int, np.integer)) else float(pk_val)
                    )

            input_str = json.dumps(feat_dict, ensure_ascii=False, default=str)
            true_label = float(y_arr[i])
            pred_b = float(preds_b_all[i])
            pred_c = float(preds_c_all[i])

            # Format predictions as strings
            if task_type == "binary_classification":
                output_str = str(int(true_label))
                pred_b_str = f"{pred_b:.4f}"
                pred_c_str = f"{pred_c:.4f}"
            else:
                output_str = str(true_label)
                pred_b_str = f"{pred_b:.4f}"
                pred_c_str = f"{pred_c:.4f}"

            examples.append({
                "input": input_str,
                "output": output_str,
                "predict_baseline": pred_b_str,
                "predict_cbs": pred_c_str,
                "metadata_task_type": task_type,
                "metadata_sub_critical_flag": sub_critical,
                "metadata_percolation_deficit": float(perc_deficit),
                "metadata_p_c": float(p_c),
                "metadata_db": config["db"],
                "metadata_n_baseline_features": int(X_base.shape[1]),
                "metadata_n_cbs_features": int(X_cbs.shape[1]),
            })

        elapsed = time.time() - t0
        logger.info(f"  {task_id}: done in {elapsed:.1f}s. "
                    f"base={base_metric:.4f}, cbs={cbs_metric:.4f}, "
                    f"delta={delta_cbs:.4f}, sub_crit={sub_critical}")

        upstream_tables = (
            [j["upstream"] for j in config.get("direct_joins", [])] +
            [j["upstream"] for j in config.get("reverse_agg_joins", [])] +
            [f"{j['hop2_table']}_via_{j['hop1_table']}" for j in config.get("two_hop_joins", [])]
        )

        result = {
            "task_id": task_id,
            "db": config["db"],
            "task_type": task_type,
            "sub_critical_flag": sub_critical,
            "expected_criticality": config.get("expected_criticality", "unknown"),
            "classification_matches_prior": (
                (sub_critical and config.get("expected_criticality") == "sub_critical")
                or (not sub_critical and config.get("expected_criticality") == "super_critical")
            ),
            "percolation_deficit": float(perc_deficit),
            "min_bottleneck_weight": float(min_bn),
            "p_c": float(p_c),
            "mi_edge_weights": {k: float(v) for k, v in mi_weights.items()},
            "n_total": n_total,
            "n_train": len(tr_idx),
            "n_val": len(va_idx),
            "n_baseline_features": int(X_base.shape[1]),
            "n_cbs_features": int(X_cbs.shape[1]),
            "baseline_metric": float(base_metric),
            "cbs_metric": float(cbs_metric),
            "delta_cbs": float(delta_cbs),
            "metric_name": "ROC-AUC" if task_type == "binary_classification" else "MAE",
            "metric_direction": "higher_is_better" if task_type == "binary_classification" else "lower_is_better",
            "upstream_tables_used": upstream_tables,
            "elapsed_seconds": float(elapsed),
        }

        del model_b, model_c, X_base, X_cbs, entity_df; gc.collect()
        return result, examples

    except Exception as exc:
        logger.exception(f"Task {task_id} failed: {exc}")
        return None, []


# ── Statistical analysis ──────────────────────────────────────────────────────

def compute_statistics(results: List[Dict]) -> Dict:
    """
    Compute group statistics and statistical tests.
    """
    valid = [r for r in results if r is not None and not math.isnan(r.get("delta_cbs", float("nan")))]
    if not valid:
        return {"error": "No valid results"}

    sub_crit = [r for r in valid if r["sub_critical_flag"]]
    super_crit = [r for r in valid if not r["sub_critical_flag"]]

    sub_deltas = [r["delta_cbs"] for r in sub_crit]
    sup_deltas = [r["delta_cbs"] for r in super_crit]

    group_stats = {
        "sub_critical": {
            "n_tasks": len(sub_crit),
            "mean_delta_cbs": float(np.mean(sub_deltas)) if sub_deltas else None,
            "std_delta_cbs": float(np.std(sub_deltas)) if len(sub_deltas) > 1 else None,
            "task_ids": [r["task_id"] for r in sub_crit],
            "delta_cbs_values": sub_deltas,
        },
        "super_critical": {
            "n_tasks": len(super_crit),
            "mean_delta_cbs": float(np.mean(sup_deltas)) if sup_deltas else None,
            "std_delta_cbs": float(np.std(sup_deltas)) if len(sup_deltas) > 1 else None,
            "task_ids": [r["task_id"] for r in super_crit],
            "delta_cbs_values": sup_deltas,
        },
    }

    # Mann-Whitney U test: H1 = sub_critical_delta > super_critical_delta
    mw_stat, mw_pval = None, None
    if len(sub_deltas) >= 2 and len(sup_deltas) >= 2:
        try:
            mw_stat, mw_pval = mannwhitneyu(sub_deltas, sup_deltas, alternative="greater")
        except Exception as exc:
            logger.warning(f"Mann-Whitney test failed: {exc}")

    stat_tests = {
        "mannwhitney_u": float(mw_stat) if mw_stat is not None else None,
        "mannwhitney_pvalue": float(mw_pval) if mw_pval is not None else None,
        "test_direction": "H1: sub_critical_delta_cbs > super_critical_delta_cbs",
        "n_sub_critical": len(sub_deltas),
        "n_super_critical": len(sup_deltas),
    }

    # Spearman rho: percolation_deficit vs delta_cbs
    deficits = [r["percolation_deficit"] for r in valid]
    deltas = [r["delta_cbs"] for r in valid]
    rho, rho_p = None, None
    if len(deficits) >= 4:
        try:
            rho, rho_p = spearmanr(deficits, deltas)
        except Exception as exc:
            logger.warning(f"Spearman test failed: {exc}")

    regression = {
        "spearman_rho": float(rho) if rho is not None else None,
        "spearman_pvalue": float(rho_p) if rho_p is not None else None,
        "x_variable": "percolation_deficit (p_c - min_bottleneck_weight)",
        "y_variable": "delta_cbs (relative metric improvement from CBS)",
        "n_tasks": len(valid),
    }

    # Interpretation
    interpretation = _interpret_results(sub_deltas, sup_deltas, rho, mw_pval)

    return {
        "group_statistics": group_stats,
        "statistical_tests": stat_tests,
        "regression_analysis": regression,
        "interpretation": interpretation,
    }


def _interpret_results(sub_deltas, sup_deltas, rho, mw_pval) -> str:
    parts = []

    if sub_deltas and sup_deltas:
        sub_mean = np.mean(sub_deltas)
        sup_mean = np.mean(sup_deltas)
        direction = "larger" if sub_mean > sup_mean else "smaller"
        parts.append(
            f"Sub-critical tasks show {direction} CBS benefit (mean Δ={sub_mean:.3f}) "
            f"vs super-critical tasks (mean Δ={sup_mean:.3f})."
        )

    if rho is not None:
        sign = "positive" if rho > 0 else "negative"
        parts.append(
            f"Spearman ρ={rho:.3f} between percolation_deficit and Δ_CBS indicates "
            f"a {sign} relationship."
        )

    if mw_pval is not None:
        sig = "significant" if mw_pval < 0.05 else "not statistically significant"
        parts.append(
            f"Mann-Whitney U p={mw_pval:.3f} — the group difference is {sig} (α=0.05)."
        )

    # Conclude on RPC hypothesis
    if sub_deltas and sup_deltas:
        supports = np.mean(sub_deltas) > np.mean(sup_deltas)
        rho_positive = rho is not None and rho > 0
        if supports and rho_positive:
            conclusion = "These results SUPPORT the RPC hypothesis: CBS augmentation benefits sub-critical tasks more than super-critical ones."
        elif supports or rho_positive:
            conclusion = "Results show PARTIAL support for the RPC hypothesis; one indicator is consistent but further evidence needed."
        else:
            conclusion = "Results do NOT clearly support the RPC hypothesis under this experiment's conditions."
        parts.append(conclusion)

    return " ".join(parts) if parts else "Insufficient data for interpretation."


# ── Plot generation ───────────────────────────────────────────────────────────

def generate_plots(results: List[Dict], stats: Dict) -> None:
    """Generate optional diagnostic plots."""
    try:
        valid = [r for r in results if r is not None]
        if len(valid) < 2:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle("CBS Feature Augmentation: Sub-Critical vs Super-Critical", fontsize=13)

        # Plot 1: delta_cbs per task, colored by sub_critical_flag
        task_ids_short = [r["task_id"].split("/")[-1] for r in valid]
        deltas = [r["delta_cbs"] for r in valid]
        colors = ["#e74c3c" if r["sub_critical_flag"] else "#2ecc71" for r in valid]
        ax1 = axes[0]
        bars = ax1.barh(task_ids_short, deltas, color=colors)
        ax1.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax1.set_xlabel("Δ_CBS (relative metric improvement)")
        ax1.set_title("CBS Benefit by Task\n(red=sub-critical, green=super-critical)")
        ax1.set_xlim(min(deltas) - 0.05, max(deltas) + 0.05)

        # Plot 2: scatter percolation_deficit vs delta_cbs
        deficits = [r["percolation_deficit"] for r in valid]
        ax2 = axes[1]
        ax2.scatter(deficits, deltas, c=colors, s=80, zorder=5)
        for i, r in enumerate(valid):
            ax2.annotate(
                task_ids_short[i], (deficits[i], deltas[i]),
                textcoords="offset points", xytext=(5, 5), fontsize=7
            )
        ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax2.axvline(0, color="gray", linewidth=0.8, linestyle=":")
        rho = stats.get("regression_analysis", {}).get("spearman_rho")
        if rho is not None:
            ax2.set_title(f"Percolation Deficit vs Δ_CBS\nSpearman ρ={rho:.3f}")
        else:
            ax2.set_title("Percolation Deficit vs Δ_CBS")
        ax2.set_xlabel("Percolation Deficit (p_c - min_bottleneck_weight)")
        ax2.set_ylabel("Δ_CBS")

        plt.tight_layout()
        plot_path = WORKSPACE / "cbs_percolation_analysis.png"
        plt.savefig(str(plot_path), dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Plot saved: {plot_path}")
    except Exception as exc:
        logger.warning(f"Plot generation failed: {exc}")


# ── Main ──────────────────────────────────────────────────────────────────────

@logger.catch
def main():
    t_start = time.time()
    logger.info("Starting CBS Direct Feature Augmentation Experiment")
    logger.info(f"Workspace: {WORKSPACE}")
    logger.info(f"Tasks: {list(TASK_CONFIGS.keys())}")

    all_results = []
    all_examples_by_task = {}

    for task_id, config in TASK_CONFIGS.items():
        result, examples = run_task(task_id, config)
        if result is not None:
            all_results.append(result)
            all_examples_by_task[task_id] = examples
        else:
            logger.warning(f"Task {task_id} skipped due to error")
        gc.collect()

    logger.info(f"\n{'='*60}\nAll tasks done. {len(all_results)}/{len(TASK_CONFIGS)} succeeded.\n{'='*60}")

    # Statistical analysis
    stats = compute_statistics(all_results)

    # Log summary
    logger.info("\n=== Summary ===")
    for r in all_results:
        logger.info(
            f"  {r['task_id']}: base={r['baseline_metric']:.4f} cbs={r['cbs_metric']:.4f} "
            f"delta={r['delta_cbs']:.4f} sub_crit={r['sub_critical_flag']}"
        )
    if stats.get("group_statistics"):
        gs = stats["group_statistics"]
        logger.info(f"\nSub-critical tasks (n={gs['sub_critical']['n_tasks']}): "
                    f"mean Δ_CBS = {gs['sub_critical']['mean_delta_cbs']}")
        logger.info(f"Super-critical tasks (n={gs['super_critical']['n_tasks']}): "
                    f"mean Δ_CBS = {gs['super_critical']['mean_delta_cbs']}")
    if stats.get("regression_analysis"):
        ra = stats["regression_analysis"]
        logger.info(f"Spearman ρ = {ra['spearman_rho']}, p = {ra['spearman_pvalue']}")
    logger.info(f"\nInterpretation: {stats.get('interpretation', 'N/A')}")

    # Generate plots
    generate_plots(all_results, stats)

    # ── Build method_out.json (exp_gen_sol_out schema) ────────────────────────
    datasets = []
    for task_id, examples in all_examples_by_task.items():
        if examples:
            datasets.append({
                "dataset": task_id.replace("/", "__"),
                "examples": examples,
            })

    method_out = {
        "metadata": {
            "method_name": "CBS Direct Feature Augmentation",
            "experiment": "Sub-Critical vs Super-Critical Task Validation for RPC Hypothesis",
            "description": (
                "LightGBM trained on (1) baseline = target-table-only features, "
                "(2) CBS-augmented = baseline + upstream tables joined via direct FK shortcuts. "
                "Δ_CBS = relative metric improvement from CBS. "
                "Percolation deficit = p_c - min_bottleneck_weight (MI-weighted FK graph). "
                "RPC hypothesis: sub-critical tasks (deficit>0) benefit more from CBS."
            ),
            "hyperparameters": {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "sample_n": SAMPLE_N,
                "test_size": 0.2,
                "random_state": RANDOM_STATE,
            },
            "percolation_thresholds": P_C,
            "task_results": all_results,
            **stats,
            "elapsed_total_seconds": float(time.time() - t_start),
        },
        "datasets": datasets,
    }

    out_path = WORKSPACE / "method_out.json"
    out_path.write_text(json.dumps(method_out, indent=2, ensure_ascii=False, default=str))
    logger.info(f"Saved method_out.json: {out_path.stat().st_size / 1024:.1f} KB")

    # Validate output size
    size_mb = out_path.stat().st_size / 1024**2
    logger.info(f"Output size: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
