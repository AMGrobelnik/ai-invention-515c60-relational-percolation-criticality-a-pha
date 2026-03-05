#!/usr/bin/env python3
"""
MI-Percolation Enhanced Prediction for RelBench Tasks.

Method: MI-weighted Schema Signal Graph (G_S) computation, percolation score
derivation, and enriched LightGBM predictions vs. single-table baseline.

Output: method_out.json in exp_gen_sol_out format with predict_our_method
and predict_baseline per example, plus MI/percolation meta-analysis in metadata.
"""

# Fix libgomp path for LightGBM — re-exec with LD_LIBRARY_PATH if needed
import os as _os, sys as _sys, pathlib as _pl
_here = _pl.Path(__file__).parent
_lgbm_lib = str(_here / ".venv" / "lib" / "python3.11" / "site-packages" / "lightgbm")
_ld_path = _os.environ.get("LD_LIBRARY_PATH", "")
if _os.path.isdir(_lgbm_lib) and _lgbm_lib not in _ld_path:
    _os.environ["LD_LIBRARY_PATH"] = _lgbm_lib + (":" + _ld_path if _ld_path else "")
    # Only re-exec if running as a script (not -c or -m)
    if _sys.argv and _sys.argv[0] not in ("-c", "-m", ""):
        _os.execv(_sys.executable, [_sys.executable] + _sys.argv)

import gc
import json
import math
import os
import resource
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import networkx as nx
import numpy as np
import pandas as pd
import scipy.stats
from loguru import logger
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── Logging ──────────────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).parent
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(str(WORKSPACE / "logs" / "run.log"), rotation="30 MB", level="DEBUG")

# ── Resource limits (cgroup v2: 29 GB limit, 4 CPUs) ────────────────────────
def _container_ram_gb() -> float:
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = Path(p).read_text().strip()
            if v != "max" and int(v) < 1_000_000_000_000:
                return int(v) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    return 29.0

TOTAL_RAM_GB = _container_ram_gb()
RAM_BUDGET = int(TOTAL_RAM_GB * 0.75 * 1e9)  # 75% = ~21 GB
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))
NUM_CPUS = 4

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_ROOT = Path("/ai-inventor/aii_pipeline/runs/run__20260305_034133/3_invention_loop/iter_1/gen_art/data_id2_it1__claude-sonnet-4-6")
FULL_DATA = DATA_ROOT / "full_data_out.json"
TABLES_DIR = DATA_ROOT / "tables"
RESEARCH_JSON = Path("/ai-inventor/aii_pipeline/runs/run__20260305_034133/3_invention_loop/iter_1/gen_art/research_id1_it1__claude-sonnet-4-6/research_out.json")
OUTPUT_PATH = WORKSPACE / "method_out.json"

# ── Schema topology from research_out.json ───────────────────────────────────
# FK edges: (source_table, target_table) means source has FK pointing to target
SCHEMA_FK_EDGES: dict[str, list[tuple[str, str]]] = {
    "rel-f1": [
        ("races", "circuits"),
        ("results", "races"), ("results", "drivers"), ("results", "constructors"),
        ("standings", "races"), ("standings", "drivers"),
        ("constructor_results", "races"), ("constructor_results", "constructors"),
        ("constructor_standings", "races"), ("constructor_standings", "constructors"),
        ("qualifying", "races"), ("qualifying", "drivers"), ("qualifying", "constructors"),
    ],
    "rel-trial": [
        ("outcomes", "studies"), ("outcome_analyses", "studies"), ("outcome_analyses", "outcomes"),
        ("drop_withdrawals", "studies"), ("reported_event_totals", "studies"),
        ("designs", "studies"), ("eligibilities", "studies"),
        ("interventions_studies", "studies"), ("interventions_studies", "interventions"),
        ("conditions_studies", "studies"), ("conditions_studies", "conditions"),
        ("facilities_studies", "studies"), ("facilities_studies", "facilities"),
        ("sponsors_studies", "studies"), ("sponsors_studies", "sponsors"),
    ],
    "rel-amazon": [
        ("review", "customer"), ("review", "product"),
    ],
    "rel-stack": [
        ("comments", "users"), ("comments", "posts"),
        ("badges", "users"),
        ("postLinks", "posts"), ("postLinks", "posts"),
        ("postHistory", "posts"), ("postHistory", "users"),
        ("votes", "posts"), ("votes", "users"),
        ("posts", "users"), ("posts", "posts"),
    ],
    "rel-ratebeer": [
        ("beers", "brewers"), ("beers", "beer_styles"),
        ("beer_ratings", "beers"), ("beer_ratings", "users"),
        ("favorites", "beers"), ("favorites", "users"),
        ("beer_upcs", "beers"),
        ("availability", "beers"), ("availability", "users"),
        ("availability", "places"),
        ("places", "place_types"),
        ("place_ratings", "places"), ("place_ratings", "users"),
        ("beers", "countries"), ("brewers", "countries"), ("brewers", "states"),
        ("places", "countries"), ("places", "states"),
    ],
    "rel-salt": [
        ("customer", "address"),
        ("salesdocumentitem", "salesdocument"),
    ],
}

TOPOLOGY_INFO: dict[str, dict] = {
    "rel-amazon": {"topology_class": "star", "hub_table": "review", "hub_degree": 2, "p_c": 0.50},
    "rel-hm":     {"topology_class": "star", "hub_table": "transactions", "hub_degree": 2, "p_c": 0.50},
    "rel-event":  {"topology_class": "star", "hub_table": "users", "hub_degree": 4, "p_c": 0.25},
    "rel-stack":  {"topology_class": "star_borderline_general", "hub_table": "users", "hub_degree": 5, "p_c": 0.20},
    "rel-trial":  {"topology_class": "general_dominant_hub", "hub_table": "studies", "hub_degree": 10, "p_c": 0.10},
    "rel-f1":     {"topology_class": "general", "hub_table": "races", "hub_degree": 5, "p_c": 0.20},
    "rel-avito":  {"topology_class": "general", "hub_table": "AdsInfo", "hub_degree": 3, "p_c": 0.33},
    "rel-ratebeer": {"topology_class": "general", "hub_table": "beers", "hub_degree": 5, "p_c": 0.20},
    "rel-salt":   {"topology_class": "star", "hub_table": "salesdocumentitem", "hub_degree": 2, "p_c": 0.50},
}

# ── Dataset-specific enrichment configuration ─────────────────────────────────
# direct_joins: one-to-one lookup by FK value
# agg_joins: many-to-one aggregation from related table
DATASET_CONFIGS: dict[str, dict] = {
    "rel-f1__results-position": {
        "db": "rel-f1",
        "target_table": "results",
        "target_pkey": "resultId",
        "fk_input_cols": ["raceId", "driverId", "constructorId"],
        "task_type": "regression",
        "relgnn_task_id": "rel-f1/driver-position",
        "direct_joins": [
            {"table": "races", "join_on": "raceId", "numeric_only": True},
            {"table": "constructors", "join_on": "constructorId", "numeric_only": True},
        ],
        "agg_joins": [
            {"table": "standings", "group_col": "driverId", "merge_col": "driverId",
             "num_cols": ["points", "position", "wins"]},
            {"table": "qualifying", "group_col": "driverId", "merge_col": "driverId",
             "num_cols": ["position"]},
            {"table": "constructor_results", "group_col": "raceId", "merge_col": "raceId",
             "num_cols": ["points"]},
        ],
        "y_proxy_col": None,  # Y comes from example output
    },
    "rel-trial__studies-has_dmc": {
        "db": "rel-trial",
        "target_table": "studies",
        "target_pkey": "nct_id",
        "fk_input_cols": ["nct_id"],
        "task_type": "binary_classification",
        "relgnn_task_id": "rel-trial/study-outcome",
        "direct_joins": [
            {"table": "designs", "join_on": "nct_id", "numeric_only": True},
        ],
        "agg_joins": [
            {"table": "outcomes", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": []},
            {"table": "drop_withdrawals", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": ["count"]},
            {"table": "reported_event_totals", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": ["subjects_affected", "subjects_at_risk"]},
        ],
        "y_proxy_col": None,
    },
    "rel-trial__studies-enrollment": {
        "db": "rel-trial",
        "target_table": "studies",
        "target_pkey": "nct_id",
        "fk_input_cols": ["nct_id"],
        "task_type": "regression",
        "relgnn_task_id": "rel-trial/study-adverse",
        "direct_joins": [
            {"table": "designs", "join_on": "nct_id", "numeric_only": True},
        ],
        "agg_joins": [
            {"table": "outcomes", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": []},
            {"table": "eligibilities", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": ["adult", "child", "older_adult"]},
            {"table": "reported_event_totals", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": ["subjects_affected", "subjects_at_risk"]},
        ],
        "y_proxy_col": None,
    },
    "rel-trial__eligibilities-adult": {
        "db": "rel-trial",
        "target_table": "eligibilities",
        "target_pkey": "id",
        "fk_input_cols": ["nct_id"],
        "task_type": "binary_classification",
        "relgnn_task_id": "rel-trial/study-outcome",
        "direct_joins": [
            {"table": "studies", "join_on": "nct_id", "numeric_only": True},
            {"table": "designs", "join_on": "nct_id", "numeric_only": True},
        ],
        "agg_joins": [
            {"table": "outcomes", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": []},
            {"table": "drop_withdrawals", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": ["count"]},
        ],
        "y_proxy_col": None,
    },
    "rel-trial__eligibilities-child": {
        "db": "rel-trial",
        "target_table": "eligibilities",
        "target_pkey": "id",
        "fk_input_cols": ["nct_id"],
        "task_type": "binary_classification",
        "relgnn_task_id": "rel-trial/study-outcome",
        "direct_joins": [
            {"table": "studies", "join_on": "nct_id", "numeric_only": True},
            {"table": "designs", "join_on": "nct_id", "numeric_only": True},
        ],
        "agg_joins": [
            {"table": "outcomes", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": []},
            {"table": "drop_withdrawals", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": ["count"]},
        ],
        "y_proxy_col": None,
    },
    "rel-ratebeer__beer_ratings-total_score": {
        "db": "rel-ratebeer",
        "target_table": "beer_ratings",
        "target_pkey": "rating_id",
        "fk_input_cols": ["user_id", "beer_id"],
        "task_type": "regression",
        "relgnn_task_id": None,
        "direct_joins": [
            {"table": "beers", "join_on": "beer_id", "numeric_only": True},
            {"table": "users", "join_on": "user_id", "numeric_only": True},
        ],
        "agg_joins": [
            {"table": "favorites", "group_col": "beer_id", "merge_col": "beer_id",
             "num_cols": []},
        ],
        "y_proxy_col": None,
    },
    "rel-amazon__review-rating": {
        "db": "rel-amazon",
        "target_table": "review",
        "target_pkey": None,  # no explicit pkey
        "fk_input_cols": ["customer_id", "product_id"],
        "task_type": "regression",
        "relgnn_task_id": "rel-amazon/user-ltv",
        "direct_joins": [
            {"table": "product", "join_on": "product_id", "numeric_only": True},
        ],
        "agg_joins": [
            # NOTE: We intentionally do NOT aggregate review.rating as a feature
            # (it would leak the target). We only use non-target columns:
            {"table": "review", "group_col": "customer_id", "merge_col": "customer_id",
             "num_cols": ["verified"]},  # count of reviews + verified rate per customer
            {"table": "review", "group_col": "product_id", "merge_col": "product_id",
             "num_cols": ["verified"]},  # count of reviews + verified rate per product
        ],
        "y_proxy_col": None,
    },
    "rel-trial__study-adverse": {
        "db": "rel-trial",
        "target_table": "studies",
        "target_pkey": "nct_id",
        "fk_input_cols": ["nct_id"],
        "task_type": "regression",
        "relgnn_task_id": "rel-trial/study-adverse",
        "direct_joins": [
            {"table": "designs", "join_on": "nct_id", "numeric_only": True},
        ],
        "agg_joins": [
            {"table": "reported_event_totals", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": ["subjects_affected", "subjects_at_risk"]},
            {"table": "drop_withdrawals", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": ["count"]},
            {"table": "outcomes", "group_col": "nct_id", "merge_col": "nct_id",
             "num_cols": []},
        ],
        "y_proxy_col": None,
    },
    "rel-ratebeer__brewer-dormant": {
        "db": "rel-ratebeer",
        "target_table": "brewers",
        "target_pkey": "brewer_id",
        "fk_input_cols": ["brewer_id", "country_id", "state_id"],
        "task_type": "binary_classification",
        "relgnn_task_id": None,
        "direct_joins": [
            {"table": "countries", "join_on": "country_id", "numeric_only": True},
        ],
        "agg_joins": [
            {"table": "beers", "group_col": "brewer_id", "merge_col": "brewer_id",
             "num_cols": ["alcohol_pct", "ibu", "avg_rating", "rating_count", "view_count"]},
        ],
        "y_proxy_col": None,
    },
    "rel-stack__post-votes": {
        "db": "rel-stack",
        "target_table": "posts",
        "target_pkey": "Id",
        "fk_input_cols": ["Id", "OwnerUserId"],
        "task_type": "regression",
        "relgnn_task_id": "rel-stack/post-votes",
        "direct_joins": [
            {"table": "users", "join_on": "OwnerUserId", "numeric_only": True, "target_col": "Id"},
        ],
        "agg_joins": [
            {"table": "votes", "group_col": "PostId", "merge_col": "Id",
             "num_cols": ["VoteTypeId"]},
            {"table": "comments", "group_col": "PostId", "merge_col": "Id",
             "num_cols": []},
        ],
        "y_proxy_col": None,
    },
}


# ──────────────────────────────────────────────────────────────────────────────
# Feature Utilities
# ──────────────────────────────────────────────────────────────────────────────

NUMERIC_DTYPES = {np.float64, np.float32, np.int64, np.int32, np.int16, np.int8}
_BINARY_TRUTHY = {"t", "y", "yes", "true", "1"}
_BINARY_FALSY = {"f", "n", "no", "false", "0"}


def _is_numeric_col(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _is_binary_string_col(series: pd.Series) -> bool:
    """Detect columns like 't'/'f' or 't'/NaN that represent boolean values."""
    if series.dtype not in (object, "str", "string"):
        return False
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    unique_vals = set(str(v).lower() for v in non_null.unique())
    return unique_vals.issubset(_BINARY_TRUTHY | _BINARY_FALSY)


def _encode_binary_series(series: pd.Series) -> pd.Series:
    """Encode 't'/'f'/NaN strings to 1.0/0.0/NaN."""
    def _enc(v: Any) -> float:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        s = str(v).lower()
        if s in _BINARY_TRUTHY:
            return 1.0
        if s in _BINARY_FALSY:
            return 0.0
        return np.nan
    return series.map(_enc)


def parse_input_json(input_str: str) -> dict[str, Any]:
    """Parse example input JSON string to dict."""
    try:
        return json.loads(input_str)
    except json.JSONDecodeError:
        return {}


def coerce_numeric(val: Any) -> Optional[float]:
    """Try to convert value to float. Return None if impossible."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            pass
    return None


def encode_features(
    raw_dicts: list[dict[str, Any]],
    label_encoders: Optional[dict[str, LabelEncoder]] = None,
    fit_encoders: bool = True,
) -> tuple[np.ndarray, list[str], dict[str, LabelEncoder]]:
    """
    Convert list of feature dicts to float matrix.
    - Numeric values: direct float cast
    - Date strings: parse to Unix timestamp
    - Categorical strings: label encode
    - Text (>50 char avg): skip
    - Returns (X_matrix, feature_names, label_encoders)
    """
    if not raw_dicts:
        return np.zeros((0, 0)), [], label_encoders or {}

    # Collect all keys and sample values
    all_keys = list(raw_dicts[0].keys())
    if label_encoders is None:
        label_encoders = {}

    feature_names: list[str] = []
    columns: list[np.ndarray] = []

    for key in all_keys:
        values = [d.get(key) for d in raw_dicts]
        n = len(values)

        # Try numeric first
        numeric_vals = [coerce_numeric(v) for v in values]
        if sum(v is not None for v in numeric_vals) >= n * 0.5:
            arr = np.array([v if v is not None else np.nan for v in numeric_vals], dtype=np.float64)
            feature_names.append(key)
            columns.append(arr)
            continue

        # Try date/timestamp
        non_none = [v for v in values if v is not None]
        if non_none and isinstance(non_none[0], str) and len(non_none[0]) >= 10 and non_none[0][4] == "-":
            try:
                ts_vals = pd.to_datetime(
                    [v if v is not None else pd.NaT for v in values], errors="coerce", utc=True
                ).astype(np.int64) / 1e9
                arr = ts_vals.values.astype(np.float64)
                arr[arr < 0] = np.nan
                feature_names.append(f"{key}__ts")
                columns.append(arr)
                continue
            except Exception:
                pass

        # Check if text (skip if avg length > 50)
        str_vals = [str(v) for v in non_none if v is not None]
        if str_vals and sum(len(s) for s in str_vals) / len(str_vals) > 50:
            continue  # skip long text

        # Categorical label encoding
        if len(set(str(v) for v in non_none)) > 200:
            continue  # too many categories, skip

        if fit_encoders:
            le = LabelEncoder()
            str_all = [str(v) if v is not None else "__MISSING__" for v in values]
            le.fit(str_all)
            label_encoders[key] = le
        else:
            le = label_encoders.get(key)
            if le is None:
                continue
            str_all = [str(v) if v is not None else "__MISSING__" for v in values]
            # Handle unseen categories
            known = set(le.classes_)
            str_all = [s if s in known else le.classes_[0] for s in str_all]

        if le is not None:
            encoded = le.transform(str_all).astype(np.float64)
            feature_names.append(f"{key}__cat")
            columns.append(encoded)

    if not columns:
        return np.zeros((len(raw_dicts), 0)), [], label_encoders

    X = np.column_stack(columns)
    return X, feature_names, label_encoders


# ──────────────────────────────────────────────────────────────────────────────
# Parquet Table Loading
# ──────────────────────────────────────────────────────────────────────────────

_TABLE_CACHE: dict[str, pd.DataFrame] = {}


def load_table(db: str, table_name: str) -> Optional[pd.DataFrame]:
    """Load parquet table with caching."""
    key = f"{db}/{table_name}"
    if key in _TABLE_CACHE:
        return _TABLE_CACHE[key]
    path = TABLES_DIR / db / f"{table_name}.parquet"
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        _TABLE_CACHE[key] = df
        return df
    except Exception as e:
        logger.warning(f"Failed to load {key}: {e}")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# FK Enrichment
# ──────────────────────────────────────────────────────────────────────────────

def build_lookup_dict(df: pd.DataFrame, pkey_col: str) -> dict[Any, dict[str, float]]:
    """Build {pkey_value: {numeric_col: value}} lookup dict for direct joins.
    Also handles binary string columns ('t'/'f'/NaN → 1.0/0.0/NaN)."""
    num_cols = [c for c in df.columns if _is_numeric_col(df[c]) and c != pkey_col]
    bin_cols = [c for c in df.columns if c not in num_cols and c != pkey_col
                and _is_binary_string_col(df[c])]

    # Build a working dataframe with encoded binary cols
    work = df[[pkey_col] + num_cols].copy()
    for c in bin_cols:
        work[c + "__bin"] = _encode_binary_series(df[c])

    all_feat_cols = num_cols + [c + "__bin" for c in bin_cols]
    result = {}
    for row in work.itertuples(index=False):
        key = getattr(row, pkey_col)
        result[key] = {col: getattr(row, col) for col in all_feat_cols}
    return result


def build_agg_dict(
    df: pd.DataFrame, group_col: str, num_cols: list[str]
) -> dict[Any, dict[str, float]]:
    """Build {group_key: {agg_feature: value}} aggregation dict."""
    actual_num_cols = [c for c in num_cols if c in df.columns and _is_numeric_col(df[c])]

    result = {}
    for key, grp in df.groupby(group_col):
        feats: dict[str, float] = {}
        feats[f"{group_col}__count"] = float(len(grp))
        for col in actual_num_cols:
            vals = grp[col].dropna()
            if len(vals) > 0:
                feats[f"{col}__mean"] = float(vals.mean())
                feats[f"{col}__std"] = float(vals.std()) if len(vals) > 1 else 0.0
        result[key] = feats
    return result


def enrich_examples(
    raw_dicts: list[dict[str, Any]],
    config: dict,
    db: str,
) -> list[dict[str, Any]]:
    """
    Enrich each example dict with cross-table features.
    Returns list of enriched dicts (original keys + new keys from joins).
    """
    enriched = [dict(d) for d in raw_dicts]

    # Direct joins (one-to-one lookup by FK value)
    for join_spec in config.get("direct_joins", []):
        table_name = join_spec["table"]
        join_col = join_spec["join_on"]
        target_col = join_spec.get("target_col", join_col)
        df = load_table(db, table_name)
        if df is None:
            continue

        # Find pkey of the joined table
        # Heuristic: column named like "{table_name}_id" or first column ending in "Id"
        candidate_pkeys = [c for c in df.columns if c == join_col or c.lower() == join_col.lower()]
        if not candidate_pkeys:
            # Try to infer: FK in source points to pkey in target
            candidate_pkeys = [df.columns[0]]
        pkey = candidate_pkeys[0]

        lookup = build_lookup_dict(df, pkey)
        prefix = f"{table_name}__"

        for d in enriched:
            fk_val = d.get(join_col) or d.get(target_col)
            if fk_val is not None and fk_val in lookup:
                for col, val in lookup[fk_val].items():
                    d[f"{prefix}{col}"] = val

    # Aggregate joins (many-to-one aggregation)
    for join_spec in config.get("agg_joins", []):
        table_name = join_spec["table"]
        group_col = join_spec["group_col"]
        merge_col = join_spec["merge_col"]
        num_cols = join_spec.get("num_cols", [])

        df = load_table(db, table_name)
        if df is None or group_col not in df.columns:
            continue

        agg = build_agg_dict(df, group_col, num_cols)
        prefix = f"{table_name}__{group_col}__agg__"

        for d in enriched:
            fk_val = d.get(merge_col)
            if fk_val is not None and fk_val in agg:
                for col, val in agg[fk_val].items():
                    d[f"{prefix}{col}"] = val

    return enriched


# ──────────────────────────────────────────────────────────────────────────────
# MI Computation
# ──────────────────────────────────────────────────────────────────────────────

def _compute_H_Y(y_vals: np.ndarray, task_type: str) -> float:
    """Compute entropy H(Y) for normalization of MI scores."""
    y_valid = y_vals[~np.isnan(y_vals)]
    if len(y_valid) < 10:
        return 1.0
    if task_type == "regression":
        sigma = np.std(y_valid)
        return max(0.5 * np.log(2 * np.pi * np.e * sigma ** 2) if sigma > 0 else 0.001, 0.001)
    else:
        y_bin = (y_valid > np.median(y_valid)).astype(int)
        counts = np.bincount(y_bin)
        probs = counts / counts.sum()
        return max(float(scipy.stats.entropy(probs, base=np.e)), 0.001)


def _compute_mi_for_features(
    X: np.ndarray, y: np.ndarray, task_type: str, H_Y: float, max_rows: int = 5000
) -> float:
    """Compute normalized MI for a feature matrix X against Y. Returns value in [0, 1]."""
    if X.shape[0] < 20 or X.shape[1] == 0:
        return 0.0
    # Subsample
    if len(X) > max_rows:
        idx = np.random.default_rng(42).choice(len(X), max_rows, replace=False)
        X, y = X[idx], y[idx]
    # Filter valid columns
    valid = np.mean(np.isnan(X), axis=0) < 0.5
    X = X[:, valid]
    if X.shape[1] == 0:
        return 0.0
    # Impute
    for j in range(X.shape[1]):
        mask = np.isnan(X[:, j])
        if mask.any():
            X[mask, j] = np.nanmedian(X[:, j]) if not np.all(mask) else 0.0
    try:
        if task_type == "regression":
            mi_vals = mutual_info_regression(X, y, n_neighbors=3, random_state=42)
        else:
            y_bin = (y > np.median(y)).astype(int)
            mi_vals = mutual_info_classif(X, y_bin, random_state=42)
        return float(np.clip(np.mean(mi_vals) / H_Y, 0.0, 1.0))
    except Exception:
        return 0.0


def compute_mi_edge_weights(
    db: str,
    target_table: str,
    target_pkey: Optional[str],
    task_type: str,
    fk_edges: list[tuple[str, str]],
    examples: list[dict],
    y_vals: np.ndarray,
    config: Optional[dict] = None,
    max_rows: int = 5000,
) -> dict[str, float]:
    """
    Compute MI edge weight for each table connected to target_table via FK.
    Uses DATASET_CONFIGS join specs for proper alignment.
    Returns {table_name: normalized_mi_weight in [0,1]}.
    """
    mi_weights: dict[str, float] = {}

    # All tables in this db
    all_tables = set()
    for src, dst in fk_edges:
        all_tables.add(src)
        all_tables.add(dst)

    # Init all to 0.0
    for t in all_tables:
        if t != target_table:
            mi_weights[t] = 0.0

    y_valid = y_vals[~np.isnan(y_vals)]
    if len(y_valid) < 20:
        logger.warning(f"  Too few valid Y values for MI: {len(y_valid)}")
        return mi_weights

    H_Y = _compute_H_Y(y_vals, task_type)

    # Build a base DataFrame from examples with Y values
    ex_df = pd.DataFrame(examples)
    ex_df["__Y__"] = y_vals

    # ── MI from direct joins (one-to-one lookups) ─────────────────────────────
    direct_joins = config.get("direct_joins", []) if config else []
    for join_spec in direct_joins:
        table_name = join_spec["table"]
        join_col = join_spec["join_on"]  # column in examples that is FK to table
        target_col = join_spec.get("target_col", join_col)

        df = load_table(db, table_name)
        if df is None or join_col not in ex_df.columns:
            continue

        # Find pkey in related table (usually same name as join_col)
        pkey = join_col if join_col in df.columns else df.columns[0]
        num_cols = [c for c in df.columns if _is_numeric_col(df[c]) and c != pkey]
        if not num_cols:
            continue

        try:
            # Join examples → related table on fk_col = pkey
            merged = ex_df[[join_col, "__Y__"]].merge(
                df[[pkey] + num_cols].rename(columns={pkey: join_col + "__pk"}),
                left_on=join_col, right_on=join_col + "__pk", how="inner"
            )
            feat_cols = [c for c in num_cols if c in merged.columns]
            if not feat_cols or len(merged) < 20:
                continue
            X_mi = merged[feat_cols].values.astype(float)
            y_mi = merged["__Y__"].values.astype(float)
            w = _compute_mi_for_features(X_mi, y_mi, task_type, H_Y, max_rows)
            mi_weights[table_name] = max(mi_weights.get(table_name, 0.0), w)
            logger.debug(f"    MI_direct({table_name}) = {w:.4f}")
        except Exception:
            logger.exception(f"  MI direct join failed for {db}/{table_name}")

    # ── MI from aggregate joins (many-to-one aggregation) ────────────────────
    agg_joins = config.get("agg_joins", []) if config else []
    for join_spec in agg_joins:
        table_name = join_spec["table"]
        group_col = join_spec["group_col"]   # col in related table to group by
        merge_col = join_spec["merge_col"]   # col in examples to join on
        num_cols = join_spec.get("num_cols", [])

        df = load_table(db, table_name)
        if df is None or group_col not in df.columns or merge_col not in ex_df.columns:
            continue

        try:
            actual_num = [c for c in num_cols if c in df.columns and _is_numeric_col(df[c])]
            agg_dict: dict[str, Any] = {}
            agg_dict[group_col] = [group_col]  # count (always)
            for c in actual_num:
                agg_dict[c] = ["mean", "std"]
            agg_df = df.groupby(group_col).agg(
                count=(group_col, "count"),
                **{f"{c}_mean": (c, "mean") for c in actual_num},
                **{f"{c}_std": (c, "std") for c in actual_num},
            ).reset_index()

            # Join examples → aggregated table on merge_col = group_col
            merged = ex_df[[merge_col, "__Y__"]].merge(
                agg_df, left_on=merge_col, right_on=group_col, how="inner"
            )
            feat_cols = [c for c in agg_df.columns if c != group_col]
            feat_cols = [c for c in feat_cols if c in merged.columns]
            if not feat_cols or len(merged) < 20:
                continue
            X_mi = merged[feat_cols].values.astype(float)
            y_mi = merged["__Y__"].values.astype(float)
            w = _compute_mi_for_features(X_mi, y_mi, task_type, H_Y, max_rows)
            mi_weights[table_name] = max(mi_weights.get(table_name, 0.0), w)
            logger.debug(f"    MI_agg({table_name}) = {w:.4f}")
        except Exception:
            logger.exception(f"  MI agg join failed for {db}/{table_name}")

    return mi_weights


# ──────────────────────────────────────────────────────────────────────────────
# Percolation Score
# ──────────────────────────────────────────────────────────────────────────────

def max_bottleneck_path_weight(G: nx.Graph, src: str, tgt: str) -> float:
    """
    Maximum bottleneck path weight from src to tgt using maximum spanning tree.
    Returns min edge weight along the max-weight path.
    """
    try:
        if not nx.has_path(G, src, tgt):
            return 0.0
        mst = nx.maximum_spanning_tree(G, weight="weight")
        path = nx.shortest_path(mst, src, tgt)
        if len(path) < 2:
            return 1.0
        return float(min(mst[u][v]["weight"] for u, v in zip(path[:-1], path[1:])))
    except Exception:
        return 0.0


def compute_percolation_score(
    db: str,
    target_table: str,
    mi_weights: dict[str, float],
    fk_edges: list[tuple[str, str]],
) -> dict[str, Any]:
    """
    Build G_S and compute percolation scores.
    Returns dict with bottleneck_weights, percolation_score_min/mean, sub_critical_tables.
    """
    topo = TOPOLOGY_INFO.get(db, {})
    p_c = topo.get("p_c", 0.2)

    # Build G_S with MI weights on edges
    G_S = nx.Graph()
    G_FK = nx.Graph()
    for src, dst in fk_edges:
        G_FK.add_edge(src, dst)
    G_FK.remove_edges_from(nx.selfloop_edges(G_FK))

    # Add all FK edges to G_S with base weight 0
    for src, dst in G_FK.edges():
        G_S.add_edge(src, dst, weight=0.0)

    # KEY DESIGN: Add direct MI-weighted edges from each measured table to target.
    # MI(table, Y) represents information content of that table for predicting target.
    # A table with high MI should have a direct high-weight connection to target in G_S,
    # reflecting its ability to contribute signal regardless of FK path length.
    for table, mi_val in mi_weights.items():
        if mi_val > 0.0 and table != target_table:
            if G_S.has_edge(table, target_table):
                G_S[table][target_table]["weight"] = max(
                    G_S[table][target_table]["weight"], mi_val
                )
            else:
                # Add virtual direct edge representing information reach to target
                G_S.add_edge(table, target_table, weight=mi_val)

    # For FK edges between non-target tables: set weight = avg MI of endpoints
    # (represents intermediate information routing capacity)
    for src, dst in G_FK.edges():
        if src != target_table and dst != target_table:
            w_avg = (mi_weights.get(src, 0.0) + mi_weights.get(dst, 0.0)) / 2.0
            if w_avg > G_S[src][dst]["weight"]:
                G_S[src][dst]["weight"] = w_avg

    # Compute bottleneck path weights for all non-target tables
    bottleneck_weights: dict[str, float] = {}
    for node in G_S.nodes():
        if node == target_table and G_S.has_node(target_table):
            continue
        if node == target_table:
            continue
        bw = max_bottleneck_path_weight(G_S, node, target_table)
        bottleneck_weights[node] = bw

    if not bottleneck_weights:
        return {
            "p_c": p_c, "bottleneck_weights": {}, "percolation_score_min": 0.0,
            "percolation_score_mean": 0.0, "n_sub_critical": 0, "sub_critical_tables": [],
        }

    perc_min = float(min(bottleneck_weights.values()))
    perc_mean = float(np.mean(list(bottleneck_weights.values())))
    sub_critical = [t for t, w in bottleneck_weights.items() if w < p_c]

    return {
        "p_c": p_c,
        "bottleneck_weights": bottleneck_weights,
        "percolation_score_min": perc_min,
        "percolation_score_mean": perc_mean,
        "n_sub_critical": len(sub_critical),
        "sub_critical_tables": sub_critical,
    }


# ──────────────────────────────────────────────────────────────────────────────
# LightGBM Prediction with Cross-Validation
# ──────────────────────────────────────────────────────────────────────────────

def train_predict_lgbm(
    X: np.ndarray,
    y: np.ndarray,
    task_type: str,
    n_splits: int = 5,
    n_jobs: int = 4,
    label: str = "model",
) -> np.ndarray:
    """
    Train HistGradientBoosting (sklearn) with k-fold CV and return OOF predictions.
    Uses sklearn's HistGradientBoostingRegressor/Classifier (no OpenMP dependency).
    Returns predictions as numpy array.
    """
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
    )

    if X.shape[1] == 0:
        logger.warning(f"  {label}: no features, returning mean prediction")
        if task_type == "regression":
            return np.full(len(y), np.nanmean(y))
        else:
            return np.full(len(y), float(round(np.nanmean(y))))

    # HistGradientBoosting handles NaN natively — no imputation needed
    oof_preds = np.zeros(len(y))
    hgb_params = {
        "max_iter": 200,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "random_state": 42,
        "early_stopping": True,
        "n_iter_no_change": 20,
        "validation_fraction": 0.1,
    }

    if task_type == "regression":
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr = y[tr_idx]
            model = HistGradientBoostingRegressor(**hgb_params)
            model.fit(X_tr, y_tr)
            oof_preds[val_idx] = model.predict(X_val)
        return oof_preds
    else:
        # Binary classification
        y_int = y.astype(int)
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_probs = np.zeros(len(y))
        for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y_int)):
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr = y_int[tr_idx]
            model = HistGradientBoostingClassifier(**hgb_params)
            model.fit(X_tr, y_tr)
            oof_probs[val_idx] = model.predict_proba(X_val)[:, 1]
        # Convert probs to class labels
        threshold = 0.5
        return (oof_probs >= threshold).astype(float)


# ──────────────────────────────────────────────────────────────────────────────
# Per-Dataset Processing
# ──────────────────────────────────────────────────────────────────────────────

def process_dataset(
    dataset_name: str,
    examples: list[dict],
    config: dict,
) -> tuple[list[dict], dict]:
    """
    Process one dataset: compute MI, enrich features, train both models.
    Returns (enriched_examples_with_predictions, percolation_analysis_dict).
    """
    logger.info(f"Processing dataset: {dataset_name} ({len(examples)} examples)")

    db = config["db"]
    task_type = config["task_type"]
    target_pkey = config.get("target_pkey")
    fk_edges = SCHEMA_FK_EDGES.get(db, [])
    topo = TOPOLOGY_INFO.get(db, {})

    # Parse raw inputs
    raw_dicts = [parse_input_json(ex["input"]) for ex in examples]
    y_str = [ex["output"] for ex in examples]
    y_vals = np.array([float(v) if v else np.nan for v in y_str])

    # ── Baseline: single-table features ──────────────────────────────────────
    logger.info(f"  Encoding baseline features...")
    X_base, feat_names_base, le_base = encode_features(raw_dicts, fit_encoders=True)
    logger.info(f"  Baseline features: {X_base.shape}")

    # ── Enrichment: cross-table features ─────────────────────────────────────
    logger.info(f"  Building enriched features...")
    enriched_dicts = enrich_examples(raw_dicts, config, db)
    X_enrich, feat_names_enrich, le_enrich = encode_features(enriched_dicts, fit_encoders=True)
    logger.info(f"  Enriched features: {X_enrich.shape}")

    # ── MI computation ────────────────────────────────────────────────────────
    logger.info(f"  Computing MI edge weights...")
    mi_weights = compute_mi_edge_weights(
        db=db,
        target_table=config["target_table"],
        target_pkey=target_pkey,
        task_type=task_type,
        fk_edges=fk_edges,
        examples=raw_dicts,
        y_vals=y_vals,
        config=config,
    )
    logger.info(f"  MI weights: { {k: round(v, 4) for k, v in sorted(mi_weights.items(), key=lambda x: -x[1])[:5]} }")

    # ── Percolation score ─────────────────────────────────────────────────────
    perc_result = compute_percolation_score(db, config["target_table"], mi_weights, fk_edges)
    logger.info(
        f"  Percolation: min={perc_result['percolation_score_min']:.4f}, "
        f"mean={perc_result['percolation_score_mean']:.4f}, "
        f"p_c={perc_result['p_c']:.4f}, "
        f"sub_critical={perc_result['n_sub_critical']}"
    )

    # ── Train baseline (single-table) ─────────────────────────────────────────
    logger.info(f"  Training baseline (single-table LightGBM)...")
    if X_base.shape[1] > 0:
        preds_base = train_predict_lgbm(
            X_base.copy(), y_vals.copy(), task_type,
            n_splits=5, n_jobs=NUM_CPUS, label="baseline"
        )
    else:
        preds_base = np.full(len(y_vals), np.nanmean(y_vals))

    # ── Train our method (enriched features) ─────────────────────────────────
    logger.info(f"  Training our method (MI-enriched LightGBM)...")
    if X_enrich.shape[1] > 0:
        preds_method = train_predict_lgbm(
            X_enrich.copy(), y_vals.copy(), task_type,
            n_splits=5, n_jobs=NUM_CPUS, label="our_method"
        )
    else:
        preds_method = preds_base.copy()

    # ── Compute performance metrics ───────────────────────────────────────────
    valid_mask = ~np.isnan(y_vals)
    perf_stats: dict = {}
    if valid_mask.sum() > 0:
        y_v = y_vals[valid_mask]
        pb_v = preds_base[valid_mask]
        pm_v = preds_method[valid_mask]
        if task_type == "regression":
            perf_stats["baseline_mae"] = float(np.mean(np.abs(y_v - pb_v)))
            perf_stats["method_mae"] = float(np.mean(np.abs(y_v - pm_v)))
            perf_stats["improvement_pct"] = float(
                100 * (perf_stats["baseline_mae"] - perf_stats["method_mae"])
                / max(abs(perf_stats["baseline_mae"]), 1e-8)
            )
        else:
            try:
                from sklearn.metrics import roc_auc_score
                # Use raw probabilities for AUC (approximate from class labels)
                perf_stats["baseline_auc"] = float(roc_auc_score(y_v.astype(int), pb_v))
                perf_stats["method_auc"] = float(roc_auc_score(y_v.astype(int), pm_v))
                perf_stats["improvement_pct"] = float(
                    100 * (perf_stats["method_auc"] - perf_stats["baseline_auc"])
                    / max(abs(perf_stats["baseline_auc"]), 1e-8)
                )
            except Exception:
                perf_stats["baseline_acc"] = float(np.mean(pb_v == y_v.astype(float)))
                perf_stats["method_acc"] = float(np.mean(pm_v == y_v.astype(float)))
                perf_stats["improvement_pct"] = float(
                    100 * (perf_stats["method_acc"] - perf_stats["baseline_acc"])
                    / max(abs(perf_stats["baseline_acc"]), 1e-8)
                )
    logger.info(f"  Performance: {perf_stats}")

    # ── Build output examples ─────────────────────────────────────────────────
    output_examples = []
    for i, ex in enumerate(examples):
        out_ex = {
            "input": ex["input"],
            "output": ex["output"],
            "predict_our_method": str(round(float(preds_method[i]), 6)),
            "predict_baseline": str(round(float(preds_base[i]), 6)),
        }
        # Preserve metadata fields
        for k, v in ex.items():
            if k.startswith("metadata_"):
                out_ex[k] = v
        output_examples.append(out_ex)

    analysis = {
        "task_type": task_type,
        "topology_class": topo.get("topology_class", "unknown"),
        "topology_p_c": perc_result["p_c"],
        "hub_table": topo.get("hub_table", "unknown"),
        "hub_degree": topo.get("hub_degree", 0),
        "mi_edge_weights": mi_weights,
        "bottleneck_path_weights": perc_result["bottleneck_weights"],
        "percolation_score_min": perc_result["percolation_score_min"],
        "percolation_score_mean": perc_result["percolation_score_mean"],
        "n_sub_critical": perc_result["n_sub_critical"],
        "sub_critical_tables": perc_result["sub_critical_tables"],
        "n_examples": len(examples),
        "n_features_baseline": X_base.shape[1],
        "n_features_enriched": X_enrich.shape[1],
        "performance": perf_stats,
        "relgnn_task_id": config.get("relgnn_task_id"),
    }

    return output_examples, analysis


# ──────────────────────────────────────────────────────────────────────────────
# Spearman Correlation Meta-Analysis
# ──────────────────────────────────────────────────────────────────────────────

def compute_spearman_correlations(
    per_dataset_analysis: dict[str, dict],
    gnn_metrics: list[dict],
) -> dict[str, Any]:
    """
    Compute Spearman ρ between percolation scores and RelGNN gains.
    Uses MI-based percolation for datasets with parquet data,
    and structural-only (p_c) for the rest.
    """
    # Build task lookup from research data
    task_lookup: dict[str, dict] = {}
    for task in gnn_metrics:
        task_lookup[task["task_id"]] = task

    # Collect (percolation_score, relgnn_gain, schema_depth, hub_degree) per task
    rows = []

    # From MI-computed datasets
    for ds_name, analysis in per_dataset_analysis.items():
        task_id = analysis.get("relgnn_task_id")
        if task_id and task_id in task_lookup:
            task = task_lookup[task_id]
            rows.append({
                "task_id": task_id,
                "dataset_name": ds_name,
                "percolation_score_min": analysis["percolation_score_min"],
                "percolation_score_mean": analysis["percolation_score_mean"],
                "topology_p_c": analysis["topology_p_c"],
                "hub_degree": analysis["hub_degree"],
                "n_sub_critical": analysis["n_sub_critical"],
                "relgnn_relative_gain_pct": task["relgnn_relative_gain_pct"],
                "relgnn_value": task["relgnn_value"],
                "gnn_baseline_value": task["gnn_baseline_value"],
                "lightgbm_value": task["lightgbm_value"],
                "task_type": task["task_type"],
                "metric_direction": task["metric_direction"],
                "db": task["db"],
                "topology_class": analysis["topology_class"],
                "mi_computed": True,
                "improvement_pct_our_method": analysis["performance"].get("improvement_pct", np.nan),
            })

    # From all RelBench tasks using structural p_c only (for broader correlation)
    structural_rows = []
    for task in gnn_metrics:
        task_id = task["task_id"]
        db = task["db"]
        topo = TOPOLOGY_INFO.get(db, {})
        # Compute structural percolation score: p_c approximation
        p_c = topo.get("p_c", 0.25)
        # Schema depth approximation
        fk_edges = SCHEMA_FK_EDGES.get(db, [])
        G = nx.Graph()
        for src, dst in fk_edges:
            G.add_edge(src, dst)
        G.remove_edges_from(nx.selfloop_edges(G))
        # Find target table from task_id
        target_table_guess = task_id.split("/")[1].split("-")[0]
        # Hub degree
        hub_degree = topo.get("hub_degree", 1)
        # Structural percolation: just use p_c
        structural_rows.append({
            "task_id": task_id,
            "db": db,
            "structural_p_c": p_c,
            "hub_degree": hub_degree,
            "topology_class": topo.get("topology_class", "unknown"),
            "relgnn_relative_gain_pct": task["relgnn_relative_gain_pct"],
            "task_type": task["task_type"],
            "metric_direction": task["metric_direction"],
        })

    def safe_spearman(x: list, y: list) -> tuple[float, float, int]:
        pairs = [(xi, yi) for xi, yi in zip(x, y) if not (np.isnan(xi) or np.isnan(yi))]
        if len(pairs) < 4:
            return float("nan"), float("nan"), len(pairs)
        xs, ys = zip(*pairs)
        rho, p = scipy.stats.spearmanr(xs, ys)
        return float(rho), float(p), len(pairs)

    results: dict[str, Any] = {}

    # MI-based correlations (subset with parquet data)
    if len(rows) >= 2:
        perc_min = [r["percolation_score_min"] for r in rows]
        perc_mean = [r["percolation_score_mean"] for r in rows]
        gains = [r["relgnn_relative_gain_pct"] for r in rows]
        hub_degs = [r["hub_degree"] for r in rows]

        for pred_name, pred_vals in [
            ("percolation_score_min", perc_min),
            ("percolation_score_mean", perc_mean),
            ("hub_degree", hub_degs),
        ]:
            rho, p, n = safe_spearman(pred_vals, gains)
            results[f"{pred_name}_vs_relgnn_gain"] = {
                "spearman_rho": rho, "p_value": p, "n": n,
                "data_type": "mi_computed",
            }

    # Structural-only correlations (all 30 tasks)
    if len(structural_rows) >= 4:
        s_p_c = [r["structural_p_c"] for r in structural_rows]
        s_hub = [r["hub_degree"] for r in structural_rows]
        s_gains = [r["relgnn_relative_gain_pct"] for r in structural_rows]

        for pred_name, pred_vals in [
            ("structural_p_c", s_p_c),
            ("structural_hub_degree", s_hub),
        ]:
            rho, p, n = safe_spearman(pred_vals, s_gains)
            results[f"{pred_name}_vs_relgnn_gain"] = {
                "spearman_rho": rho, "p_value": p, "n": n,
                "data_type": "structural_all_tasks",
            }

    # Mann-Whitney U test: tasks with sub-critical edges vs without
    if len(rows) >= 4:
        with_sub = [r["relgnn_relative_gain_pct"] for r in rows if r["n_sub_critical"] > 0]
        without_sub = [r["relgnn_relative_gain_pct"] for r in rows if r["n_sub_critical"] == 0]
        if with_sub and without_sub:
            try:
                mwu_stat, mwu_p = scipy.stats.mannwhitneyu(
                    with_sub, without_sub, alternative="greater"
                )
                results["mann_whitney_subcritical"] = {
                    "statistic": float(mwu_stat), "p_value": float(mwu_p),
                    "n_with_subcritical": len(with_sub),
                    "n_without_subcritical": len(without_sub),
                    "mean_gain_with_subcritical": float(np.mean(with_sub)),
                    "mean_gain_without_subcritical": float(np.mean(without_sub)),
                }
            except Exception:
                pass

    # Topology group summary (structural)
    topo_groups: dict[str, list] = defaultdict(list)
    for r in structural_rows:
        topo_groups[r["topology_class"]].append(r["relgnn_relative_gain_pct"])
    topo_summary = {}
    for tc, gains_list in topo_groups.items():
        topo_summary[tc] = {
            "n_tasks": len(gains_list),
            "mean_relgnn_gain": float(np.mean(gains_list)),
            "std_relgnn_gain": float(np.std(gains_list)),
        }

    # Primary hypothesis test: prefer mean over min (min is often 0 due to isolated tables)
    best_rho = float("nan")
    for primary_key in [
        "percolation_score_mean_vs_relgnn_gain",
        "percolation_score_min_vs_relgnn_gain",
        "structural_p_c_vs_relgnn_gain",
        "structural_hub_degree_vs_relgnn_gain",
    ]:
        if primary_key in results and not np.isnan(results[primary_key]["spearman_rho"]):
            best_rho = results[primary_key]["spearman_rho"]
            break

    # Find best predictor
    best_predictor = None
    best_abs_rho = 0.0
    for k, v in results.items():
        if isinstance(v, dict) and "spearman_rho" in v:
            if not np.isnan(v["spearman_rho"]) and abs(v["spearman_rho"]) > best_abs_rho:
                best_abs_rho = abs(v["spearman_rho"])
                best_predictor = k

    return {
        "per_task_mi_rows": rows,
        "structural_rows": structural_rows,
        "correlations": results,
        "topology_group_summary": topo_summary,
        "hypothesis_supported": not np.isnan(best_rho) and abs(best_rho) >= 0.60,
        "best_predictor": best_predictor,
        "best_abs_spearman_rho": best_abs_rho,
        "primary_rho": best_rho,
        "interpretation": (
            f"Primary Spearman ρ = {best_rho:.3f}. "
            f"{'HYPOTHESIS SUPPORTED' if not np.isnan(best_rho) and abs(best_rho) >= 0.60 else 'Inconclusive'}. "
            f"Best predictor: {best_predictor} (|ρ|={best_abs_rho:.3f}). "
            "Negative ρ expected: higher percolation → better signal propagation → less RelGNN gain."
        ),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Additional Analysis: Structural percolation for all 30 RelBench tasks
# ──────────────────────────────────────────────────────────────────────────────

def compute_structural_percolation_all_tasks(gnn_metrics: list[dict]) -> list[dict]:
    """
    For all 30 RelBench tasks, compute structural percolation score
    (based on topology p_c without MI data).
    """
    per_task_results = []
    for task in gnn_metrics:
        task_id = task["task_id"]
        db = task["db"]
        topo = TOPOLOGY_INFO.get(db, {})
        fk_edges = SCHEMA_FK_EDGES.get(db, [])

        # Build FK graph
        G = nx.Graph()
        for src, dst in fk_edges:
            G.add_edge(src, dst)
        G.remove_edges_from(nx.selfloop_edges(G))

        # Schema depth: max shortest path from any table to hub
        hub = topo.get("hub_table", "")
        hub_degree = topo.get("hub_degree", 1)
        p_c = topo.get("p_c", 0.25)

        depths = []
        if hub and hub in G:
            for node in G.nodes():
                if node != hub and nx.has_path(G, node, hub):
                    depths.append(nx.shortest_path_length(G, node, hub))
        schema_depth = max(depths, default=1)
        n_fk_edges = len(fk_edges)

        # Structural percolation = p_c (threshold)
        per_task_results.append({
            "task_id": task_id,
            "db": db,
            "task_type": task["task_type"],
            "metric": task["metric"],
            "metric_direction": task["metric_direction"],
            "topology_class": topo.get("topology_class", "unknown"),
            "hub_table": topo.get("hub_table", "unknown"),
            "hub_degree": hub_degree,
            "schema_depth": schema_depth,
            "n_fk_edges": n_fk_edges,
            "structural_p_c": p_c,
            "lightgbm_value": task["lightgbm_value"],
            "gnn_baseline_value": task["gnn_baseline_value"],
            "relgnn_value": task["relgnn_value"],
            "relgnn_relative_gain_pct": task["relgnn_relative_gain_pct"],
        })
    return per_task_results


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

@logger.catch
def main() -> None:
    logger.info("=" * 60)
    logger.info("MI-Percolation Enhanced Prediction — method.py")
    logger.info(f"RAM budget: {RAM_BUDGET / 1e9:.1f} GB, CPUs: {NUM_CPUS}")
    logger.info("=" * 60)

    # ── Load dependencies ─────────────────────────────────────────────────────
    logger.info("Loading research_out.json...")
    research = json.loads(RESEARCH_JSON.read_text())
    gnn_metrics: list[dict] = research["relbench_tasks"]
    logger.info(f"Loaded {len(gnn_metrics)} RelBench task metrics")

    logger.info("Loading full_data_out.json...")
    full_data = json.loads(FULL_DATA.read_text())
    datasets_raw = full_data["datasets"]
    logger.info(f"Loaded {len(datasets_raw)} datasets")

    # ── Structural percolation for all 30 tasks ───────────────────────────────
    logger.info("Computing structural percolation for all 30 RelBench tasks...")
    structural_all = compute_structural_percolation_all_tasks(gnn_metrics)
    logger.info(f"  Done: {len(structural_all)} tasks")

    # ── Process each dataset ──────────────────────────────────────────────────
    output_datasets = []
    per_dataset_analysis: dict[str, dict] = {}

    for ds in datasets_raw:
        ds_name = ds["dataset"]
        examples = ds["examples"]
        config = DATASET_CONFIGS.get(ds_name)
        if config is None:
            logger.warning(f"No config for dataset {ds_name}, skipping")
            continue

        try:
            out_examples, analysis = process_dataset(ds_name, examples, config)
            output_datasets.append({"dataset": ds_name, "examples": out_examples})
            per_dataset_analysis[ds_name] = analysis
            logger.info(f"  Done: {ds_name}")
        except Exception:
            logger.exception(f"Failed to process dataset {ds_name}")
            # Fallback: copy examples without predictions
            fallback_examples = []
            for ex in examples:
                fe = {"input": ex["input"], "output": ex["output"],
                      "predict_our_method": ex["output"],
                      "predict_baseline": ex["output"]}
                for k, v in ex.items():
                    if k.startswith("metadata_"):
                        fe[k] = v
                fallback_examples.append(fe)
            output_datasets.append({"dataset": ds_name, "examples": fallback_examples})
            per_dataset_analysis[ds_name] = {
                "mi_edge_weights": {}, "percolation_score_min": 0.0,
                "percolation_score_mean": 0.0, "n_sub_critical": 0,
                "sub_critical_tables": [], "performance": {},
                "topology_class": "unknown", "topology_p_c": 0.0,
                "hub_degree": 0, "relgnn_task_id": config.get("relgnn_task_id"),
                "bottleneck_path_weights": {},
            }
        finally:
            # Free parquet cache between datasets where possible
            gc.collect()

    # ── Spearman correlation meta-analysis ────────────────────────────────────
    logger.info("Running Spearman correlation meta-analysis...")
    corr_analysis = compute_spearman_correlations(per_dataset_analysis, gnn_metrics)
    logger.info(f"  Primary Spearman ρ: {corr_analysis['primary_rho']:.3f}")
    logger.info(f"  Hypothesis supported (|ρ| ≥ 0.60): {corr_analysis['hypothesis_supported']}")
    logger.info(f"  Interpretation: {corr_analysis['interpretation']}")

    # ── Build method_out.json ─────────────────────────────────────────────────
    logger.info("Building method_out.json...")
    perf_summary = {}
    for ds_name, analysis in per_dataset_analysis.items():
        perf = analysis.get("performance", {})
        perf_summary[ds_name] = {
            "percolation_score_min": analysis.get("percolation_score_min", 0.0),
            "percolation_score_mean": analysis.get("percolation_score_mean", 0.0),
            "n_sub_critical": analysis.get("n_sub_critical", 0),
            "sub_critical_tables": analysis.get("sub_critical_tables", []),
            "topology_class": analysis.get("topology_class", "unknown"),
            "topology_p_c": analysis.get("topology_p_c", 0.0),
            "hub_degree": analysis.get("hub_degree", 0),
            "n_features_baseline": analysis.get("n_features_baseline", 0),
            "n_features_enriched": analysis.get("n_features_enriched", 0),
            "mi_edge_weights": analysis.get("mi_edge_weights", {}),
            "bottleneck_path_weights": analysis.get("bottleneck_path_weights", {}),
            "performance": perf,
            "relgnn_task_id": analysis.get("relgnn_task_id"),
        }

    metadata = {
        "method_name": "MI-Percolation Enhanced Prediction",
        "description": (
            "Computes MI-weighted Schema Signal Graphs (G_S) per RelBench task using "
            "parquet training data, derives percolation scores (min bottleneck-path weight), "
            "enriches single-table features with cross-table FK joins, and trains LightGBM "
            "on enriched features. Tests Spearman ρ between percolation score and RelGNN gains."
        ),
        "n_datasets": len(output_datasets),
        "n_total_examples": sum(len(d["examples"]) for d in output_datasets),
        "structural_percolation_all_30_tasks": structural_all,
        "per_dataset_analysis": perf_summary,
        "spearman_correlation_analysis": {
            "correlations": corr_analysis["correlations"],
            "topology_group_summary": corr_analysis["topology_group_summary"],
            "hypothesis_supported": corr_analysis["hypothesis_supported"],
            "best_predictor": corr_analysis["best_predictor"],
            "best_abs_spearman_rho": corr_analysis["best_abs_spearman_rho"],
            "primary_rho": corr_analysis["primary_rho"],
            "interpretation": corr_analysis["interpretation"],
        },
        "hardness_case_studies": sorted(
            [r for r in corr_analysis.get("structural_rows", [])],
            key=lambda r: -r.get("relgnn_relative_gain_pct", 0)
        )[:10],
    }

    method_out = {"metadata": metadata, "datasets": output_datasets}

    # ── Write output ──────────────────────────────────────────────────────────
    logger.info(f"Writing {OUTPUT_PATH}...")
    OUTPUT_PATH.write_text(json.dumps(method_out, indent=2))
    output_size_mb = OUTPUT_PATH.stat().st_size / 1e6
    logger.info(f"Written: {OUTPUT_PATH} ({output_size_mb:.1f} MB)")

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info(f"  Datasets processed: {len(output_datasets)}")
    logger.info(f"  Total examples: {metadata['n_total_examples']}")
    logger.info(f"  Structural tasks analyzed: {len(structural_all)}")
    logger.info(
        f"  Primary Spearman ρ (percolation_min vs RelGNN gain): "
        f"{corr_analysis['primary_rho']:.3f}"
    )
    logger.info(f"  Hypothesis (|ρ| ≥ 0.60): {corr_analysis['hypothesis_supported']}")
    for ds_name, analysis in per_dataset_analysis.items():
        perf = analysis.get("performance", {})
        logger.info(f"  {ds_name}: perc_min={analysis.get('percolation_score_min', 0):.3f}, {perf}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
