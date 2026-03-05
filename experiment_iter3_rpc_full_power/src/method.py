#!/usr/bin/env python3
"""RPC Full-Power Spearman rho Falsification Test (n=30).

Computes MI-weighted percolation scores for all 30 RelBench tasks and runs
the primary Spearman rho falsification test comparing three predictors
(data-driven MI percolation score, structural-only score, schema depth)
against RelGNN relative performance gain.
"""

import gc
import json
import math
import os
import resource
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import networkx as nx
import numpy as np
import pandas as pd
import psutil
from loguru import logger
from scipy.stats import kendalltau, spearmanr
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import LabelEncoder

# ─── Logging Setup ────────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).parent
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(str(WORKSPACE / "logs" / "run.log"), rotation="30 MB", level="DEBUG")

# ─── Hardware Detection ────────────────────────────────────────────────────────
def _detect_cpus() -> int:
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            return max(1, math.ceil(int(parts[0]) / int(parts[1])))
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
    return psutil.virtual_memory().total / 1e9

NUM_CPUS = _detect_cpus()
TOTAL_RAM_GB = _container_ram_gb()
RAM_BUDGET_GB = min(TOTAL_RAM_GB * 0.6, 16.0)  # 60% of 29GB = ~17GB, cap at 16
RAM_BUDGET = int(RAM_BUDGET_GB * 1e9)
logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f}GB RAM (budget={RAM_BUDGET_GB:.1f}GB)")

# Set resource limit
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))

# ─── Paths ─────────────────────────────────────────────────────────────────────
DATA_BASE = Path("/ai-inventor/aii_pipeline/runs/run__20260305_034133/3_invention_loop/iter_1/gen_art")
RESEARCH_JSON = DATA_BASE / "research_id1_it1__claude-sonnet-4-6/research_out.json"
TABLES_DIR    = DATA_BASE / "data_id2_it1__claude-sonnet-4-6/tables"
RELBENCH_CACHE = DATA_BASE / "data_id2_it1__claude-sonnet-4-6/relbench_cache"

# ─── Constants ─────────────────────────────────────────────────────────────────
MAX_ROWS_PER_TABLE = 5000
DEFAULT_MI_WEIGHT = 0.3  # fallback for failed joins

# Databases that have parquet data available
HAS_PARQUET = {"rel-f1", "rel-stack", "rel-trial", "rel-amazon"}

# Target table per task (entity with Y label)
TASK_TARGET: dict[str, str] = {
    "rel-amazon/user-churn":           "customer",
    "rel-amazon/item-churn":           "product",
    "rel-amazon/user-ltv":             "customer",
    "rel-amazon/item-ltv":             "product",
    "rel-amazon/user-item-purchase":   "review",
    "rel-amazon/user-item-rate":       "review",
    "rel-amazon/user-item-review":     "review",
    "rel-avito/user-visits":           "UserInfo",
    "rel-avito/user-clicks":           "UserInfo",
    "rel-avito/ad-ctr":                "AdsInfo",
    "rel-avito/user-ad-visit":         "AdsInfo",
    "rel-event/user-repeat":           "users",
    "rel-event/user-ignore":           "users",
    "rel-event/user-attendance":       "users",
    "rel-f1/driver-dnf":               "results",
    "rel-f1/driver-top3":              "results",
    "rel-f1/driver-position":          "results",
    "rel-hm/user-churn":               "customer",
    "rel-hm/item-sales":               "article",
    "rel-hm/user-item-purchase":       "customer",
    "rel-stack/user-engagement":       "users",
    "rel-stack/user-badge":            "users",
    "rel-stack/post-votes":            "posts",
    "rel-stack/user-post-comment":     "posts",
    "rel-stack/post-post-related":     "posts",
    "rel-trial/study-outcome":         "studies",
    "rel-trial/study-adverse":         "studies",
    "rel-trial/site-success":          "facilities_studies",
    "rel-trial/condition-sponsor-run": "conditions_studies",
    "rel-trial/site-sponsor-run":      "facilities_studies",
}

# Recommendation tasks → use cross-table proxy MI (no direct Y label available)
RECOMMENDATION_TASKS = {
    "rel-amazon/user-item-purchase",
    "rel-amazon/user-item-rate",
    "rel-amazon/user-item-review",
    "rel-avito/user-ad-visit",
    "rel-hm/user-item-purchase",
    "rel-stack/user-post-comment",
    "rel-stack/post-post-related",
    "rel-trial/condition-sponsor-run",
    "rel-trial/site-sponsor-run",
}

# Task name mapping (what's in the cache folder name)
TASK_CACHE_NAME: dict[str, str] = {
    "rel-f1/driver-dnf":               "driver-dnf",
    "rel-f1/driver-top3":              "driver-top3",
    "rel-f1/driver-position":          "driver-position",
    "rel-stack/user-engagement":       "user-engagement",
    "rel-stack/user-badge":            "user-badge",
    "rel-stack/post-votes":            "post-votes",
    "rel-stack/user-post-comment":     "user-post-comment",
    "rel-stack/post-post-related":     "post-post-related",
    "rel-amazon/user-churn":           "user-churn",
    "rel-amazon/item-churn":           "item-churn",
    "rel-amazon/user-ltv":             "user-ltv",
    "rel-amazon/item-ltv":             "item-ltv",
    "rel-trial/study-outcome":         "study-outcome",
    "rel-trial/study-adverse":         "study-adverse",
    "rel-trial/site-success":          "site-success",
}

# Cache entity key column per task (ID column to join on)
CACHE_ENTITY_KEY: dict[str, str] = {
    "rel-f1/driver-dnf":         "driverId",
    "rel-f1/driver-top3":        "driverId",
    "rel-f1/driver-position":    "driverId",
    "rel-stack/user-engagement": "OwnerUserId",
    "rel-stack/user-badge":      "UserId",
    "rel-stack/post-votes":      "PostId",
    "rel-amazon/user-churn":     "customer_id",
    "rel-amazon/item-churn":     "product_id",
    "rel-amazon/user-ltv":       "customer_id",
    "rel-amazon/item-ltv":       "product_id",
    "rel-trial/study-outcome":   "nct_id",
    "rel-trial/study-adverse":   "nct_id",
    "rel-trial/site-success":    "facility_id",
}

# Cache Y column name per task
CACHE_Y_COL: dict[str, str] = {
    "rel-f1/driver-dnf":         "did_not_finish",
    "rel-f1/driver-top3":        "qualifying",
    "rel-f1/driver-position":    "position",
    "rel-stack/user-engagement": "contribution",
    "rel-stack/user-badge":      "WillGetBadge",
    "rel-stack/post-votes":      "popularity",
    "rel-amazon/user-churn":     "churn",
    "rel-amazon/item-churn":     "churn",
    "rel-amazon/user-ltv":       "ltv",
    "rel-amazon/item-ltv":       "ltv",
    "rel-trial/study-outcome":   "outcome",
    "rel-trial/study-adverse":   "num_of_adverse_events",
    "rel-trial/site-success":    "success_rate",
}

# Self-referential FK edges to EXCLUDE per database
SELF_LOOPS: dict[str, set[tuple[str, str]]] = {
    "rel-stack": {("posts", "posts")},
    "rel-event": {("user_friends", "user_friends")},
}

# Known FK join columns (table_source → target_entity)
# Format: {db: {table_name: (fk_col_in_table, pk_col_in_target_entity)}}
FK_JOIN_HINTS: dict[str, dict[str, tuple[str, str]]] = {
    "rel-f1": {
        "results":               ("driverId",      "driverId"),      # results = target
        "standings":             ("driverId",      "driverId"),      # → drivers
        "qualifying":            ("driverId",      "driverId"),      # → drivers
        "constructor_results":   ("raceId",        "raceId"),
        "constructor_standings": ("raceId",        "raceId"),
        "races":                 ("raceId",        "raceId"),        # for driver-based joins via raceId
    },
    "rel-trial": {
        "outcomes":             ("nct_id",        "nct_id"),
        "outcome_analyses":     ("nct_id",        "nct_id"),
        "drop_withdrawals":     ("nct_id",        "nct_id"),
        "reported_event_totals":("nct_id",        "nct_id"),
        "designs":              ("nct_id",        "nct_id"),
        "eligibilities":        ("nct_id",        "nct_id"),
        "interventions_studies":("nct_id",        "nct_id"),
        "conditions_studies":   ("nct_id",        "nct_id"),
        "facilities_studies":   ("nct_id",        "nct_id"),
        "sponsors_studies":     ("nct_id",        "nct_id"),
    },
    "rel-amazon": {
        "review":               ("customer_id",   "customer_id"),   # for user tasks
    },
    "rel-stack": {
        "posts":                ("OwnerUserId",   "Id"),            # posts → users
        "comments":             ("UserId",        "Id"),
        "badges":               ("UserId",        "Id"),
        "postHistory":          ("UserId",        "Id"),
        "votes":                ("UserId",        "Id"),
    },
}


# ─── Schema Graph Construction ─────────────────────────────────────────────────
def build_schema_graph(fk_edges: list[tuple[str, str]], self_loops: set[tuple[str, str]] = None) -> nx.Graph:
    """Build undirected schema graph, excluding self-referential edges."""
    G = nx.Graph()
    self_loops = self_loops or set()
    for ti, tj in fk_edges:
        if ti == tj:
            continue
        if (ti, tj) in self_loops or (tj, ti) in self_loops:
            continue
        G.add_edge(ti, tj, weight=1.0)
    return G


def compute_schema_depth(G: nx.Graph, target_table: str) -> int:
    """Max hop distance from any other table to the target table."""
    if target_table not in G:
        return 0
    depths = []
    for node in G.nodes():
        if node == target_table:
            continue
        try:
            depths.append(nx.shortest_path_length(G, node, target_table))
        except nx.NetworkXNoPath:
            pass
    return max(depths) if depths else 0


# ─── Feature Preprocessing ─────────────────────────────────────────────────────
def preprocess_table(df: pd.DataFrame, max_rows: int = MAX_ROWS_PER_TABLE,
                     drop_cols: list[str] = None) -> pd.DataFrame:
    """Preprocess a dataframe: sample, encode, return numeric features."""
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42)
    drop_cols = set(drop_cols or [])
    result = {}
    for col in df.columns:
        if col in drop_cols:
            continue
        s = df[col]
        # Skip complex types
        if hasattr(s.iloc[0] if len(s) > 0 else None, '__iter__') and not isinstance(
                s.iloc[0] if len(s) > 0 else '', str):
            continue
        try:
            if s.dtype.kind in ('i', 'u', 'f'):  # numeric
                if s.nunique() > 1:
                    result[col] = s.fillna(s.median())
            elif s.dtype.kind == 'b':  # bool
                result[col] = s.astype(float).fillna(0.0)
            elif s.dtype.kind == 'M':  # datetime
                result[col + "_year"] = s.dt.year.fillna(0).astype(float)
                result[col + "_month"] = s.dt.month.fillna(0).astype(float)
            elif s.dtype.kind == 'O':  # object/string
                nuniq = s.nunique()
                if 2 <= nuniq <= 50:
                    le = LabelEncoder()
                    result[col] = le.fit_transform(s.fillna("__MISSING__").astype(str)).astype(float)
        except Exception:
            pass
    return pd.DataFrame(result, index=df.index)


# ─── MI Computation ─────────────────────────────────────────────────────────────
def compute_table_mi(X: pd.DataFrame, y: np.ndarray, task_type: str) -> float:
    """Sum of per-feature MI scores for table features against Y."""
    X_num = X.select_dtypes(include=[np.number]).fillna(0)
    if X_num.shape[1] == 0 or len(X_num) < 10:
        return 0.0
    if len(X_num) != len(y):
        return 0.0
    try:
        if task_type in ("classification", "recommendation", "binary_classification"):
            y_int = y.astype(int)
            scores = mutual_info_classif(X_num, y_int, random_state=42)
        else:
            scores = mutual_info_regression(X_num, y, random_state=42)
        return float(np.sum(scores))
    except Exception:
        return 0.0


def auto_detect_fk(upstream_df: pd.DataFrame, downstream_df: pd.DataFrame,
                   n_sample: int = 500) -> Optional[tuple[str, str]]:
    """Detect (upstream_col, downstream_col) with max value overlap."""
    best_ratio = 0.0
    best_pair = None
    # Focus on ID-like columns
    down_id_cols = [c for c in downstream_df.columns if "id" in c.lower()][:5]
    up_id_cols = [c for c in upstream_df.columns if "id" in c.lower()][:10]
    for dpk in down_id_cols:
        try:
            dpk_vals = set(downstream_df[dpk].dropna())
        except Exception:
            continue
        if len(dpk_vals) < 2:
            continue
        for uc in up_id_cols:
            try:
                up_sample = upstream_df[uc].dropna()
                if len(up_sample) > n_sample:
                    up_sample = up_sample.sample(n=n_sample, random_state=0)
                up_vals = set(up_sample)
                overlap = len(up_vals & dpk_vals) / max(len(up_vals), 1)
                if overlap > best_ratio:
                    best_ratio = overlap
                    best_pair = (uc, dpk)
            except Exception:
                continue
    if best_ratio > 0.05:
        return best_pair
    return None


def load_and_sample_parquet(path: Path, max_rows: int = MAX_ROWS_PER_TABLE) -> Optional[pd.DataFrame]:
    """Load a parquet file, sampling if needed."""
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=42)
        return df
    except Exception as e:
        logger.warning(f"Failed to load {path}: {e}")
        return None


# ─── Y Label Extraction ─────────────────────────────────────────────────────────
def get_target_entity_with_y(task_id: str, db_name: str, target_table: str,
                              task_type: str) -> Optional[pd.DataFrame]:
    """
    Returns target entity dataframe with Y labels attached.
    Returns None if Y cannot be extracted.
    """
    # Tier 1: Direct column extraction (rel-f1 results table)
    if task_id == "rel-f1/driver-position":
        df = load_and_sample_parquet(TABLES_DIR / db_name / "results.parquet", max_rows=10000)
        if df is not None and "positionOrder" in df.columns:
            df = df.dropna(subset=["positionOrder"])
            df["__Y__"] = df["positionOrder"]
            logger.debug(f"Tier1 Y for {task_id}: {len(df)} rows")
            return df

    if task_id == "rel-f1/driver-top3":
        df = load_and_sample_parquet(TABLES_DIR / db_name / "results.parquet", max_rows=10000)
        if df is not None and "positionOrder" in df.columns:
            df = df.dropna(subset=["positionOrder"])
            df["__Y__"] = (df["positionOrder"] <= 3).astype(int)
            logger.debug(f"Tier1 Y for {task_id}: {len(df)} rows")
            return df

    if task_id == "rel-f1/driver-dnf":
        df = load_and_sample_parquet(TABLES_DIR / db_name / "results.parquet", max_rows=10000)
        if df is not None and "statusId" in df.columns:
            df = df.dropna(subset=["statusId"])
            df["__Y__"] = (df["statusId"] != 1).astype(int)
            logger.debug(f"Tier1 Y for {task_id}: {len(df)} rows")
            return df

    # Skip recommendation tasks
    if task_id in RECOMMENDATION_TASKS:
        return None

    # Tier 2: Relbench cache train split
    cache_name = TASK_CACHE_NAME.get(task_id)
    if cache_name is None:
        logger.debug(f"No cache name for {task_id}")
        return None

    cache_path = RELBENCH_CACHE / db_name / "tasks" / cache_name / "train.parquet"
    if not cache_path.exists():
        logger.debug(f"Cache not found: {cache_path}")
        return None

    cache_entity_key = CACHE_ENTITY_KEY.get(task_id)
    y_col = CACHE_Y_COL.get(task_id)
    if cache_entity_key is None or y_col is None:
        return None

    try:
        cache_df = pd.read_parquet(cache_path)

        # Check Y column exists and is scalar (not array)
        if y_col not in cache_df.columns:
            logger.warning(f"Y column {y_col} not in cache for {task_id}")
            return None

        # Check if Y is array-valued (recommendation)
        sample_val = cache_df[y_col].iloc[0] if len(cache_df) > 0 else None
        if hasattr(sample_val, '__iter__') and not isinstance(sample_val, str):
            logger.debug(f"Y is array-valued for {task_id}, skipping")
            return None

        # Aggregate: take mean Y per entity (handling temporal duplicates)
        if cache_df[cache_entity_key].duplicated().any():
            y_agg = cache_df.groupby(cache_entity_key)[y_col].mean().reset_index()
            y_agg.columns = [cache_entity_key, "__Y__"]
        else:
            y_agg = cache_df[[cache_entity_key, y_col]].copy()
            y_agg.columns = [cache_entity_key, "__Y__"]

        # Load target entity table
        target_pq = TABLES_DIR / db_name / f"{target_table}.parquet"
        if target_pq.exists():
            entity_df = pd.read_parquet(target_pq)
            # Detect the PK column in entity table that matches cache_entity_key
            pk_col = cache_entity_key
            if pk_col not in entity_df.columns:
                # Try case-insensitive match
                matches = [c for c in entity_df.columns if c.lower() == pk_col.lower()]
                if matches:
                    pk_col = matches[0]
                else:
                    # Use cache_df directly with Y
                    merged = y_agg.copy()
                    merged["__Y__"] = merged["__Y__"]
                    merged = merged.dropna(subset=["__Y__"])
                    if len(merged) >= 10:
                        logger.debug(f"Tier2 Y for {task_id} (cache-only): {len(merged)} rows")
                        return merged
                    return None

            # Join entity table with Y labels
            merged = entity_df.merge(y_agg, left_on=pk_col, right_on=cache_entity_key, how="inner")
            if cache_entity_key != pk_col and cache_entity_key in merged.columns:
                merged = merged.drop(columns=[cache_entity_key])
        else:
            # Use cache directly
            merged = y_agg.copy()
            merged = merged.dropna(subset=["__Y__"])

        merged = merged.dropna(subset=["__Y__"])
        if len(merged) < 10:
            logger.warning(f"Too few rows ({len(merged)}) after join for {task_id}")
            return None

        # Sample if needed
        if len(merged) > 10000:
            merged = merged.sample(n=10000, random_state=42)

        logger.debug(f"Tier2 Y for {task_id}: {len(merged)} rows")
        return merged

    except Exception as e:
        logger.exception(f"Failed Tier2 Y for {task_id}: {e}")
        return None


# ─── Per-Edge MI Computation ───────────────────────────────────────────────────
def compute_edge_mi(ti: str, tj: str, db_name: str, target_table: str,
                    entity_df_with_y: Optional[pd.DataFrame],
                    task_type: str) -> float:
    """
    Compute MI weight for FK edge (Ti → Tj).

    Strategy:
    1. If Ti is the target entity: compute MI(Ti features; Y) directly
    2. If Ti references target entity via FK: join and compute MI
    3. Otherwise: cross-table proxy MI between Ti and Tj features
    """
    # --- Case 1: Ti IS the target entity ---
    if ti == target_table and entity_df_with_y is not None:
        y = entity_df_with_y["__Y__"].values
        X = preprocess_table(entity_df_with_y.drop(columns=["__Y__"], errors="ignore"),
                             max_rows=MAX_ROWS_PER_TABLE)
        if len(X) > 0:
            # Align
            n = min(len(X), len(y))
            score = compute_table_mi(X.iloc[:n], y[:n], task_type)
            return max(score, 1e-6) if score > 0 else DEFAULT_MI_WEIGHT
        return DEFAULT_MI_WEIGHT

    # --- Case 2: Ti can be joined to target entity ---
    ti_pq = TABLES_DIR / db_name / f"{ti}.parquet"
    if not ti_pq.exists():
        return DEFAULT_MI_WEIGHT

    try:
        ti_df = pd.read_parquet(ti_pq)
    except Exception:
        return DEFAULT_MI_WEIGHT

    if entity_df_with_y is not None and len(entity_df_with_y) >= 10:
        # Try to find FK join between ti_df and target entity
        fk_pair = None

        # Check hardcoded hints first
        db_hints = FK_JOIN_HINTS.get(db_name, {})
        if ti in db_hints:
            hint_fk, hint_pk = db_hints[ti]
            if hint_fk in ti_df.columns:
                # Check if hint_pk is in entity_df columns
                if hint_pk in entity_df_with_y.columns:
                    fk_pair = (hint_fk, hint_pk)
                elif hint_fk in entity_df_with_y.columns:
                    fk_pair = (hint_fk, hint_fk)

        # If no hint found, try auto-detection
        if fk_pair is None:
            fk_pair = auto_detect_fk(ti_df, entity_df_with_y)

        if fk_pair is not None:
            fk_col, pk_col = fk_pair
            try:
                if fk_col not in ti_df.columns or pk_col not in entity_df_with_y.columns:
                    fk_pair = None
                else:
                    merged = ti_df.merge(
                        entity_df_with_y[[pk_col, "__Y__"]].rename(columns={pk_col: fk_col}),
                        on=fk_col, how="inner"
                    )
                    merged = merged.dropna(subset=["__Y__"])
                    if len(merged) < 10:
                        fk_pair = None
                    else:
                        y = merged["__Y__"].values
                        X = preprocess_table(merged.drop(columns=["__Y__", fk_col], errors="ignore"),
                                            max_rows=MAX_ROWS_PER_TABLE)
                        n = min(len(X), len(y))
                        if n < 10:
                            return DEFAULT_MI_WEIGHT
                        score = compute_table_mi(X.iloc[:n], y[:n], task_type)
                        logger.debug(f"  Edge ({ti}→{tj}): joined MI={score:.4f}")
                        return max(score, 1e-6) if score > 0 else DEFAULT_MI_WEIGHT
            except Exception as e:
                logger.debug(f"  Join failed for ({ti}→{tj}): {e}")

    # --- Case 3: Cross-table proxy MI ---
    tj_pq = TABLES_DIR / db_name / f"{tj}.parquet"
    if not tj_pq.exists():
        return DEFAULT_MI_WEIGHT

    try:
        tj_df = pd.read_parquet(tj_pq)
    except Exception:
        return DEFAULT_MI_WEIGHT

    # Use first numeric column of Tj as proxy Y
    Xi = preprocess_table(ti_df, max_rows=MAX_ROWS_PER_TABLE)
    Xj = preprocess_table(tj_df, max_rows=MAX_ROWS_PER_TABLE)

    if Xj.shape[1] == 0 or Xi.shape[1] == 0:
        return DEFAULT_MI_WEIGHT

    proxy_y = Xj.iloc[:, 0].values
    n = min(len(Xi), len(proxy_y), MAX_ROWS_PER_TABLE)
    if n < 10:
        return DEFAULT_MI_WEIGHT

    score = compute_table_mi(Xi.iloc[:n], proxy_y[:n], "regression")
    logger.debug(f"  Edge ({ti}→{tj}): proxy MI={score:.4f}")
    return max(score, 1e-6) if score > 0 else 0.05  # lower default for proxy


# ─── Max-Bottleneck-Path via MST ──────────────────────────────────────────────
def max_bottleneck_score(mi_weights: dict[tuple[str, str], float], target_table: str) -> float:
    """
    Compute RPC percolation score = min over all non-target tables of their
    max-bottleneck-path weight to target_table.

    Uses NetworkX maximum spanning tree: max bottleneck path between two
    nodes = path in the maximum spanning tree.
    """
    if not mi_weights:
        return 0.0

    # Build undirected graph with MI weights
    G = nx.Graph()
    for (ti, tj), w in mi_weights.items():
        if ti != tj:
            # Add/update edge with max weight if multiple edges exist
            if G.has_edge(ti, tj):
                G[ti][tj]["weight"] = max(G[ti][tj]["weight"], w)
            else:
                G.add_edge(ti, tj, weight=w)

    if target_table not in G.nodes():
        return 0.0

    # Add a virtual hub node to ensure connectivity (fallback 3)
    isolated = [n for n in G.nodes() if not nx.has_path(G, n, target_table) if n != target_table]
    for isolated_node in isolated:
        G.add_edge(isolated_node, target_table, weight=0.001)

    # Compute maximum spanning tree
    try:
        mst = nx.maximum_spanning_tree(G, weight="weight")
    except Exception:
        return 0.0

    # For each non-target node, compute bottleneck via MST path
    per_table_bottleneck = {}
    for node in G.nodes():
        if node == target_table:
            continue
        try:
            path = nx.shortest_path(mst, source=node, target=target_table)
            bottleneck = min(
                mst[path[i]][path[i + 1]]["weight"]
                for i in range(len(path) - 1)
            )
            per_table_bottleneck[node] = bottleneck
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            per_table_bottleneck[node] = 0.0

    if not per_table_bottleneck:
        return 0.0
    return float(min(per_table_bottleneck.values()))


# ─── Bootstrap Spearman CI ────────────────────────────────────────────────────
def bootstrap_spearman_ci(x: np.ndarray, y: np.ndarray,
                           n_bootstrap: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Bootstrap 95% CI for Spearman rho."""
    rng = np.random.default_rng(seed)
    n = len(x)
    boots = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        rho, _ = spearmanr(x[idx], y[idx])
        boots.append(rho)
    return (
        float(np.median(boots)),
        float(np.percentile(boots, 2.5)),
        float(np.percentile(boots, 97.5)),
    )


# ─── Process Single Task ──────────────────────────────────────────────────────
def process_task(t: dict, schemas: dict) -> dict:
    """Process one RelBench task: compute structural and data-driven scores."""
    task_id = t["task_id"]
    db_name = t["db"]
    task_type = t["task_type"]
    target_table = TASK_TARGET.get(task_id, "unknown")

    logger.info(f"Processing: {task_id} (db={db_name}, target={target_table})")

    # Compute gain (sign-adjusted so higher = better for all task types)
    if t["metric_direction"] == "lower_is_better":
        gnn_val = t["gnn_baseline_value"]
        rel_val = t["relgnn_value"]
        if abs(gnn_val) > 1e-9:
            gain = (gnn_val - rel_val) / abs(gnn_val) * 100.0
        else:
            gain = 0.0
    else:
        gnn_val = t["gnn_baseline_value"]
        rel_val = t["relgnn_value"]
        if abs(gnn_val) > 1e-9:
            gain = (rel_val - gnn_val) / abs(gnn_val) * 100.0
        else:
            gain = 0.0

    # Get schema
    sch = schemas.get(db_name)
    if sch is None:
        logger.warning(f"No schema for {db_name}")
        return {**t, "gain": gain, "structural_perc_score": 0.0,
                "data_driven_perc_score": 0.0, "schema_depth": 0,
                "hub_degree": 1, "mi_available": False, "mi_quality": "no_schema"}

    hub_degree = sch["hub_degree"]
    structural_perc_score = 1.0 / max(hub_degree, 1)
    fk_edges_raw = [(e[0], e[1]) for e in sch["fk_edges"]]
    self_loops = SELF_LOOPS.get(db_name, set())
    G_struct = build_schema_graph(fk_edges_raw, self_loops)
    schema_depth = compute_schema_depth(G_struct, target_table)

    result_base = {
        **t,
        "gain": round(gain, 6),
        "structural_perc_score": round(structural_perc_score, 6),
        "schema_depth": schema_depth,
        "hub_degree": hub_degree,
        "topology_class": sch.get("topology_class", "unknown"),
        "target_table": target_table,
    }

    # If no parquet data, use structural fallback
    if db_name not in HAS_PARQUET:
        logger.info(f"  → Structural fallback (no parquet for {db_name})")
        return {
            **result_base,
            "data_driven_perc_score": round(structural_perc_score, 6),
            "mi_available": False,
            "mi_quality": "structural_fallback",
            "mi_weights_raw": {},
        }

    # --- Compute MI weights ---
    # Get Y labels for target entity
    entity_df_with_y = get_target_entity_with_y(task_id, db_name, target_table, task_type)

    if entity_df_with_y is not None:
        mi_quality_prefix = "tier"
    elif task_id in RECOMMENDATION_TASKS:
        mi_quality_prefix = "cross_table_proxy"
        entity_df_with_y = None
    else:
        mi_quality_prefix = "cross_table_proxy"
        entity_df_with_y = None

    # Compute MI for each FK edge
    mi_weights: dict[tuple[str, str], float] = {}
    fk_edges_clean = [(ti, tj) for ti, tj in fk_edges_raw
                      if ti != tj and (ti, tj) not in self_loops and (tj, ti) not in self_loops]

    for ti, tj in fk_edges_clean:
        w = compute_edge_mi(ti, tj, db_name, target_table,
                            entity_df_with_y, task_type)
        mi_weights[(ti, tj)] = w
        logger.debug(f"  Edge ({ti}→{tj}): w={w:.4f}")

    # Determine MI quality
    if entity_df_with_y is not None:
        mi_quality = "tier_2"  # cache-based (default Tier for most tasks)
        if task_id in ("rel-f1/driver-dnf", "rel-f1/driver-top3", "rel-f1/driver-position"):
            mi_quality = "tier_1"  # direct column
        mi_available = True
    else:
        mi_quality = "cross_table_proxy"
        mi_available = True  # We still computed data-driven scores (proxy)

    # Compute bottleneck percolation score
    data_driven_score = max_bottleneck_score(mi_weights, target_table)

    # Free memory
    del entity_df_with_y
    gc.collect()

    mi_weights_str = {f"{k[0]}→{k[1]}": round(v, 6) for k, v in mi_weights.items()}
    logger.info(f"  → data_driven={data_driven_score:.4f}, structural={structural_perc_score:.4f}")

    return {
        **result_base,
        "data_driven_perc_score": round(data_driven_score, 6),
        "mi_available": mi_available,
        "mi_quality": mi_quality,
        "mi_weights_raw": mi_weights_str,
    }


# ─── Sanity Checks ────────────────────────────────────────────────────────────
def run_sanity_checks(tasks: list[dict], schemas: dict) -> None:
    """Sanity checks from the testing plan."""
    logger.info("Running sanity checks...")

    # Check 1: task/schema counts
    assert len(tasks) == 30, f"Expected 30 tasks, got {len(tasks)}"
    assert len(schemas) == 7, f"Expected 7 schemas, got {len(schemas)}"

    site_success = next(t for t in tasks if t["task_id"] == "rel-trial/site-success")
    assert abs(site_success["relgnn_relative_gain_pct"] - 25) < 1, \
        f"site-success gain should be ~25, got {site_success['relgnn_relative_gain_pct']}"
    logger.info("  ✓ Check 1: task/schema counts and site-success gain")

    # Check 2: Parquet availability
    for db in ["rel-f1", "rel-stack", "rel-trial", "rel-amazon"]:
        pq_files = list((TABLES_DIR / db).glob("*.parquet"))
        assert len(pq_files) > 0, f"No parquets for {db}"
        logger.info(f"  ✓ Check 2: {db}: {len(pq_files)} parquets")

    # Check 3: rel-f1 results table
    results_pq = TABLES_DIR / "rel-f1" / "results.parquet"
    results_df = pd.read_parquet(results_pq)
    assert "positionOrder" in results_df.columns, "positionOrder not in results.parquet"
    logger.info(f"  ✓ Check 3: rel-f1/results has positionOrder, {len(results_df)} rows")

    logger.info("All sanity checks passed!")


# ─── Main ─────────────────────────────────────────────────────────────────────
@logger.catch
def main() -> None:
    logger.info("=" * 60)
    logger.info("RPC Full-Power Spearman rho Falsification Test (n=30)")
    logger.info("=" * 60)

    # ── Load Research Data ──
    logger.info(f"Loading research data from {RESEARCH_JSON}")
    research_data = json.loads(RESEARCH_JSON.read_text())

    tasks = research_data["relbench_tasks"]
    schemas = {s["db"]: s for s in research_data["schema_topologies"]}
    logger.info(f"Loaded {len(tasks)} tasks, {len(schemas)} schemas")

    # ── Sanity Checks ──
    try:
        run_sanity_checks(tasks, schemas)
    except Exception:
        logger.exception("Sanity check failed, continuing anyway")

    # ── Process All Tasks ──
    logger.info("Processing all 30 tasks...")
    processed_tasks = []

    for t in tasks:
        try:
            result = process_task(t, schemas)
            processed_tasks.append(result)
        except Exception:
            task_id = t.get("task_id", "unknown")
            logger.exception(f"Failed to process task {task_id}")
            # Fallback result
            processed_tasks.append({
                **t,
                "gain": 0.0,
                "structural_perc_score": 1.0 / max(schemas.get(t["db"], {}).get("hub_degree", 1), 1),
                "data_driven_perc_score": 1.0 / max(schemas.get(t["db"], {}).get("hub_degree", 1), 1),
                "schema_depth": 0,
                "hub_degree": schemas.get(t["db"], {}).get("hub_degree", 1),
                "topology_class": schemas.get(t["db"], {}).get("topology_class", "unknown"),
                "target_table": TASK_TARGET.get(t.get("task_id", ""), "unknown"),
                "mi_available": False,
                "mi_quality": "error",
                "mi_weights_raw": {},
            })
        gc.collect()

    # ── Spearman rho Analysis ──
    logger.info("Computing Spearman rho correlations...")

    gains         = np.array([t["gain"]                   for t in processed_tasks])
    scores_struct = np.array([t["structural_perc_score"]  for t in processed_tasks])
    scores_dd     = np.array([t["data_driven_perc_score"] for t in processed_tasks])
    depths        = np.array([t["schema_depth"]            for t in processed_tasks])
    hub_degs      = np.array([t["hub_degree"]              for t in processed_tasks])

    # Log preliminary check
    amazon_tasks = [t for t in processed_tasks if t["db"] == "rel-amazon"]
    trial_tasks  = [t for t in processed_tasks if t["db"] == "rel-trial"]
    logger.info(f"Amazon struct scores: {[t['structural_perc_score'] for t in amazon_tasks]}")
    logger.info(f"Trial struct scores:  {[t['structural_perc_score'] for t in trial_tasks]}")

    # Additional predictors
    n_tables  = np.array([schemas.get(t["db"], {}).get("n_tables", 0)    for t in processed_tasks])
    n_fk_edges = np.array([schemas.get(t["db"], {}).get("n_fk_edges", 0) for t in processed_tasks])

    # Spearman correlations
    rho_struct, p_struct = spearmanr(scores_struct, gains)
    rho_dd,     p_dd     = spearmanr(scores_dd,     gains)
    rho_depth,  p_depth  = spearmanr(-depths,        gains)  # negate: deeper=harder
    rho_hub,    p_hub    = spearmanr(-hub_degs,       gains)  # negate: higher degree=more complex
    rho_hub_direct, p_hub_direct = spearmanr(hub_degs, gains)  # direct (positive direction)
    rho_ntables, p_ntables = spearmanr(n_tables, gains)
    rho_nfks, p_nfks = spearmanr(n_fk_edges, gains)

    # Kendall tau
    tau_dd,    _  = kendalltau(scores_dd,     gains)
    tau_struct, _ = kendalltau(scores_struct, gains)
    tau_depth,  _ = kendalltau(-depths,       gains)
    tau_hub,    _ = kendalltau(hub_degs,      gains)

    logger.info(f"Structural rho = {rho_struct:.3f} (p={p_struct:.4f})")
    logger.info(f"Data-driven rho = {rho_dd:.3f} (p={p_dd:.4f})")
    logger.info(f"Schema depth rho = {rho_depth:.3f} (p={p_depth:.4f})")
    logger.info(f"Hub degree rho = {rho_hub:.3f} (p={p_hub:.4f})")
    logger.info(f"Hub degree (direct) rho = {rho_hub_direct:.3f} (p={p_hub_direct:.4f})")
    logger.info(f"n_tables rho = {rho_ntables:.3f} (p={p_ntables:.4f})")
    logger.info(f"n_fk_edges rho = {rho_nfks:.3f} (p={p_nfks:.4f})")

    # Bootstrap CIs
    _, ci_lo_s,  ci_hi_s  = bootstrap_spearman_ci(scores_struct, gains)
    _, ci_lo_dd, ci_hi_dd = bootstrap_spearman_ci(scores_dd,     gains)
    _, ci_lo_d,  ci_hi_d  = bootstrap_spearman_ci(-depths,       gains)
    _, ci_lo_h,  ci_hi_h  = bootstrap_spearman_ci(-hub_degs,     gains)

    # Per-task-type breakdown
    task_types = list(set(t["task_type"] for t in processed_tasks))
    per_type_correlations: dict[str, dict] = {}
    for ttype in task_types:
        idx = [i for i, t in enumerate(processed_tasks) if t["task_type"] == ttype]
        if len(idx) >= 3:
            g_sub = gains[idx]
            d_sub = scores_dd[idx]
            rho_t, p_t = spearmanr(d_sub, g_sub)
            per_type_correlations[ttype] = {
                "n": len(idx),
                "mean_gain": float(np.mean(g_sub)),
                "rho_data_driven": round(float(rho_t), 4),
                "pvalue": round(float(p_t), 4),
            }

    # Subset analysis (tasks with direct/cache MI)
    mi_tasks = [t for t in processed_tasks
                if t.get("mi_available") and "proxy" not in t.get("mi_quality", "")]
    logger.info(f"Tasks with direct MI: {len(mi_tasks)}")

    rho_sub = p_sub = ci_lo_sub = ci_hi_sub = None
    if len(mi_tasks) >= 5:
        gains_sub  = np.array([t["gain"]                   for t in mi_tasks])
        scores_sub = np.array([t["data_driven_perc_score"] for t in mi_tasks])
        rho_sub, p_sub = spearmanr(scores_sub, gains_sub)
        _, ci_lo_sub, ci_hi_sub = bootstrap_spearman_ci(scores_sub, gains_sub)
        logger.info(f"Subset rho (n={len(mi_tasks)}) = {rho_sub:.3f} (p={p_sub:.4f})")

    # Verdict
    verdict = (
        "CONFIRMED"  if rho_dd >= 0.60 else
        "BORDERLINE" if rho_dd >= 0.40 else
        "DISCONFIRMED"
    )
    logger.info(f"Verdict: {verdict} (threshold rho=0.60)")

    # ── Build exp_gen_sol_out JSON ──
    logger.info("Building output JSON...")

    spearman_correlations = {
        "structural_perc_score_vs_gain": {
            "rho": round(float(rho_struct), 4), "pvalue": round(float(p_struct), 4),
            "ci_95": [round(ci_lo_s, 4), round(ci_hi_s, 4)],
            "tau": round(float(tau_struct), 4), "n": 30,
        },
        "data_driven_perc_score_vs_gain": {
            "rho": round(float(rho_dd), 4), "pvalue": round(float(p_dd), 4),
            "ci_95": [round(ci_lo_dd, 4), round(ci_hi_dd, 4)],
            "tau": round(float(tau_dd), 4), "n": 30,
        },
        "schema_depth_vs_gain": {
            "rho": round(float(rho_depth), 4), "pvalue": round(float(p_depth), 4),
            "ci_95": [round(ci_lo_d, 4), round(ci_hi_d, 4)],
            "tau": round(float(tau_depth), 4), "n": 30,
        },
        "hub_degree_neg_vs_gain": {
            "rho": round(float(rho_hub), 4), "pvalue": round(float(p_hub), 4),
            "ci_95": [round(ci_lo_h, 4), round(ci_hi_h, 4)],
            "tau": round(float(tau_hub), 4), "n": 30,
            "note": "negated hub_degree (as per plan: higher degree = more complex)",
        },
        "hub_degree_direct_vs_gain": {
            "rho": round(float(rho_hub_direct), 4), "pvalue": round(float(p_hub_direct), 4),
            "n": 30, "note": "direct hub_degree (positive = more complex = higher gain)",
        },
        "n_tables_vs_gain": {
            "rho": round(float(rho_ntables), 4), "pvalue": round(float(p_ntables), 4), "n": 30,
        },
        "n_fk_edges_vs_gain": {
            "rho": round(float(rho_nfks), 4), "pvalue": round(float(p_nfks), 4), "n": 30,
        },
    }
    if rho_sub is not None:
        spearman_correlations["data_driven_subset"] = {
            "rho": round(float(rho_sub), 4), "pvalue": round(float(p_sub), 4),
            "ci_95": [round(ci_lo_sub, 4), round(ci_hi_sub, 4)],
            "n": len(mi_tasks), "note": "tasks with Tier1/2 MI only",
        }

    assessment = {
        "threshold_rho": 0.60,
        "data_driven_passes_threshold": bool(rho_dd >= 0.60),
        "data_driven_beats_structural":  bool(rho_dd > rho_struct),
        "data_driven_beats_depth":       bool(rho_dd > rho_depth),
        "overall_verdict": verdict,
    }

    mi_tiers = {
        "tier_1_direct_column":  sum(1 for t in processed_tasks if t.get("mi_quality") == "tier_1"),
        "tier_2_relbench_cache": sum(1 for t in processed_tasks if t.get("mi_quality") == "tier_2"),
        "tier_4_proxy":          sum(1 for t in processed_tasks if "proxy" in t.get("mi_quality", "")),
        "structural_only":       sum(1 for t in processed_tasks if not t.get("mi_available", False)),
    }

    scores_dd_sorted = sorted(
        [{"task_id": t["task_id"], "score": t["data_driven_perc_score"], "gain": t["gain"]}
         for t in processed_tasks],
        key=lambda x: x["score"]
    )

    schema_analysis = {
        "tasks_sorted_by_data_driven_score": scores_dd_sorted,
        "sub_critical_threshold": float(np.median(scores_dd)),
        "n_sub_critical_tasks": int(np.sum(scores_dd < np.median(scores_dd))),
        "per_task_type_breakdown": per_type_correlations,
        "correlation_summary": {
            "best_predictor": max(
                [("schema_depth_neg", abs(rho_depth)),
                 ("hub_degree_direct", abs(rho_hub_direct)),
                 ("n_tables", abs(rho_ntables)),
                 ("data_driven_perc_score", abs(rho_dd)),
                 ("structural_perc_score", abs(rho_struct))],
                key=lambda x: x[1]
            )[0],
            "max_abs_rho": round(max(abs(rho_depth), abs(rho_hub_direct),
                                    abs(rho_ntables), abs(rho_dd), abs(rho_struct)), 4),
        },
    }

    raw_arrays = {
        "task_ids":                [t["task_id"] for t in processed_tasks],
        "gains":                   [round(t["gain"], 4) for t in processed_tasks],
        "structural_perc_scores":  [round(t["structural_perc_score"], 4) for t in processed_tasks],
        "data_driven_perc_scores": [round(t["data_driven_perc_score"], 4) for t in processed_tasks],
        "schema_depths":           [t["schema_depth"] for t in processed_tasks],
        "hub_degrees":             [t["hub_degree"] for t in processed_tasks],
        "n_tables":                [schemas.get(t["db"], {}).get("n_tables", 0) for t in processed_tasks],
        "n_fk_edges":              [schemas.get(t["db"], {}).get("n_fk_edges", 0) for t in processed_tasks],
        "task_types":              [t["task_type"] for t in processed_tasks],
    }

    # Build per-task examples in exp_gen_sol_out format
    examples: list[dict] = []
    for t in processed_tasks:
        # Input: JSON description of task schema context
        input_dict = {
            "task_id": t["task_id"],
            "db": t["db"],
            "task_type": t["task_type"],
            "topology_class": t.get("topology_class", "unknown"),
            "hub_degree": t.get("hub_degree", 1),
            "schema_depth": t.get("schema_depth", 0),
            "structural_perc_score": t.get("structural_perc_score", 0.0),
            "n_tables": schemas.get(t["db"], {}).get("n_tables", 0),
            "n_fk_edges": schemas.get(t["db"], {}).get("n_fk_edges", 0),
            "metric": t.get("metric", ""),
            "metric_direction": t.get("metric_direction", ""),
            "gnn_baseline": t.get("gnn_baseline_value", 0.0),
            "relgnn_value": t.get("relgnn_value", 0.0),
        }
        # Output: actual RelGNN relative gain
        output_str = str(round(t["gain"], 4))

        example: dict[str, Any] = {
            "input": json.dumps(input_dict),
            "output": output_str,
            "predict_data_driven_perc_score": str(round(t.get("data_driven_perc_score", 0.0), 6)),
            "predict_structural_perc_score":  str(round(t.get("structural_perc_score", 0.0), 6)),
            "predict_schema_depth_neg":       str(round(-t.get("schema_depth", 0), 2)),
            "predict_hub_degree_neg":         str(round(-t.get("hub_degree", 1), 2)),
            "metadata_task_id":               t["task_id"],
            "metadata_db":                    t["db"],
            "metadata_task_type":             t["task_type"],
            "metadata_topology_class":        t.get("topology_class", "unknown"),
            "metadata_hub_degree":            t.get("hub_degree", 1),
            "metadata_schema_depth":          t.get("schema_depth", 0),
            "metadata_mi_quality":            t.get("mi_quality", "unknown"),
            "metadata_mi_available":          t.get("mi_available", False),
            "metadata_structural_score":      round(t.get("structural_perc_score", 0.0), 6),
            "metadata_data_driven_score":     round(t.get("data_driven_perc_score", 0.0), 6),
            "metadata_relgnn_gain":           round(t.get("gain", 0.0), 4),
            "metadata_gnn_baseline":          t.get("gnn_baseline_value", 0.0),
            "metadata_relgnn_value":          t.get("relgnn_value", 0.0),
            "metadata_mi_weights_raw":        t.get("mi_weights_raw", {}),
        }
        examples.append(example)

    output_json = {
        "metadata": {
            "experiment": "experiment_iter3_dir1",
            "description": "RPC Full-Power Spearman rho Falsification Test (n=30)",
            "n_tasks_total": 30,
            "n_tasks_with_mi": sum(1 for t in processed_tasks if t.get("mi_available")),
            "spearman_correlations": spearman_correlations,
            "assessment": assessment,
            "mi_computation_tiers": mi_tiers,
            "schema_analysis": schema_analysis,
            "raw_arrays_for_plotting": raw_arrays,
        },
        "datasets": [
            {
                "dataset": "relbench_30tasks_rpc_falsification",
                "examples": examples,
            }
        ],
    }

    # ── Write Output ──
    output_path = WORKSPACE / "method_out.json"
    output_path.write_text(json.dumps(output_json, indent=2))
    logger.info(f"Saved output to {output_path}")
    logger.info(f"File size: {output_path.stat().st_size / 1e6:.1f} MB")

    # Summary
    logger.info("=" * 60)
    logger.info(f"RESULTS SUMMARY:")
    logger.info(f"  Data-driven rho = {rho_dd:.3f} (p={p_dd:.4f}), CI=[{ci_lo_dd:.3f}, {ci_hi_dd:.3f}]")
    logger.info(f"  Structural   rho = {rho_struct:.3f} (p={p_struct:.4f})")
    logger.info(f"  Schema depth rho = {rho_depth:.3f} (p={p_depth:.4f})")
    logger.info(f"  Hub degree   rho = {rho_hub:.3f} (p={p_hub:.4f})")
    logger.info(f"  Verdict: {verdict}")
    logger.info(f"  MI computation: {mi_tiers}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
