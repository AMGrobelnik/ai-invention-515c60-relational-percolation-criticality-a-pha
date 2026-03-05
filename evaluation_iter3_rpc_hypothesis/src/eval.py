#!/usr/bin/env python3
"""
RPC Hypothesis Final Evaluation: Partial Correlations, All Three Criteria, Case Studies & Verdict.

Synthesizes exp_id1_it2 (30-task structural + 8-task MI percolation scores, Spearman rho=0.451)
and exp_id2_it2 (8-task CBS validation, sub-critical mean Delta=5.0%, MW p=0.227) into a final
verdict. Evaluates criteria (a) Spearman rho, (b) CBS group comparison, (c) super-critical
specificity. Output: eval_out.json conforming to exp_eval_sol_out schema.
"""

import json
import math
import os
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
from loguru import logger
from scipy import stats

# ─── Logging ────────────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
Path("logs").mkdir(exist_ok=True)
logger.add("logs/eval.log", rotation="30 MB", level="DEBUG")

# ─── Hardware / Memory limits ─────────────────────────────────────────────────

def _detect_cpus() -> int:
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            return math.ceil(int(parts[0]) / int(parts[1]))
    except (FileNotFoundError, ValueError):
        pass
    try:
        q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        p = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if q > 0:
            return math.ceil(q / p)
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
RAM_BUDGET = int(min(4.0, TOTAL_RAM_GB * 0.15) * 1024**3)  # conservative: 4GB cap
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))

logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f}GB RAM, RAM budget={RAM_BUDGET / 1e9:.1f}GB")

# ─── Paths ───────────────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).parent
EXP1_DIR = Path(
    "/ai-inventor/aii_pipeline/runs/run__20260305_034133/3_invention_loop/iter_2/gen_art/exp_id1_it2__claude-sonnet-4-6"
)
EXP2_DIR = Path(
    "/ai-inventor/aii_pipeline/runs/run__20260305_034133/3_invention_loop/iter_2/gen_art/exp_id2_it2__claude-sonnet-4-6"
)

# ─── Helpers ─────────────────────────────────────────────────────────────────

def safe_float(x: Any) -> float:
    """Convert to float, returning NaN if not convertible."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def spearman_bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    rng_seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap 95% CI for Spearman rho via manual resampling (handles constant arrays)."""
    rng = np.random.default_rng(rng_seed)
    n = len(x)
    if n < 4:
        return float("nan"), float("nan")
    boot_rhos = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        # Skip degenerate samples
        if np.std(xb) == 0 or np.std(yb) == 0:
            continue
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho, _ = stats.spearmanr(xb, yb)
        if np.isfinite(rho):
            boot_rhos.append(rho)
    if len(boot_rhos) < 10:
        return float("nan"), float("nan")
    alpha = 1 - confidence_level
    ci_low = float(np.percentile(boot_rhos, 100 * alpha / 2))
    ci_high = float(np.percentile(boot_rhos, 100 * (1 - alpha / 2)))
    return ci_low, ci_high


def compute_spearman(x: list, y: list, label: str) -> dict:
    """Compute Spearman rho with p-value and bootstrap CI."""
    xa, ya = np.array(x, dtype=float), np.array(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    n = int(len(xa))
    if n < 3:
        logger.warning(f"[{label}] n={n} < 3, returning NaN")
        return {"spearman_rho": float("nan"), "p_value": float("nan"), "n": n, "ci_low": float("nan"), "ci_high": float("nan")}
    rho, p = stats.spearmanr(xa, ya)
    ci_low, ci_high = spearman_bootstrap_ci(xa, ya)
    logger.info(f"[{label}] Spearman rho={rho:.4f}, p={p:.4f}, n={n}, 95%CI=[{ci_low:.4f},{ci_high:.4f}]")
    return {"spearman_rho": float(rho), "p_value": float(p), "n": n, "ci_low": ci_low, "ci_high": ci_high}


def partial_spearman_corr(x: list, y: list, covar: list, label: str) -> dict:
    """Partial Spearman rho controlling for covariate using pingouin."""
    try:
        import pingouin as pg
        df = pd.DataFrame({"x": x, "y": y, "covar": covar})
        df = df.dropna()
        n = len(df)
        if n < 5:
            logger.warning(f"[{label}] partial corr: n={n} < 5, df={n-3} < 2 — insufficient_df")
            return {"partial_rho": float("nan"), "p_value": float("nan"), "n": n, "df": n - 3, "note": "insufficient_df"}
        result = pg.partial_corr(data=df, x="x", y="y", covar="covar", method="spearman")
        rho = float(result["r"].iloc[0])
        # pingouin column name differs by version: 'p-val' or 'p_val'
        p_col = "p-val" if "p-val" in result.columns else "p_val"
        p = float(result[p_col].iloc[0])
        df_val = int(result["n"].iloc[0]) - 3
        logger.info(f"[{label}] Partial Spearman rho={rho:.4f}, p={p:.4f}, n={n}, df={df_val}")
        return {"partial_rho": rho, "p_value": p, "n": n, "df": df_val}
    except Exception:
        logger.exception(f"[{label}] partial_corr failed")
        return {"partial_rho": float("nan"), "p_value": float("nan"), "n": len(x), "df": len(x) - 3, "note": "error"}


# ─── Load data ────────────────────────────────────────────────────────────────

@logger.catch
def load_exp1(path: Path) -> dict:
    logger.info(f"Loading exp1 from {path}")
    with open(path) as f:
        data = json.load(f)
    meta = data["metadata"]
    logger.info(
        f"Exp1: {meta['n_datasets']} datasets, {meta['n_total_examples']} examples, "
        f"{len(meta['structural_percolation_all_30_tasks'])} structural tasks, "
        f"{len(meta['per_dataset_analysis'])} MI tasks"
    )
    return data


@logger.catch
def load_exp2(path: Path) -> dict:
    logger.info(f"Loading exp2 from {path}")
    with open(path) as f:
        data = json.load(f)
    meta = data["metadata"]
    logger.info(
        f"Exp2: {len(meta['task_results'])} CBS tasks, "
        f"sub_critical n={meta['statistical_tests']['n_sub_critical']}, "
        f"super_critical n={meta['statistical_tests']['n_super_critical']}"
    )
    return data


# ─── Build DataFrames ─────────────────────────────────────────────────────────

def build_df30(meta1: dict) -> pd.DataFrame:
    """30-task structural percolation DataFrame."""
    rows = []
    for t in meta1["structural_percolation_all_30_tasks"]:
        rows.append({
            "task_id": t["task_id"],
            "db": t["db"],
            "task_type": t["task_type"],
            "topology_class": t["topology_class"],
            "hub_degree": t["hub_degree"],
            "structural_p_c": t["structural_p_c"],
            "lightgbm_value": t["lightgbm_value"],
            "gnn_baseline_value": t["gnn_baseline_value"],
            "relgnn_value": t["relgnn_value"],
            "relgnn_gain_pct": t["relgnn_relative_gain_pct"],
            "metric_direction": t.get("metric_direction", "higher_is_better"),
        })
    df = pd.DataFrame(rows)
    logger.info(f"df30: {len(df)} tasks, topology: {dict(df['topology_class'].value_counts())}")
    return df


def build_df_mi(meta1: dict, df30: pd.DataFrame) -> pd.DataFrame:
    """MI-computed tasks DataFrame (8 tasks with relgnn_task_id != null)."""
    # Build gain lookup from df30
    gain_lookup = dict(zip(df30["task_id"], df30["relgnn_gain_pct"]))
    type_lookup = dict(zip(df30["task_id"], df30["task_type"]))
    topo_lookup = dict(zip(df30["task_id"], df30["topology_class"]))
    struct_pc_lookup = dict(zip(df30["task_id"], df30["structural_p_c"]))
    hub_lookup = dict(zip(df30["task_id"], df30["hub_degree"]))

    rows = []
    for dataset_key, v in meta1["per_dataset_analysis"].items():
        relgnn_id = v.get("relgnn_task_id")
        if relgnn_id is None:
            continue  # skip tasks without RelGNN mapping (ratebeer tasks)
        gain = gain_lookup.get(relgnn_id)
        task_type_raw = type_lookup.get(relgnn_id, "unknown")
        topo = topo_lookup.get(relgnn_id, v.get("topology_class", "unknown"))
        struct_pc = struct_pc_lookup.get(relgnn_id, v.get("topology_p_c", float("nan")))
        hub_deg = hub_lookup.get(relgnn_id, v.get("hub_degree", float("nan")))

        # Check MI edge weights for anomalies
        mi_weights = v.get("mi_edge_weights", {})
        max_mi = max(mi_weights.values()) if mi_weights else 0.0
        n_mi_above_1 = sum(1 for w in mi_weights.values() if w > 1.0)

        rows.append({
            "dataset_key": dataset_key,
            "relgnn_task_id": relgnn_id,
            "percolation_score_mean": v["percolation_score_mean"],
            "percolation_score_min": v["percolation_score_min"],
            "topology_p_c": v["topology_p_c"],
            "n_sub_critical": v.get("n_sub_critical", float("nan")),
            "relgnn_gain_pct": float(gain) if gain is not None else float("nan"),
            "task_type": task_type_raw,
            "task_type_binary": 1 if task_type_raw == "classification" else 0,
            "topology_class": topo,
            "structural_p_c": struct_pc,
            "hub_degree": hub_deg,
            "max_mi_edge_weight": max_mi,
            "n_mi_above_1": n_mi_above_1,
        })

    df = pd.DataFrame(rows)
    logger.info(
        f"df_mi: {len(df)} tasks with relgnn_task_id. "
        f"perc_means: {df['percolation_score_mean'].tolist()}"
    )
    return df


def build_df_cbs(meta2: dict) -> pd.DataFrame:
    """CBS task DataFrame from exp2."""
    rows = []
    for t in meta2["task_results"]:
        mi_weights = t.get("mi_edge_weights", {})
        max_mi = max(mi_weights.values()) if mi_weights else 0.0
        n_mi_above_1 = sum(1 for w in mi_weights.values() if w > 1.0)

        rows.append({
            "task_id": t["task_id"],
            "db": t["db"],
            "task_type": t["task_type"],
            "sub_critical_flag": t["sub_critical_flag"],
            "expected_criticality": t["expected_criticality"],
            "classification_matches_prior": t["classification_matches_prior"],
            "percolation_deficit": t["percolation_deficit"],
            "min_bottleneck_weight": t["min_bottleneck_weight"],
            "p_c": t["p_c"],
            "delta_cbs": t["delta_cbs"],
            "metric_name": t["metric_name"],
            "metric_direction": t["metric_direction"],
            "max_mi_edge_weight": max_mi,
            "n_mi_above_1": n_mi_above_1,
        })

    df = pd.DataFrame(rows)
    logger.info(
        f"df_cbs: {len(df)} tasks. sub_critical={df['sub_critical_flag'].sum()}, "
        f"super_critical={(~df['sub_critical_flag']).sum()}"
    )
    return df


# ─── Criterion (a): Spearman rho ──────────────────────────────────────────────

def criterion_a_analysis(df_mi: pd.DataFrame, df30: pd.DataFrame) -> dict:
    logger.info("=== CRITERION (a): Spearman rho analysis ===")
    results = {}

    # Primary: spearmanr on df_mi (n=8)
    primary = compute_spearman(
        df_mi["percolation_score_mean"].tolist(),
        df_mi["relgnn_gain_pct"].tolist(),
        label="primary_perc_mean_vs_relgnn_gain_n8"
    )
    results["primary_spearman"] = primary

    # Also test percolation_score_min on df_mi
    min_corr = compute_spearman(
        df_mi["percolation_score_min"].tolist(),
        df_mi["relgnn_gain_pct"].tolist(),
        label="perc_min_vs_relgnn_gain_n8"
    )
    results["perc_min_spearman"] = min_corr

    # Variance of percolation_score_min — all zeros → NaN?
    var_perc_min = float(np.var(df_mi["percolation_score_min"].values))
    n_zero_min = int((df_mi["percolation_score_min"] == 0.0).sum())
    results["percolation_score_min_variance"] = var_perc_min
    results["n_zero_perc_min"] = n_zero_min
    logger.info(f"percolation_score_min variance={var_perc_min:.6e}, n_zeros={n_zero_min}/{len(df_mi)}")

    # Structural: spearmanr on df30
    struct_corr = compute_spearman(
        df30["structural_p_c"].tolist(),
        df30["relgnn_gain_pct"].tolist(),
        label="structural_p_c_vs_relgnn_gain_n30"
    )
    results["structural_spearman"] = struct_corr

    # Hub-degree: spearmanr on df30
    hub_corr = compute_spearman(
        df30["hub_degree"].tolist(),
        df30["relgnn_gain_pct"].tolist(),
        label="hub_degree_vs_relgnn_gain_n30"
    )
    results["hub_degree_spearman"] = hub_corr

    # Partial rho: control for task_type_binary
    partial = partial_spearman_corr(
        df_mi["percolation_score_mean"].tolist(),
        df_mi["relgnn_gain_pct"].tolist(),
        df_mi["task_type_binary"].tolist(),
        label="partial_perc_mean_vs_relgnn_controlling_task_type"
    )
    results["partial_spearman"] = partial

    # Sensitivity: remove top-3 tasks by relgnn_gain_pct
    df_top3_removed = df_mi.nsmallest(len(df_mi) - 3, "relgnn_gain_pct")
    sensitivity_top3 = compute_spearman(
        df_top3_removed["percolation_score_mean"].tolist(),
        df_top3_removed["relgnn_gain_pct"].tolist(),
        label="sensitivity_top3_removed_n5"
    )
    results["sensitivity_remove_top3_spearman"] = sensitivity_top3
    results["sensitivity_delta_rho"] = float(
        sensitivity_top3["spearman_rho"] - primary["spearman_rho"]
    ) if not math.isnan(sensitivity_top3["spearman_rho"]) else float("nan")

    # Within-topology rho: STAR (n=13) and GENERAL (n=7) subsets of df30
    df_star = df30[df30["topology_class"] == "star"]
    df_general = df30[df30["topology_class"] == "general"]
    star_corr = compute_spearman(
        df_star["structural_p_c"].tolist(),
        df_star["relgnn_gain_pct"].tolist(),
        label=f"within_star_n{len(df_star)}"
    )
    general_corr = compute_spearman(
        df_general["structural_p_c"].tolist(),
        df_general["relgnn_gain_pct"].tolist(),
        label=f"within_general_n{len(df_general)}"
    )
    results["within_star_spearman"] = {**star_corr, "n_tasks": len(df_star)}
    results["within_general_spearman"] = {**general_corr, "n_tasks": len(df_general)}

    # Sign check: positive ρ observed vs negative predicted
    rho = primary["spearman_rho"]
    sign_correct = not math.isnan(rho) and rho < 0  # predicted: negative
    results["sign_correct_direction"] = sign_correct
    results["sign_observed"] = "positive" if (not math.isnan(rho) and rho > 0) else "negative" if (not math.isnan(rho) and rho < 0) else "zero_or_nan"
    results["sign_predicted"] = "negative"

    # Threshold check: rho >= 0.60 at n >= 20
    threshold_rho = 0.60
    threshold_n = 20
    met_rho = not math.isnan(rho) and abs(rho) >= threshold_rho
    met_n = primary["n"] >= threshold_n
    met_sign = sign_correct
    results["criterion_a_threshold_rho"] = threshold_rho
    results["criterion_a_threshold_n"] = threshold_n
    results["criterion_a_met"] = bool(met_rho and met_n and met_sign)
    results["criterion_a_reasons_failed"] = []
    if not met_rho:
        results["criterion_a_reasons_failed"].append(f"|rho|={abs(rho):.4f} < threshold={threshold_rho}")
    if not met_n:
        results["criterion_a_reasons_failed"].append(f"n={primary['n']} < {threshold_n}")
    if not met_sign:
        results["criterion_a_reasons_failed"].append(f"sign wrong: observed={results['sign_observed']}, predicted=negative")
    results["criterion_a_verdict"] = "DISCONFIRMED" if not results["criterion_a_met"] else "CONFIRMED"
    logger.info(
        f"Criterion (a): rho={rho:.4f}, n={primary['n']}, "
        f"met={results['criterion_a_met']}, verdict={results['criterion_a_verdict']}"
    )
    return results


# ─── Criterion (b): CBS group comparison ──────────────────────────────────────

def criterion_b_analysis(df_cbs: pd.DataFrame, meta2: dict) -> dict:
    logger.info("=== CRITERION (b): CBS group comparison ===")
    results = {}

    sub_df = df_cbs[df_cbs["sub_critical_flag"] == True]
    sup_df = df_cbs[df_cbs["sub_critical_flag"] == False]

    sub_deltas = sub_df["delta_cbs"].tolist()
    sup_deltas = sup_df["delta_cbs"].tolist()

    logger.info(f"Sub-critical deltas (n={len(sub_deltas)}): {sub_deltas}")
    logger.info(f"Super-critical deltas (n={len(sup_deltas)}): {sup_deltas}")

    # Recompute from scratch
    mean_sub = float(np.mean(sub_deltas))
    mean_sup = float(np.mean(sup_deltas))
    std_sub = float(np.std(sub_deltas, ddof=1)) if len(sub_deltas) > 1 else float("nan")
    std_sup = float(np.std(sup_deltas, ddof=1)) if len(sup_deltas) > 1 else float("nan")
    results["sub_critical_delta_cbs_values"] = sub_deltas
    results["super_critical_delta_cbs_values"] = sup_deltas
    results["n_sub_critical"] = len(sub_deltas)
    results["n_super_critical"] = len(sup_deltas)
    results["mean_sub_critical_delta_cbs"] = mean_sub
    results["mean_super_critical_delta_cbs"] = mean_sup
    results["std_sub_critical_delta_cbs"] = std_sub
    results["std_super_critical_delta_cbs"] = std_sup

    # Mann-Whitney U one-sided
    if len(sub_deltas) >= 2 and len(sup_deltas) >= 2:
        u_stat, mw_p = stats.mannwhitneyu(sub_deltas, sup_deltas, alternative="greater")
        results["mannwhitney_u"] = float(u_stat)
        results["mannwhitney_pvalue"] = float(mw_p)
    else:
        results["mannwhitney_u"] = float("nan")
        results["mannwhitney_pvalue"] = float("nan")
    logger.info(
        f"Mann-Whitney U={results['mannwhitney_u']:.1f}, p={results['mannwhitney_pvalue']:.4f}"
    )

    # Identify outlier: rel-ratebeer/beer_ratings-total_score (Δ=21.95%)
    outlier_task = "rel-ratebeer/beer_ratings-total_score"
    sub_no_outlier = sub_df[sub_df["task_id"] != outlier_task]["delta_cbs"].tolist()
    results["outlier_task"] = outlier_task
    results["outlier_delta_cbs"] = float(
        sub_df[sub_df["task_id"] == outlier_task]["delta_cbs"].values[0]
        if outlier_task in sub_df["task_id"].values else float("nan")
    )
    results["n_sub_without_outlier"] = len(sub_no_outlier)

    # Sensitivity: recompute without outlier
    if sub_no_outlier:
        mean_sub_no_out = float(np.mean(sub_no_outlier))
        if len(sub_no_outlier) >= 2 and len(sup_deltas) >= 2:
            u_no_out, mw_p_no_out = stats.mannwhitneyu(sub_no_outlier, sup_deltas, alternative="greater")
            results["mannwhitney_pvalue_no_outlier"] = float(mw_p_no_out)
            results["mannwhitney_u_no_outlier"] = float(u_no_out)
        else:
            results["mannwhitney_pvalue_no_outlier"] = float("nan")
            results["mannwhitney_u_no_outlier"] = float("nan")
        results["mean_sub_no_outlier_delta_cbs"] = mean_sub_no_out
    else:
        results["mean_sub_no_outlier_delta_cbs"] = float("nan")
        results["mannwhitney_pvalue_no_outlier"] = float("nan")
        results["mannwhitney_u_no_outlier"] = float("nan")
    logger.info(
        f"Without outlier: mean_sub={results['mean_sub_no_outlier_delta_cbs']:.4f}, "
        f"MW p={results['mannwhitney_pvalue_no_outlier']:.4f}"
    )

    # Weak threshold check: p < 0.10
    results["p_threshold_strict"] = 0.05
    results["p_threshold_weak"] = 0.10
    results["p_meets_weak"] = bool(results["mannwhitney_pvalue"] < results["p_threshold_weak"])
    results["p_meets_strict"] = bool(results["mannwhitney_pvalue"] < results["p_threshold_strict"])

    # Threshold: mean_sub >= 5% AND p < 0.05
    threshold_mean = 0.05  # 5%
    met_mean = mean_sub >= threshold_mean
    met_p = results["mannwhitney_pvalue"] < 0.05
    results["criterion_b_threshold_mean"] = threshold_mean
    results["criterion_b_met_mean"] = bool(met_mean)
    results["criterion_b_met_p"] = bool(met_p)
    results["criterion_b_met"] = bool(met_mean and met_p)
    results["criterion_b_directional_gap"] = bool(mean_sub > mean_sup)
    results["criterion_b_verdict"] = (
        "PARTIALLY_CONFIRMED" if (results["criterion_b_directional_gap"] and not met_p)
        else "CONFIRMED" if results["criterion_b_met"]
        else "DISCONFIRMED"
    )
    logger.info(
        f"Criterion (b): mean_sub={mean_sub:.4f}, mean_sup={mean_sup:.4f}, "
        f"p={results['mannwhitney_pvalue']:.4f}, verdict={results['criterion_b_verdict']}"
    )
    return results


# ─── Criterion (c): Super-critical specificity t-test ─────────────────────────

def criterion_c_analysis(df_cbs: pd.DataFrame) -> dict:
    logger.info("=== CRITERION (c): Super-critical specificity t-test ===")
    results = {}

    sup_df = df_cbs[df_cbs["sub_critical_flag"] == False]
    sup_deltas = sup_df["delta_cbs"].tolist()
    logger.info(f"Super-critical deltas: {sup_deltas} (n={len(sup_deltas)})")

    # One-sample t-test against H0: mean=0
    if len(sup_deltas) >= 2:
        t_stat, t_p = stats.ttest_1samp(sup_deltas, popmean=0.0)
        results["ttest_t_statistic"] = float(t_stat)
        results["ttest_pvalue"] = float(t_p)
        results["ttest_n"] = len(sup_deltas)
    else:
        results["ttest_t_statistic"] = float("nan")
        results["ttest_pvalue"] = float("nan")
        results["ttest_n"] = len(sup_deltas)
    logger.info(
        f"Super-critical t-test: t={results['ttest_t_statistic']:.4f}, "
        f"p={results['ttest_pvalue']:.4f}"
    )

    # Identify misclassified super-critical task
    misclassified_sup = sup_df[sup_df["expected_criticality"] != "super_critical"]
    results["misclassified_super_critical_tasks"] = misclassified_sup["task_id"].tolist()
    logger.info(f"Misclassified super-critical: {results['misclassified_super_critical_tasks']}")

    # Repeat excluding misclassified
    sup_correct = sup_df[sup_df["expected_criticality"] == "super_critical"]["delta_cbs"].tolist()
    results["n_super_correct"] = len(sup_correct)
    logger.info(f"Correctly classified super-critical deltas: {sup_correct} (n={len(sup_correct)})")
    if len(sup_correct) >= 2:
        t2, p2 = stats.ttest_1samp(sup_correct, popmean=0.0)
        results["ttest_t_excluding_misclassified"] = float(t2)
        results["ttest_p_excluding_misclassified"] = float(p2)
    else:
        results["ttest_t_excluding_misclassified"] = float("nan")
        results["ttest_p_excluding_misclassified"] = float("nan")
        logger.warning(f"Not enough correctly classified super-critical tasks (n={len(sup_correct)}) for t-test")

    # Criterion (c) is CONFIRMED if p > 0.05 (fail to reject null of no effect)
    results["criterion_c_threshold"] = 0.05
    results["criterion_c_met"] = bool(results["ttest_pvalue"] > 0.05)
    results["criterion_c_verdict"] = "CONFIRMED" if results["criterion_c_met"] else "DISCONFIRMED"
    logger.info(
        f"Criterion (c): p={results['ttest_pvalue']:.4f}, "
        f"met={results['criterion_c_met']}, verdict={results['criterion_c_verdict']}"
    )
    return results


# ─── Data quality audit ────────────────────────────────────────────────────────

def data_quality_audit(
    meta1: dict, df_mi: pd.DataFrame, df_cbs: pd.DataFrame
) -> dict:
    logger.info("=== DATA QUALITY AUDIT ===")
    results = {}

    # 1. MI edge weights > 1.0 across both experiments
    # From exp1 per_dataset_analysis
    n_above_1_exp1 = 0
    tasks_above_1_exp1 = []
    for k, v in meta1["per_dataset_analysis"].items():
        for edge, w in v.get("mi_edge_weights", {}).items():
            if w > 1.0:
                n_above_1_exp1 += 1
                tasks_above_1_exp1.append(f"{k}/{edge}:{w:.4f}")

    # From exp2 df_cbs
    n_above_1_exp2 = 0
    tasks_above_1_exp2 = []
    for _, row in df_cbs.iterrows():
        if row["max_mi_edge_weight"] > 1.0:
            n_above_1_exp2 += 1
            tasks_above_1_exp2.append(f"{row['task_id']}:max={row['max_mi_edge_weight']:.4f}")
        # Also check min_bottleneck_weight
        if row["min_bottleneck_weight"] > 1.0:
            tasks_above_1_exp2.append(f"{row['task_id']}:min_bw={row['min_bottleneck_weight']:.4f}")

    # Check mi_edge_weights from exp2 task_results directly
    all_mi_above_1_exp2 = []
    for t in meta1.get("per_dataset_analysis", {}).values():
        for edge, w in t.get("mi_edge_weights", {}).items():
            if w > 1.0:
                all_mi_above_1_exp2.append(w)

    results["n_mi_above_1_exp1"] = n_above_1_exp1
    results["tasks_mi_above_1_exp1"] = tasks_above_1_exp1
    results["n_tasks_min_bw_above_1_exp2"] = len(tasks_above_1_exp2)
    results["tasks_min_bw_above_1_exp2"] = tasks_above_1_exp2
    logger.info(f"MI > 1.0 in exp1: {n_above_1_exp1} edge weights. In exp2: {results['n_tasks_min_bw_above_1_exp2']} tasks")

    # 2. classification_matches_prior=False
    n_mismatch = int((df_cbs["classification_matches_prior"] == False).sum())
    mismatch_tasks = df_cbs[df_cbs["classification_matches_prior"] == False]["task_id"].tolist()
    results["n_classification_mismatch"] = n_mismatch
    results["classification_mismatch_tasks"] = mismatch_tasks
    logger.info(f"Classification mismatches: {n_mismatch} tasks: {mismatch_tasks}")

    # 3. Variance of percolation_score_min across MI tasks
    var_perc_min = float(np.var(df_mi["percolation_score_min"].values))
    all_zero_min = bool(var_perc_min == 0.0)
    results["percolation_score_min_variance"] = var_perc_min
    results["all_percolation_score_min_are_zero"] = all_zero_min
    logger.info(f"percolation_score_min variance={var_perc_min:.6e}, all_zero={all_zero_min}")

    # 4. Cross-experiment MI stability: compare exp1 perc_score_min vs exp2 min_bottleneck_weight
    # Map overlapping tasks
    cross_exp_mapping = {
        "rel-f1__results-position": "rel-f1/results-position",
        "rel-stack__post-votes": "rel-stack/post-votes",
        "rel-amazon__review-rating": "rel-amazon/review-rating",
        "rel-ratebeer__beer_ratings-total_score": "rel-ratebeer/beer_ratings-total_score",
        "rel-ratebeer__brewer-dormant": "rel-ratebeer/brewer-dormant",
        "rel-trial__studies-has_dmc": "rel-trial/studies-has_dmc",
    }

    exp2_min_bw = dict(
        zip(df_cbs["task_id"], df_cbs["min_bottleneck_weight"])
    )
    exp1_perc_min = {
        k: v["percolation_score_min"]
        for k, v in meta1["per_dataset_analysis"].items()
    }

    stability_records = []
    for exp1_key, exp2_key in cross_exp_mapping.items():
        if exp1_key in exp1_perc_min and exp2_key in exp2_min_bw:
            diff = abs(exp1_perc_min[exp1_key] - exp2_min_bw[exp2_key])
            stability_records.append({
                "exp1_task": exp1_key,
                "exp2_task": exp2_key,
                "exp1_perc_min": exp1_perc_min[exp1_key],
                "exp2_min_bw": exp2_min_bw[exp2_key],
                "abs_diff": diff,
            })
            logger.debug(
                f"Cross-exp MI: {exp1_key} → exp1={exp1_perc_min[exp1_key]:.6f}, "
                f"exp2={exp2_min_bw[exp2_key]:.6f}, |diff|={diff:.6f}"
            )

    results["cross_experiment_mi_stability"] = stability_records
    if stability_records:
        diffs = [r["abs_diff"] for r in stability_records]
        results["mean_cross_exp_mi_abs_diff"] = float(np.mean(diffs))
        results["max_cross_exp_mi_abs_diff"] = float(np.max(diffs))
        logger.info(
            f"Cross-exp MI stability: mean_abs_diff={results['mean_cross_exp_mi_abs_diff']:.4f}, "
            f"max={results['max_cross_exp_mi_abs_diff']:.4f}"
        )

    # Summary
    results["data_quality_summary"] = {
        "n_mi_above_1_all": n_above_1_exp1 + int(len(tasks_above_1_exp2) > 0),
        "n_classification_mismatches": n_mismatch,
        "all_perc_min_zero": all_zero_min,
        "major_cross_exp_instability": bool(
            results.get("max_cross_exp_mi_abs_diff", 0) > 1.0
        ),
    }
    return results


# ─── Case studies: 5 worst GNN tasks ─────────────────────────────────────────

def case_studies(df30: pd.DataFrame, df_mi: pd.DataFrame, meta1: dict) -> dict:
    logger.info("=== CASE STUDIES: 5 worst GNN tasks ===")
    results = {}

    # Compute gnn_vs_lgbm_gap
    # higher_is_better: gap = lightgbm_value - gnn_baseline_value (positive = LightGBM wins = GNN worse)
    # lower_is_better: gap = gnn_baseline_value - lightgbm_value (positive = GNN has higher error = GNN worse)
    def compute_gap(row):
        if row["metric_direction"] == "higher_is_better":
            return row["lightgbm_value"] - row["gnn_baseline_value"]
        else:  # lower_is_better
            return row["gnn_baseline_value"] - row["lightgbm_value"]

    df30 = df30.copy()
    df30["gnn_vs_lgbm_gap"] = df30.apply(compute_gap, axis=1)

    # 5 worst GNN tasks = highest positive gap (GNN loses most to LightGBM)
    # or if all negative, least negative (GNN barely beats LightGBM)
    worst_5 = df30.nlargest(5, "gnn_vs_lgbm_gap")
    logger.info(f"5 worst GNN tasks:\n{worst_5[['task_id','topology_class','structural_p_c','hub_degree','gnn_vs_lgbm_gap','relgnn_gain_pct']].to_string()}")

    # Get MI data availability for worst tasks
    mi_tasks_with_relgnn = dict(
        zip(df_mi["relgnn_task_id"], df_mi["dataset_key"])
    )
    # Also reverse lookup percolation score
    perc_score_lookup = dict(
        zip(df_mi["relgnn_task_id"], df_mi["percolation_score_mean"])
    )
    n_sub_critical_lookup = {
        k: v.get("n_sub_critical", 0)
        for k, v in meta1["per_dataset_analysis"].items()
    }

    case_study_list = []
    n_with_sub_critical_structure = 0
    for _, row in worst_5.iterrows():
        task_id = row["task_id"]
        mi_available = task_id in mi_tasks_with_relgnn
        perc_mean = perc_score_lookup.get(task_id, float("nan"))
        dataset_key = mi_tasks_with_relgnn.get(task_id, None)
        n_sub_crit = n_sub_critical_lookup.get(dataset_key, 0) if dataset_key else 0
        has_sub_critical = n_sub_crit > 0

        case = {
            "task_id": task_id,
            "topology_class": row["topology_class"],
            "structural_p_c": float(row["structural_p_c"]),
            "hub_degree": int(row["hub_degree"]),
            "gnn_vs_lgbm_gap": float(row["gnn_vs_lgbm_gap"]),
            "relgnn_gain_pct": float(row["relgnn_gain_pct"]),
            "mi_available": mi_available,
            "percolation_score_mean": float(perc_mean),
            "n_sub_critical_edges": n_sub_crit,
            "has_sub_critical_structure": has_sub_critical,
        }
        case_study_list.append(case)
        if has_sub_critical:
            n_with_sub_critical_structure += 1
        logger.info(
            f"Case study {task_id}: gap={row['gnn_vs_lgbm_gap']:.4f}, "
            f"topo={row['topology_class']}, mi_avail={mi_available}, n_sub_crit={n_sub_crit}"
        )

    match_rate = n_with_sub_critical_structure / len(case_study_list) if case_study_list else 0.0
    results["worst_5_gnn_tasks"] = case_study_list
    results["n_with_sub_critical_structure"] = n_with_sub_critical_structure
    results["match_rate"] = float(match_rate)
    logger.info(
        f"Case study match rate (sub-critical structure): {match_rate:.2f} "
        f"({n_with_sub_critical_structure}/{len(case_study_list)})"
    )

    # Also look at best 5 GNN tasks for contrast
    best_5 = df30.nsmallest(5, "gnn_vs_lgbm_gap")
    results["best_5_gnn_tasks"] = [
        {
            "task_id": r["task_id"],
            "topology_class": r["topology_class"],
            "structural_p_c": float(r["structural_p_c"]),
            "hub_degree": int(r["hub_degree"]),
            "gnn_vs_lgbm_gap": float(r["gnn_vs_lgbm_gap"]),
            "relgnn_gain_pct": float(r["relgnn_gain_pct"]),
        }
        for _, r in best_5.iterrows()
    ]
    return results


# ─── Overall verdict ──────────────────────────────────────────────────────────

def compute_overall_verdict(crit_a: dict, crit_b: dict, crit_c: dict) -> dict:
    logger.info("=== OVERALL VERDICT ===")
    a_met = crit_a["criterion_a_met"]
    b_met = crit_b["criterion_b_met"]
    c_met = crit_c["criterion_c_met"]
    n_confirmed = sum([a_met, b_met, c_met])

    if n_confirmed >= 2:
        verdict = "CONFIRMED"
    elif n_confirmed == 0:
        verdict = "DISCONFIRMED"
    else:
        verdict = "INCONCLUSIVE"

    logger.info(
        f"Verdicts: a={crit_a['criterion_a_verdict']}, "
        f"b={crit_b['criterion_b_verdict']}, "
        f"c={crit_c['criterion_c_verdict']} → overall={verdict} "
        f"({n_confirmed}/3 criteria met)"
    )

    return {
        "overall_verdict": verdict,
        "n_criteria_confirmed": n_confirmed,
        "criterion_a_verdict": crit_a["criterion_a_verdict"],
        "criterion_b_verdict": crit_b["criterion_b_verdict"],
        "criterion_c_verdict": crit_c["criterion_c_verdict"],
        "expected_verdict": "INCONCLUSIVE",
        "matches_expected": verdict == "INCONCLUSIVE",
    }


# ─── Build eval_out.json ──────────────────────────────────────────────────────

def build_eval_out(
    data1: dict,
    data2: dict,
    crit_a: dict,
    crit_b: dict,
    crit_c: dict,
    dq: dict,
    cs: dict,
    verdict: dict,
    df_mi: pd.DataFrame,
    df_cbs: pd.DataFrame,
    df30: pd.DataFrame,
) -> dict:
    """Build the final eval_out.json conforming to exp_eval_sol_out schema."""

    # ── metrics_agg ──
    metrics_agg = {
        # Primary criterion (a)
        "criterion_a_primary_spearman_rho": crit_a["primary_spearman"]["spearman_rho"],
        "criterion_a_primary_spearman_p": crit_a["primary_spearman"]["p_value"],
        "criterion_a_primary_n": float(crit_a["primary_spearman"]["n"]),
        "criterion_a_ci_low": crit_a["primary_spearman"]["ci_low"],
        "criterion_a_ci_high": crit_a["primary_spearman"]["ci_high"],
        "criterion_a_structural_rho": crit_a["structural_spearman"]["spearman_rho"],
        "criterion_a_hub_degree_rho": crit_a["hub_degree_spearman"]["spearman_rho"],
        "criterion_a_partial_rho": crit_a["partial_spearman"].get("partial_rho", float("nan")),
        "criterion_a_sensitivity_rho": crit_a["sensitivity_remove_top3_spearman"]["spearman_rho"],
        "criterion_a_sensitivity_delta_rho": crit_a["sensitivity_delta_rho"],
        "criterion_a_within_star_rho": crit_a["within_star_spearman"]["spearman_rho"],
        "criterion_a_within_general_rho": crit_a["within_general_spearman"]["spearman_rho"],
        "criterion_a_met": float(crit_a["criterion_a_met"]),
        # Criterion (b)
        "criterion_b_mean_sub_delta_cbs": crit_b["mean_sub_critical_delta_cbs"],
        "criterion_b_mean_sup_delta_cbs": crit_b["mean_super_critical_delta_cbs"],
        "criterion_b_mannwhitney_u": crit_b["mannwhitney_u"],
        "criterion_b_mannwhitney_p": crit_b["mannwhitney_pvalue"],
        "criterion_b_mannwhitney_p_no_outlier": crit_b["mannwhitney_pvalue_no_outlier"],
        "criterion_b_mean_sub_no_outlier": crit_b["mean_sub_no_outlier_delta_cbs"],
        "criterion_b_met": float(crit_b["criterion_b_met"]),
        # Criterion (c)
        "criterion_c_ttest_t": crit_c["ttest_t_statistic"],
        "criterion_c_ttest_p": crit_c["ttest_pvalue"],
        "criterion_c_ttest_n": float(crit_c["ttest_n"]),
        "criterion_c_ttest_t_excl_misclassified": crit_c.get("ttest_t_excluding_misclassified", float("nan")),
        "criterion_c_ttest_p_excl_misclassified": crit_c.get("ttest_p_excluding_misclassified", float("nan")),
        "criterion_c_met": float(crit_c["criterion_c_met"]),
        # Data quality
        "dq_n_mi_above_1_exp1": float(dq["n_mi_above_1_exp1"]),
        "dq_n_tasks_min_bw_above_1_exp2": float(dq["n_tasks_min_bw_above_1_exp2"]),
        "dq_n_classification_mismatch": float(dq["n_classification_mismatch"]),
        "dq_perc_min_variance": dq["percolation_score_min_variance"],
        "dq_mean_cross_exp_mi_abs_diff": dq.get("mean_cross_exp_mi_abs_diff", float("nan")),
        "dq_max_cross_exp_mi_abs_diff": dq.get("max_cross_exp_mi_abs_diff", float("nan")),
        # Case studies
        "case_study_match_rate": cs["match_rate"],
        "n_with_sub_critical_structure": float(cs["n_with_sub_critical_structure"]),
        # Overall verdict (encoded as float)
        "overall_n_criteria_confirmed": float(verdict["n_criteria_confirmed"]),
        "overall_verdict_inconclusive": float(verdict["overall_verdict"] == "INCONCLUSIVE"),
        "overall_verdict_confirmed": float(verdict["overall_verdict"] == "CONFIRMED"),
        "overall_verdict_disconfirmed": float(verdict["overall_verdict"] == "DISCONFIRMED"),
        "matches_expected_inconclusive": float(verdict["matches_expected"]),
    }

    # Replace any nan/inf with null (JSON-safe) — but schema requires numbers, so use 0 or -999
    def sanitize_float(v):
        if math.isnan(v) or math.isinf(v):
            return -999.0
        return v

    metrics_agg = {k: sanitize_float(v) for k, v in metrics_agg.items()}

    # ── datasets ──
    # Dataset 1: exp1 MI tasks (per-example evaluation)
    exp1_mi_examples = []
    for _, row in df_mi.iterrows():
        exp1_mi_examples.append({
            "input": json.dumps({
                "dataset_key": row["dataset_key"],
                "relgnn_task_id": row["relgnn_task_id"],
                "percolation_score_mean": row["percolation_score_mean"],
                "topology_p_c": row["topology_p_c"],
                "task_type": row["task_type"],
            }),
            "output": str(row["relgnn_gain_pct"]),
            "predict_percolation_score_mean": f"{row['percolation_score_mean']:.8f}",
            "predict_perc_score_min": f"{row['percolation_score_min']:.8f}",
            "eval_percolation_score_mean": float(row["percolation_score_mean"]),
            "eval_relgnn_gain_pct": float(row["relgnn_gain_pct"]),
            "eval_task_type_binary": float(row["task_type_binary"]),
            "eval_max_mi_edge_weight": float(row["max_mi_edge_weight"]),
            "eval_n_mi_above_1": float(row["n_mi_above_1"]),
            "metadata_dataset_key": row["dataset_key"],
            "metadata_relgnn_task_id": row["relgnn_task_id"],
            "metadata_task_type": row["task_type"],
            "metadata_topology_class": str(row["topology_class"]),
        })

    # Dataset 2: exp2 CBS tasks
    exp2_cbs_examples = []
    for _, row in df_cbs.iterrows():
        exp2_cbs_examples.append({
            "input": json.dumps({
                "task_id": row["task_id"],
                "sub_critical_flag": bool(row["sub_critical_flag"]),
                "expected_criticality": row["expected_criticality"],
                "percolation_deficit": row["percolation_deficit"],
                "min_bottleneck_weight": row["min_bottleneck_weight"],
                "p_c": row["p_c"],
            }),
            "output": f"{row['delta_cbs']:.8f}",
            "predict_delta_cbs": f"{row['delta_cbs']:.8f}",
            "predict_sub_critical_flag": str(int(row["sub_critical_flag"])),
            "eval_delta_cbs": float(row["delta_cbs"]),
            "eval_sub_critical_flag": float(row["sub_critical_flag"]),
            "eval_classification_matches_prior": float(row["classification_matches_prior"]),
            "eval_percolation_deficit": float(row["percolation_deficit"]),
            "eval_min_bottleneck_weight": float(row["min_bottleneck_weight"]),
            "eval_max_mi_edge_weight": float(row["max_mi_edge_weight"]),
            "metadata_task_id": row["task_id"],
            "metadata_expected_criticality": row["expected_criticality"],
            "metadata_metric_direction": row["metric_direction"],
        })

    # Dataset 3: exp1 structural tasks (all 30)
    structural_examples = []
    for _, row in df30.iterrows():
        structural_examples.append({
            "input": json.dumps({
                "task_id": row["task_id"],
                "topology_class": row["topology_class"],
                "structural_p_c": float(row["structural_p_c"]),
                "hub_degree": int(row["hub_degree"]),
            }),
            "output": str(row["relgnn_gain_pct"]),
            "predict_structural_p_c": f"{row['structural_p_c']:.4f}",
            "predict_hub_degree": str(int(row["hub_degree"])),
            "eval_structural_p_c": float(row["structural_p_c"]),
            "eval_hub_degree": float(row["hub_degree"]),
            "eval_relgnn_gain_pct": float(row["relgnn_gain_pct"]),
            "eval_gnn_vs_lgbm_gap": float(row.get("gnn_vs_lgbm_gap", float("nan"))) if "gnn_vs_lgbm_gap" in row else -999.0,
            "metadata_task_id": row["task_id"],
            "metadata_topology_class": row["topology_class"],
            "metadata_task_type": row["task_type"],
            "metadata_db": row["db"],
        })

    return {
        "metadata": {
            "evaluation_name": "RPC Hypothesis Final Evaluation",
            "description": (
                "Synthesizes exp_id1_it2 (30-task structural + 8-task MI percolation, Spearman rho=0.451) "
                "and exp_id2_it2 (8-task CBS validation, sub-critical mean Delta=5.0%, MW p=0.227) into "
                "a final verdict on the Relational Percolation Criticality (RPC) hypothesis."
            ),
            "verdict": verdict["overall_verdict"],
            "n_criteria_confirmed": verdict["n_criteria_confirmed"],
            "criterion_a": crit_a["criterion_a_verdict"],
            "criterion_b": crit_b["criterion_b_verdict"],
            "criterion_c": crit_c["criterion_c_verdict"],
            "expected_verdict": "INCONCLUSIVE",
            "matches_expected": verdict["matches_expected"],
            "data_quality_summary": dq["data_quality_summary"],
            "case_study_match_rate": cs["match_rate"],
            "detailed_results": {
                "criterion_a": crit_a,
                "criterion_b": crit_b,
                "criterion_c": crit_c,
                "data_quality": dq,
                "case_studies": cs,
            },
        },
        "metrics_agg": metrics_agg,
        "datasets": [
            {
                "dataset": "exp1_mi_computed_tasks",
                "examples": exp1_mi_examples,
            },
            {
                "dataset": "exp2_cbs_tasks",
                "examples": exp2_cbs_examples,
            },
            {
                "dataset": "exp1_structural_all_30_tasks",
                "examples": structural_examples,
            },
        ],
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

@logger.catch
def main():
    logger.info("Starting RPC Hypothesis Final Evaluation")

    # Load data
    try:
        data1 = load_exp1(EXP1_DIR / "full_method_out.json")
    except FileNotFoundError:
        logger.exception("Exp1 full_method_out.json not found")
        raise
    try:
        data2 = load_exp2(EXP2_DIR / "full_method_out.json")
    except FileNotFoundError:
        logger.exception("Exp2 full_method_out.json not found")
        raise

    meta1 = data1["metadata"]
    meta2 = data2["metadata"]

    # Build DataFrames
    logger.info("Building analysis DataFrames")
    df30 = build_df30(meta1)
    df_mi = build_df_mi(meta1, df30)
    df_cbs = build_df_cbs(meta2)

    # Run analyses
    logger.info("Running criterion (a) analysis")
    crit_a = criterion_a_analysis(df_mi, df30)

    logger.info("Running criterion (b) analysis")
    crit_b = criterion_b_analysis(df_cbs, meta2)

    logger.info("Running criterion (c) analysis")
    crit_c = criterion_c_analysis(df_cbs)

    logger.info("Running data quality audit")
    dq = data_quality_audit(meta1, df_mi, df_cbs)

    logger.info("Running case studies")
    cs = case_studies(df30, df_mi, meta1)

    logger.info("Computing overall verdict")
    verdict = compute_overall_verdict(crit_a, crit_b, crit_c)

    # Build output
    logger.info("Building eval_out.json")
    eval_out = build_eval_out(
        data1, data2, crit_a, crit_b, crit_c, dq, cs, verdict, df_mi, df_cbs, df30
    )

    # Save
    out_path = WORKSPACE / "eval_out.json"
    out_path.write_text(json.dumps(eval_out, indent=2))
    logger.info(f"Saved eval_out.json to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    # Summary
    logger.info("=" * 60)
    logger.info(f"FINAL VERDICT: {verdict['overall_verdict']}")
    logger.info(f"  Criterion (a) [Spearman rho]: {crit_a['criterion_a_verdict']}")
    logger.info(f"    rho={crit_a['primary_spearman']['spearman_rho']:.4f}, "
                f"p={crit_a['primary_spearman']['p_value']:.4f}, "
                f"n={crit_a['primary_spearman']['n']}")
    logger.info(f"  Criterion (b) [CBS group]: {crit_b['criterion_b_verdict']}")
    logger.info(f"    mean_sub={crit_b['mean_sub_critical_delta_cbs']:.4f}, "
                f"mean_sup={crit_b['mean_super_critical_delta_cbs']:.4f}, "
                f"MW p={crit_b['mannwhitney_pvalue']:.4f}")
    logger.info(f"  Criterion (c) [Specificity]: {crit_c['criterion_c_verdict']}")
    logger.info(f"    t={crit_c['ttest_t_statistic']:.4f}, p={crit_c['ttest_pvalue']:.4f}")
    logger.info("=" * 60)

    return eval_out


if __name__ == "__main__":
    main()
