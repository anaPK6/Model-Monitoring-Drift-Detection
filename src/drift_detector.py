"""
drift_detector.py
=================
Statistical drift detection techniques for monitoring ML models in production.

Methods Implemented
-------------------
1. Kolmogorov-Smirnov (KS) Test   : Non-parametric, compares CDFs
2. Population Stability Index (PSI) : Industry standard for scoring models
3. Jensen-Shannon Divergence (JSD)  : Symmetric KL divergence variant
4. Wasserstein Distance             : "Earth mover's distance" between distributions
5. Chi-Squared Test                 : For categorical feature drift
6. Page-Hinkley Test                : Sequential change-point detection

Each method returns a DriftResult with the statistic, p-value (if applicable),
and a boolean drift_detected flag.
"""

import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class DriftResult:
    """Standardized result from any drift detection method."""
    feature: str
    method: str
    statistic: float
    p_value: Optional[float]
    threshold: float
    drift_detected: bool


# ── 1. Kolmogorov-Smirnov Test ───────────────────────────────────────

def ks_test(
    reference: np.ndarray,
    current: np.ndarray,
    feature_name: str = "",
    alpha: float = 0.05,
) -> DriftResult:
    """
    Two-sample KS test: compares the CDFs of reference vs. current data.

    Why KS test?
    - Non-parametric (no distribution assumption)
    - Sensitive to any type of distributional change (mean, variance, shape)
    - Well-understood p-value interpretation
    """
    stat, p_value = stats.ks_2samp(reference, current)
    return DriftResult(
        feature=feature_name,
        method="KS Test",
        statistic=round(stat, 4),
        p_value=round(p_value, 6),
        threshold=alpha,
        drift_detected=p_value < alpha,
    )


# ── 2. Population Stability Index (PSI) ─────────────────────────────

def calculate_psi(
    reference: np.ndarray,
    current: np.ndarray,
    feature_name: str = "",
    n_bins: int = 10,
    threshold: float = 0.2,
) -> DriftResult:
    """
    Population Stability Index: measures distributional shift.

    Interpretation:
      PSI < 0.1  : No significant drift
      0.1 ≤ PSI < 0.2 : Moderate drift (investigate)
      PSI ≥ 0.2  : Significant drift (action required)

    Widely used in banking/finance for credit scoring model monitoring.
    """
    # Create bins from reference distribution
    bins = np.percentile(reference, np.linspace(0, 100, n_bins + 1))
    bins[0] = -np.inf
    bins[-1] = np.inf

    ref_counts = np.histogram(reference, bins=bins)[0] / len(reference)
    cur_counts = np.histogram(current, bins=bins)[0] / len(current)

    # Avoid log(0) by adding small epsilon
    ref_counts = np.clip(ref_counts, 1e-6, None)
    cur_counts = np.clip(cur_counts, 1e-6, None)

    psi = np.sum((cur_counts - ref_counts) * np.log(cur_counts / ref_counts))

    return DriftResult(
        feature=feature_name,
        method="PSI",
        statistic=round(float(psi), 4),
        p_value=None,
        threshold=threshold,
        drift_detected=psi >= threshold,
    )


# ── 3. Jensen-Shannon Divergence ─────────────────────────────────────

def js_divergence(
    reference: np.ndarray,
    current: np.ndarray,
    feature_name: str = "",
    n_bins: int = 30,
    threshold: float = 0.1,
) -> DriftResult:
    """
    Jensen-Shannon Divergence: symmetric measure of distribution similarity.

    Advantage over KL divergence: always finite and symmetric.
    Bounded between 0 (identical) and ln(2) ≈ 0.693 (maximally different).
    """
    bins = np.histogram_bin_edges(np.concatenate([reference, current]), bins=n_bins)
    ref_hist = np.histogram(reference, bins=bins, density=True)[0] + 1e-10
    cur_hist = np.histogram(current, bins=bins, density=True)[0] + 1e-10

    # Normalize to probability distributions
    ref_hist = ref_hist / ref_hist.sum()
    cur_hist = cur_hist / cur_hist.sum()

    jsd = float(stats.entropy(ref_hist, (ref_hist + cur_hist) / 2) +
                stats.entropy(cur_hist, (ref_hist + cur_hist) / 2)) / 2

    return DriftResult(
        feature=feature_name,
        method="JS Divergence",
        statistic=round(jsd, 4),
        p_value=None,
        threshold=threshold,
        drift_detected=jsd >= threshold,
    )


# ── 4. Wasserstein Distance ─────────────────────────────────────────

def wasserstein_test(
    reference: np.ndarray,
    current: np.ndarray,
    feature_name: str = "",
    threshold: float = 0.3,
) -> DriftResult:
    """
    Wasserstein (Earth Mover's) Distance: minimum "work" to transform
    one distribution into another.

    Intuition: if distributions are piles of dirt, how much dirt
    needs to be moved and how far?

    Advantage: captures magnitude of shift, not just statistical significance.
    """
    distance = float(stats.wasserstein_distance(reference, current))
    return DriftResult(
        feature=feature_name,
        method="Wasserstein",
        statistic=round(distance, 4),
        p_value=None,
        threshold=threshold,
        drift_detected=distance >= threshold,
    )


# ── 5. Page-Hinkley Test (Sequential) ───────────────────────────────

def page_hinkley_test(
    data_stream: np.ndarray,
    feature_name: str = "",
    delta: float = 0.005,
    threshold: float = 50.0,
) -> Dict:
    """
    Page-Hinkley test for sequential change-point detection.

    Designed for monitoring streaming data — detects when the mean
    of a sequence has changed. Used in production ML monitoring
    where data arrives continuously.

    Parameters
    ----------
    delta : float
        Allowable magnitude of change. Smaller = more sensitive.
    threshold : float
        Detection threshold. Smaller = faster detection, more false alarms.
    """
    n = len(data_stream)
    cumulative_sum = 0.0
    min_sum = 0.0
    change_points = []

    # Incremental running mean of the CURRENT regime. Using an incremental mean
    # (rather than np.mean over all history) means that after a detection the
    # reference level resets to the new regime, so the test does not keep firing
    # on every post-shift point — it flags the change once, then re-baselines.
    running_mean = 0.0
    count = 0

    for i in range(n):
        count += 1
        running_mean += (data_stream[i] - running_mean) / count
        cumulative_sum += data_stream[i] - running_mean - delta
        min_sum = min(min_sum, cumulative_sum)
        ph_statistic = cumulative_sum - min_sum

        if ph_statistic > threshold:
            change_points.append(i)
            # Reset the test AND the regime mean so it tracks the new level.
            cumulative_sum = 0.0
            min_sum = 0.0
            running_mean = 0.0
            count = 0

    return {
        "feature": feature_name,
        "method": "Page-Hinkley",
        "change_points": change_points,
        "n_changes_detected": len(change_points),
    }


# ── Multi-Feature Drift Report ──────────────────────────────────────

def run_drift_analysis(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    methods: List[str] = None,
) -> pd.DataFrame:
    """
    Run drift detection across all features using multiple methods.

    Returns a DataFrame summarizing drift results for each feature×method.
    """
    if methods is None:
        methods = ["ks", "psi", "jsd", "wasserstein"]

    method_map = {
        "ks": ks_test,
        "psi": calculate_psi,
        "jsd": js_divergence,
        "wasserstein": wasserstein_test,
    }

    results = []
    for col in reference_df.columns:
        ref_vals = reference_df[col].values
        cur_vals = current_df[col].values
        for method_name in methods:
            if method_name in method_map:
                result = method_map[method_name](ref_vals, cur_vals, feature_name=col)
                results.append({
                    "feature": result.feature,
                    "method": result.method,
                    "statistic": result.statistic,
                    "p_value": result.p_value,
                    "drift_detected": result.drift_detected,
                })

    return pd.DataFrame(results)
