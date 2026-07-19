"""
monitor.py
==========
End-to-end model monitoring pipeline that connects drift detection
to model performance degradation analysis.

Workflow:
  1. Train a model on reference data
  2. Simulate production data with various drift types
  3. Run drift detection on the production data
  4. Measure model performance on drifted vs. clean data
  5. Correlate drift metrics with performance drops
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from typing import Dict, Tuple

from .data_simulator import (
    generate_reference_data,
    simulate_no_drift,
    simulate_gradual_drift,
    simulate_sudden_drift,
    simulate_covariate_drift,
    simulate_seasonal_drift,
)
from .drift_detector import run_drift_analysis


def train_reference_model(
    X_ref: pd.DataFrame,
    y_ref: pd.Series,
) -> RandomForestClassifier:
    """Train a RandomForest on a *train* split of the reference data.

    A held-out test split is stashed on the returned model (``_holdout_X`` /
    ``_holdout_y``) so downstream performance measurement can report an honest
    baseline on unseen data instead of an overfit 1.0 on the training rows.
    """
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_ref, y_ref, test_size=0.3, random_state=42, stratify=y_ref
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_tr, y_tr)
    # Stash the held-out reference split for honest baseline / scenario eval.
    model._holdout_X = X_te
    model._holdout_y = y_te
    print(f"✓ Reference model trained on {len(X_tr)} samples "
          f"({len(X_te)} held out for evaluation)")
    return model


def measure_performance_impact(
    model: RandomForestClassifier,
    X_ref: pd.DataFrame,
    y_ref: pd.Series,
    drifted_scenarios: Dict[str, pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Measure how each drift scenario affects model performance — honestly.

    The evaluation runs on the model's *held-out* reference split (unseen during
    training). Each drift scenario is regenerated from those held-out rows, and
    because the simulators preserve the original row index, the true label for
    every (possibly shifted) row is recovered via ``y_ref.loc[...]``. The
    comparison is therefore apples-to-apples:

      baseline  = accuracy on the clean held-out rows (honest generalization)
      scenario  = accuracy of the same model on the drifted held-out rows,
                  scored against those rows' TRUE labels.

    A no-drift scenario lands at the baseline; heavier drift visibly degrades
    accuracy — which is the whole point of the project. The ``drifted_scenarios``
    argument is accepted for backward compatibility but ignored: scenarios are
    rebuilt from the held-out rows so labels stay aligned.
    """
    # Honest baseline on the held-out reference rows (unseen during training).
    X_hold = getattr(model, "_holdout_X", X_ref)
    y_hold = getattr(model, "_holdout_y", y_ref)
    baseline_acc = accuracy_score(y_hold, model.predict(X_hold))
    baseline_f1 = f1_score(y_hold, model.predict(X_hold), average="weighted")

    results = [{
        "scenario": "No Drift (Baseline)",
        "accuracy": baseline_acc,
        "f1_score": baseline_f1,
        "accuracy_drop": 0.0,
    }]

    # Rebuild each scenario from the held-out rows so labels stay aligned.
    n = len(X_hold)
    scenarios = {
        "No Drift": simulate_no_drift(X_hold, n_samples=n),
        "Gradual Drift": simulate_gradual_drift(X_hold, shift_magnitude=1.0, n_samples=n),
        "Sudden Drift": simulate_sudden_drift(X_hold, shift_magnitude=3.0, n_samples=n),
        "Covariate Drift": simulate_covariate_drift(X_hold, scale_factor=2.0, n_samples=n),
        "Seasonal Drift": simulate_seasonal_drift(X_hold, amplitude=2.0, n_samples=n),
    }

    for name, X_drifted in scenarios.items():
        # Recover the true labels for these rows via the preserved index.
        y_true = y_hold.loc[X_drifted.index].values
        y_pred = model.predict(X_drifted)

        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average="weighted")
        results.append({
            "scenario": name,
            "accuracy": acc,
            "f1_score": f1,
            "accuracy_drop": baseline_acc - acc,
        })

    return pd.DataFrame(results)


def plot_drift_dashboard(
    drift_report: pd.DataFrame,
    performance_report: pd.DataFrame,
    save_path: str = "drift_dashboard.png",
) -> str:
    """
    Generate a comprehensive drift monitoring dashboard.

    Layout:
    - Top-left:  Drift detection heatmap (feature × method)
    - Top-right: Performance impact bar chart
    - Bottom:    Drift statistic comparison across scenarios
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # ── Panel 1: Performance Impact ──────────────────────────────────
    ax1 = axes[0]
    scenarios = performance_report["scenario"]
    accuracies = performance_report["accuracy"]

    # Colour by drift severity so the chart reads at a glance:
    #   green  = negligible drop (baseline / no-drift)
    #   amber  = mild degradation
    #   red    = severe degradation
    def severity_color(drop):
        if drop < 0.02:
            return "#2ecc71"
        if drop < 0.10:
            return "#f39c12"
        return "#e74c3c"
    colors = [severity_color(d) for d in performance_report["accuracy_drop"]]
    bars = ax1.barh(scenarios, accuracies, color=colors, edgecolor="white")
    ax1.set_xlabel("Accuracy")
    ax1.set_title("Model Performance Under Drift Scenarios")
    ax1.set_xlim(0, 1)
    for bar, val in zip(bars, accuracies):
        ax1.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", fontsize=10)

    # ── Panel 2: Drift Detection Summary ─────────────────────────────
    ax2 = axes[1]
    if not drift_report.empty:
        pivot = drift_report.pivot_table(
            index="feature", columns="method",
            values="drift_detected", aggfunc="first"
        ).fillna(False).astype(int)
        im = ax2.imshow(pivot.values, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=1)
        ax2.set_xticks(range(len(pivot.columns)))
        ax2.set_xticklabels(pivot.columns, rotation=45, ha="right")
        ax2.set_yticks(range(len(pivot.index)))
        ax2.set_yticklabels(pivot.index)
        ax2.set_title("Drift Detection Heatmap (Red = Drift Detected)")
        plt.colorbar(im, ax=ax2, shrink=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Dashboard saved to: {save_path}")
    return save_path
