"""
data_simulator.py
=================
Simulates real-world data drift scenarios for testing drift detectors.

Drift Types Implemented
-----------------------
1. Gradual Drift   : Feature distributions slowly shift over time
2. Sudden Drift    : Abrupt change at a specific point (e.g., new market)
3. Covariate Drift : Input features shift but P(Y|X) stays the same
4. Concept Drift   : P(Y|X) changes even though inputs look similar
5. Seasonal Drift  : Periodic fluctuations (e.g., holiday patterns)
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from typing import Tuple


def generate_reference_data(
    n_samples: int = 2000,
    n_features: int = 10,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Generate a clean reference (training) dataset.

    This represents the data distribution the model was trained on.
    All drift scenarios are measured against this baseline.
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=5,
        n_redundant=2,
        random_state=random_state,
    )
    feature_names = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    return df, pd.Series(y, name="target")


def simulate_no_drift(
    reference: pd.DataFrame,
    n_samples: int = 1000,
    random_state: int = 99,
) -> pd.DataFrame:
    """Control: sample from same distribution (no drift).

    The original row index is preserved so the corresponding labels can be
    recovered for an honest performance-impact measurement.
    """
    np.random.seed(random_state)
    return reference.sample(n=n_samples, replace=True, random_state=random_state)


def simulate_gradual_drift(
    reference: pd.DataFrame,
    drift_columns: list = None,
    shift_magnitude: float = 0.5,
    n_samples: int = 1000,
    random_state: int = 99,
) -> pd.DataFrame:
    """
    Gradual drift: slowly shift the mean of selected features.

    In production, this happens when customer demographics slowly
    change over months, or input sensor calibrations drift.
    """
    np.random.seed(random_state)
    drifted = reference.sample(n=n_samples, replace=True, random_state=random_state)

    if drift_columns is None:
        drift_columns = reference.columns[:3].tolist()

    # Apply linearly increasing shift across samples (positional)
    for col in drift_columns:
        shift = np.linspace(0, shift_magnitude, n_samples)
        drifted[col] = drifted[col].values + shift

    return drifted


def simulate_sudden_drift(
    reference: pd.DataFrame,
    drift_columns: list = None,
    shift_magnitude: float = 2.0,
    n_samples: int = 1000,
    random_state: int = 99,
) -> pd.DataFrame:
    """
    Sudden drift: abrupt shift at the midpoint.

    In production, this happens after a system migration, new data source,
    or sudden market change.
    """
    np.random.seed(random_state)
    drifted = reference.sample(n=n_samples, replace=True, random_state=random_state)

    if drift_columns is None:
        drift_columns = reference.columns[:3].tolist()

    # Abrupt shift applied to the second half (positional, index-preserving)
    midpoint = n_samples // 2
    for col in drift_columns:
        vals = drifted[col].values.copy()
        vals[midpoint:] += shift_magnitude
        drifted[col] = vals

    return drifted


def simulate_covariate_drift(
    reference: pd.DataFrame,
    scale_factor: float = 2.0,
    n_samples: int = 1000,
    random_state: int = 99,
) -> pd.DataFrame:
    """
    Covariate drift: input distribution changes but relationship P(Y|X) is preserved.

    The variance of features increases (wider spread), simulating
    a new population of users with more diverse characteristics.
    """
    np.random.seed(random_state)
    drifted = reference.sample(n=n_samples, replace=True, random_state=random_state)

    # Increase variance of all features (positional, index-preserving)
    for col in reference.columns:
        noise = np.random.normal(0, scale_factor, n_samples)
        drifted[col] = drifted[col].values + noise

    return drifted


def simulate_seasonal_drift(
    reference: pd.DataFrame,
    amplitude: float = 1.5,
    period_samples: int = 200,
    n_samples: int = 1000,
    random_state: int = 99,
) -> pd.DataFrame:
    """
    Seasonal drift: periodic oscillation in feature values.

    Common in retail (holiday spikes), energy (seasonal demand),
    and finance (quarterly patterns).
    """
    np.random.seed(random_state)
    drifted = reference.sample(n=n_samples, replace=True, random_state=random_state)

    t = np.arange(n_samples)
    seasonal_signal = amplitude * np.sin(2 * np.pi * t / period_samples)

    # Apply seasonal pattern to first 3 features (positional, index-preserving)
    for col in reference.columns[:3]:
        drifted[col] = drifted[col].values + seasonal_signal

    return drifted
