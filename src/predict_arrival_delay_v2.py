"""Prediction interface for the saved validation-selected v2 Random Forest."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "railway_random_forest_v2.joblib"
CATEGORICAL_FEATURES = {
    "train", "station", "scheduled_time_of_day", "network_component_id"
}


def load_model(path: Path = MODEL_PATH) -> dict:
    """Load the fitted estimator and its required input feature schema."""
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact or "feature_names" not in artifact:
        raise ValueError("Model file does not contain the expected v2 artifact structure.")
    return artifact


def predict_arrival_delay(features: pd.DataFrame, artifact: dict | None = None) -> pd.Series:
    """Predict arrival delay in minutes from a v2 engineered feature frame.

    Required inputs are the v2 features listed in the model manifest. This
    function does not construct history/network features from raw events.
    """
    artifact = artifact or load_model()
    names = artifact["feature_names"]
    missing = sorted(set(names) - set(features.columns))
    if missing:
        raise ValueError(f"Prediction frame is missing required features: {missing}")
    X = features[names].copy()
    for name in CATEGORICAL_FEATURES.intersection(X.columns):
        # Some inference batches can contain only nulls for a category; pandas
        # then infers float dtype. Match the training pipeline's explicit
        # categorical conversion instead of relying on inferred dtypes.
        X[name] = X[name].astype("string").fillna("__MISSING__").astype(str)
    values = artifact["model"].predict(X)
    return pd.Series(values, index=features.index, name="predicted_arrival_delay_minutes")
