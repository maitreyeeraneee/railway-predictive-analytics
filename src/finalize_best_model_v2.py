"""Fit and persist the validation-selected v2 Random Forest.

This reuses the saved v2 feature table and the deterministic training sample;
it does not rebuild features or change any existing result artifact.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from .advanced_features_v2 import DATASET_PATH, GROUPS_PATH, REPORT_DIR, TARGET
    from .feature_ablation_v2 import (
        CONFIG_GROUPS,
        TEST_END,
        TEST_START,
        TRAIN_END,
        TRAIN_START,
        _fixed_date_stratified_sample,
        _model_frame,
    )
    from .tree_tuning_v2 import _rf_pipeline
except ImportError:
    from advanced_features_v2 import DATASET_PATH, GROUPS_PATH, REPORT_DIR, TARGET
    from feature_ablation_v2 import (
        CONFIG_GROUPS,
        TEST_END,
        TEST_START,
        TRAIN_END,
        TRAIN_START,
        _fixed_date_stratified_sample,
        _model_frame,
    )
    from tree_tuning_v2 import _rf_pipeline


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "railway_random_forest_v2.joblib"
MANIFEST_PATH = REPORT_DIR / "final_model_v2_manifest.json"
COMPARISON_PATH = REPORT_DIR / "tree_v2_model_comparison.csv"
PARAMETERS_PATH = REPORT_DIR / "tree_v2_selected_parameters.json"


def main() -> None:
    for path in (MODEL_PATH, MANIFEST_PATH):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    for path in (DATASET_PATH, GROUPS_PATH, COMPARISON_PATH, PARAMETERS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required saved v2 input is missing: {path}")

    selected = json.loads(PARAMETERS_PATH.read_text(encoding="utf-8"))["selected"]["Random Forest"]
    comparison = pd.read_csv(COMPARISON_PATH)
    expected = comparison.loc[
        comparison.source.eq("v2_tuned_once_on_test")
        & comparison.model.eq("Random Forest")
    ]
    if len(expected) != 1:
        raise ValueError("Expected one saved tuned Random Forest result for parity verification.")
    params = selected["parameters"]

    print("Loading existing v2 feature dataset; no feature build will run.", flush=True)
    frame = pd.read_csv(DATASET_PATH, compression="gzip", parse_dates=["date"])
    definitions = pd.read_csv(GROUPS_PATH)
    groups = definitions.groupby("feature_group", sort=False)["feature"].apply(list).to_dict()
    features = list(dict.fromkeys(
        feature for group in CONFIG_GROUPS["complete"] for feature in groups[group]
    ))
    required = {"row_id", "date", TARGET, *features}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Saved v2 feature data is missing columns: {missing}")

    train_period = frame.loc[frame.date.between(TRAIN_START, TRAIN_END)]
    test = frame.loc[frame.date.between(TEST_START, TEST_END)]
    train = _fixed_date_stratified_sample(train_period)
    if len(train) != 150_000 or len(test) != int(expected.iloc[0].test_rows):
        raise ValueError("Saved feature rows differ from the tuned-model evaluation protocol.")
    if set(features) & {"act_arr", "act_dep", "arr_delay", "dep_delay"}:
        raise AssertionError("Target or future-observed data found in model features.")

    X_train, numeric, categorical = _model_frame(train, features)
    X_test, _, _ = _model_frame(test, features)
    y_train = train[TARGET].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=float)
    model = _rf_pipeline(numeric, categorical, params)
    print(f"Fitting selected Random Forest on {len(train):,} deterministic rows.", flush=True)
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    metrics = {
        "mae_minutes": float(mean_absolute_error(y_test, prediction)),
        "rmse_minutes": float(np.sqrt(mean_squared_error(y_test, prediction))),
        "r2": float(r2_score(y_test, prediction)),
    }
    for metric, observed in metrics.items():
        reference = float(expected.iloc[0][metric])
        if not np.isclose(observed, reference, rtol=1e-10, atol=1e-8):
            raise AssertionError(
                f"Refit parity failed for {metric}: recomputed={observed}, saved={reference}"
            )

    artifact = {
        "model": model,
        "feature_names": features,
        "target": TARGET,
        "configuration": "complete",
        "model_name": "Random Forest",
        "candidate": selected["candidate"],
        "parameters": params,
        "fit_dates": [TRAIN_START.date().isoformat(), TRAIN_END.date().isoformat()],
        "fit_rows": len(train),
        "random_state": 42,
        "metrics_reference": metrics,
        "sklearn_version": __import__("sklearn").__version__,
        "dataset": str(DATASET_PATH.relative_to(ROOT)),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    MANIFEST_PATH.write_text(json.dumps({
        key: value for key, value in artifact.items() if key != "model"
    }, indent=2) + "\n", encoding="utf-8")

    # Exercise the serialized object itself, not only the in-memory estimator.
    loaded = joblib.load(MODEL_PATH)
    sample_prediction = loaded["model"].predict(X_test.iloc[:5])
    if len(sample_prediction) != 5 or not np.isfinite(sample_prediction).all():
        raise AssertionError("Serialized model inference smoke check failed.")

    print("Serialized model reload and five-row inference: passed.")
    print("Full-test metric parity against the saved selected result: passed.")
    print(f"Metrics: {metrics}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
