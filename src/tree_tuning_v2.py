"""Small chronological parameter search for v2 Random Forest and HGB."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

try:
    from .advanced_features_v2 import DATASET_PATH, GROUPS_PATH, REPORT_DIR, TARGET
    from .feature_ablation_v2 import (
        CATEGORICAL_FEATURES,
        CONFIG_GROUPS,
        TRAIN_START,
        TRAIN_END,
        TEST_START,
        TEST_END,
        _fixed_date_stratified_sample,
        _hgb_frame,
        _model_frame,
        _ridge_pipeline,
    )
except ImportError:
    from advanced_features_v2 import DATASET_PATH, GROUPS_PATH, REPORT_DIR, TARGET
    from feature_ablation_v2 import (
        CATEGORICAL_FEATURES,
        CONFIG_GROUPS,
        TRAIN_START,
        TRAIN_END,
        TEST_START,
        TEST_END,
        _fixed_date_stratified_sample,
        _hgb_frame,
        _model_frame,
        _ridge_pipeline,
    )


VALIDATION_TRAIN_END = pd.Timestamp("2024-09-18")
VALIDATION_START = pd.Timestamp("2024-09-19")
VALIDATION_END = pd.Timestamp("2024-09-23")
RANDOM_STATE = 42
VALIDATION_PATH = REPORT_DIR / "tree_v2_validation_scores.csv"
PARAMETERS_PATH = REPORT_DIR / "tree_v2_selected_parameters.json"
COMPARISON_PATH = REPORT_DIR / "tree_v2_model_comparison.csv"
EXPLANATION_PATH = REPORT_DIR / "tree_v2_explanation.md"

RF_CANDIDATES = {
    "rf_compact": {"n_estimators": 20, "max_depth": 12, "min_samples_leaf": 15, "max_features": 0.8},
    "rf_existing_v2": {"n_estimators": 30, "max_depth": 14, "min_samples_leaf": 10, "max_features": 0.8},
}
HGB_CANDIDATES = {
    "hgb_60_iter": {"max_iter": 60, "learning_rate": 0.08, "max_leaf_nodes": 31, "l2_regularization": 1.0},
    "hgb_100_iter": {"max_iter": 100, "learning_rate": 0.08, "max_leaf_nodes": 31, "l2_regularization": 1.0},
}


def _score(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "mae_minutes": float(mean_absolute_error(y_true, prediction)),
        "rmse_minutes": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "r2": float(r2_score(y_true, prediction)),
    }


def _load_data():
    if not DATASET_PATH.exists() or not GROUPS_PATH.exists():
        raise FileNotFoundError("Saved v2 feature dataset and group manifest are required.")
    frame = pd.read_csv(DATASET_PATH, compression="gzip", parse_dates=["date"])
    definitions = pd.read_csv(GROUPS_PATH)
    groups = definitions.groupby("feature_group", sort=False)["feature"].apply(list).to_dict()
    features = list(dict.fromkeys(
        feature for group in CONFIG_GROUPS["complete"] for feature in groups[group]
    ))
    return frame, features


def _rf_pipeline(numeric: list[str], categorical: list[str], params: dict) -> Pipeline:
    preprocessor = _ridge_pipeline(numeric, categorical).named_steps["preprocess"]
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", RandomForestRegressor(
            **params,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])


def _comparison(test_metrics: dict[str, dict[str, float]], test_rows: int) -> pd.DataFrame:
    rows = []
    ridge_comparison = pd.read_csv(REPORT_DIR / "ridge_v2_model_comparison.csv")
    keep_ridge = ridge_comparison.loc[
        ridge_comparison.source.eq("v2_selected_once_on_test")
    ]
    for _, item in keep_ridge.iterrows():
        rows.append({
            "source": "tuned_ridge_v2",
            "model": "Tuned Ridge",
            "configuration": item["configuration"],
            "selected_parameters": f"alpha={item['alpha']:g}",
            "mae_minutes": item["mae_minutes"],
            "rmse_minutes": item["rmse_minutes"],
            "r2": item["r2"],
            "test_rows": int(item["test_rows"]),
        })

    prior = pd.read_csv(REPORT_DIR / "feature_ablation_v2_resumed_metrics.csv")
    for _, item in prior.iterrows():
        rows.append({
            "source": "existing_v2_complete",
            "model": item["model"],
            "configuration": "complete",
            "selected_parameters": "previous saved v2 settings",
            "mae_minutes": item["mae_minutes"],
            "rmse_minutes": item["rmse_minutes"],
            "r2": item["r2"],
            "test_rows": int(item["test_rows"]),
        })

    for model_name, metrics in test_metrics.items():
        params = SELECTED_PARAMETERS[model_name]
        rows.append({
            "source": "v2_tuned_once_on_test",
            "model": model_name,
            "configuration": "complete",
            "selected_parameters": json.dumps(params, sort_keys=True),
            **metrics,
            "test_rows": test_rows,
        })
    return pd.DataFrame(rows)


SELECTED_PARAMETERS: dict[str, dict] = {}


def run() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    # The validation CSV is a per-candidate checkpoint and is deliberately new.
    if any(path.exists() for path in (VALIDATION_PATH, PARAMETERS_PATH, COMPARISON_PATH, EXPLANATION_PATH)):
        raise FileExistsError("A tree_v2 report already exists; refusing to overwrite it.")

    frame, features = _load_data()
    fit_period = frame.loc[
        frame.date.between(TRAIN_START, VALIDATION_TRAIN_END)
    ]
    validation = frame.loc[
        frame.date.between(VALIDATION_START, VALIDATION_END)
    ]
    final_train_period = frame.loc[frame.date.between(TRAIN_START, TRAIN_END)]
    test = frame.loc[frame.date.between(TEST_START, TEST_END)]
    validation_fit = _fixed_date_stratified_sample(fit_period)
    final_train = _fixed_date_stratified_sample(final_train_period)
    if len(validation_fit) != 150_000 or len(final_train) != 150_000 or len(test) != 300_392:
        raise ValueError("Saved rows do not match the existing v2 evaluation protocol.")
    if fit_period.date.max() >= validation.date.min() or validation.date.max() >= test.date.min():
        raise AssertionError("Chronological split overlaps.")

    X_fit, numeric, categorical = _model_frame(validation_fit, features)
    X_val, _, _ = _model_frame(validation, features)
    y_fit = validation_fit[TARGET].to_numpy(dtype=float)
    y_val = validation[TARGET].to_numpy(dtype=float)
    validation_rows = []

    for candidate_name, params in RF_CANDIDATES.items():
        model = _rf_pipeline(numeric, categorical, params)
        model.fit(X_fit, y_fit)
        prediction = model.predict(X_val)
        validation_rows.append({
            "model": "Random Forest",
            "candidate": candidate_name,
            "parameters": json.dumps(params, sort_keys=True),
            **_score(y_val, prediction),
            "fit_rows": len(validation_fit),
            "validation_rows": len(validation),
        })
        pd.DataFrame(validation_rows).to_csv(VALIDATION_PATH, index=False)
        print(f"Saved validation {candidate_name}: MAE={validation_rows[-1]['mae_minutes']:.6f}", flush=True)

    hgb_fit, hgb_val = _hgb_frame(X_fit, X_val, categorical)
    for candidate_name, params in HGB_CANDIDATES.items():
        model = HistGradientBoostingRegressor(
            **params,
            max_bins=255,
            categorical_features="from_dtype",
            early_stopping=False,
            random_state=RANDOM_STATE,
        )
        model.fit(hgb_fit, y_fit)
        prediction = model.predict(hgb_val)
        validation_rows.append({
            "model": "HistGradientBoosting",
            "candidate": candidate_name,
            "parameters": json.dumps(params, sort_keys=True),
            **_score(y_val, prediction),
            "fit_rows": len(validation_fit),
            "validation_rows": len(validation),
        })
        pd.DataFrame(validation_rows).to_csv(VALIDATION_PATH, index=False)
        print(f"Saved validation {candidate_name}: MAE={validation_rows[-1]['mae_minutes']:.6f}", flush=True)

    validation_table = pd.DataFrame(validation_rows)
    selected_rows = validation_table.loc[
        validation_table.groupby("model")["mae_minutes"].idxmin()
    ].reset_index(drop=True)
    test_metrics: dict[str, dict[str, float]] = {}
    y_final = final_train[TARGET].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=float)
    X_final, final_numeric, final_categorical = _model_frame(final_train, features)
    X_test, _, _ = _model_frame(test, features)

    for row in selected_rows.itertuples(index=False):
        params = json.loads(row.parameters)
        SELECTED_PARAMETERS[row.model] = params
        if row.model == "Random Forest":
            model = _rf_pipeline(final_numeric, final_categorical, params)
            model.fit(X_final, y_final)
            prediction = model.predict(X_test)
        else:
            hgb_final, hgb_test = _hgb_frame(X_final, X_test, final_categorical)
            model = HistGradientBoostingRegressor(
                **params,
                max_bins=255,
                categorical_features="from_dtype",
                early_stopping=False,
                random_state=RANDOM_STATE,
            )
            model.fit(hgb_final, y_final)
            prediction = model.predict(hgb_test)
        test_metrics[row.model] = _score(y_test, prediction)

    comparison = _comparison(test_metrics, len(test))
    comparison.to_csv(COMPARISON_PATH, index=False)
    selected = {}
    for row in selected_rows.itertuples(index=False):
        selected[row.model] = {
            "candidate": row.candidate,
            "parameters": json.loads(row.parameters),
            "validation_mae_minutes": float(row.mae_minutes),
            "validation_rmse_minutes": float(row.rmse_minutes),
            "validation_r2": float(row.r2),
            "test_metrics": test_metrics[row.model],
        }
    PARAMETERS_PATH.write_text(json.dumps({
        "selection_metric": "validation MAE only",
        "validation_fit_dates": [TRAIN_START.date().isoformat(), VALIDATION_TRAIN_END.date().isoformat()],
        "validation_dates": [VALIDATION_START.date().isoformat(), VALIDATION_END.date().isoformat()],
        "final_fit_dates": [TRAIN_START.date().isoformat(), TRAIN_END.date().isoformat()],
        "test_dates": [TEST_START.date().isoformat(), TEST_END.date().isoformat()],
        "validation_fit_rows": len(validation_fit),
        "validation_rows": len(validation),
        "final_fit_rows": len(final_train),
        "test_rows": len(test),
        "selected": selected,
    }, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Random Forest and HistGradientBoosting v2 tuning",
        "",
        "Hyperparameters were selected by validation MAE only. The fit window was September 1–18 and the validation window September 19–23. After selection, each winner was refit on the same deterministic 150,000-row September 1–23 sample used in the saved v2 experiments and evaluated once on the 300,392 rows dated September 24–30.",
        "",
    ]
    for row in selected_rows.itertuples(index=False):
        lines.append(
            f"- **{row.model}:** selected `{row.candidate}` with validation MAE {row.mae_minutes:.6f}; test MAE {test_metrics[row.model]['mae_minutes']:.6f}, RMSE {test_metrics[row.model]['rmse_minutes']:.6f}, R² {test_metrics[row.model]['r2']:.6f}."
        )
    lines.extend([
        "",
        "The comparison CSV includes the previously tuned Ridge result and existing v2 baseline/models. Model comparisons use the same test rows, but legacy models may have different feature transformations or training samples. This is one month of data; target semantics, prior-day outcome availability, and graph snapshot timing remain limitations. No test metric was used for candidate selection.",
    ])
    EXPLANATION_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Validation candidates:")
    print(validation_table[["model", "candidate", "mae_minutes", "rmse_minutes", "r2"]].to_string(index=False))
    print("Selected test metrics:", test_metrics)
    print(f"Wrote {VALIDATION_PATH.name}, {PARAMETERS_PATH.name}, {COMPARISON_PATH.name}, {EXPLANATION_PATH.name}.")


if __name__ == "__main__":
    run()
