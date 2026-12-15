"""Chronological Ridge alpha/configuration search on saved v2 features only."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from .advanced_features_v2 import DATASET_PATH, GROUPS_PATH, REPORT_DIR, TARGET
    from .feature_ablation_v2 import (
        CONFIG_GROUPS,
        CATEGORICAL_FEATURES,
        TRAIN_START,
        TRAIN_END,
        TEST_START,
        TEST_END,
        _fixed_date_stratified_sample,
        _model_frame,
        _ridge_pipeline,
    )
except ImportError:
    from advanced_features_v2 import DATASET_PATH, GROUPS_PATH, REPORT_DIR, TARGET
    from feature_ablation_v2 import (
        CONFIG_GROUPS,
        CATEGORICAL_FEATURES,
        TRAIN_START,
        TRAIN_END,
        TEST_START,
        TEST_END,
        _fixed_date_stratified_sample,
        _model_frame,
        _ridge_pipeline,
    )


VALIDATION_TRAIN_END = pd.Timestamp("2024-09-18")
VALIDATION_START = pd.Timestamp("2024-09-19")
VALIDATION_END = pd.Timestamp("2024-09-23")
ALPHAS = (0.1, 1.0, 10.0, 100.0)
CONFIGURATIONS = ("historical_only", "complete")
WALL_BUDGET_SECONDS = 285

VALIDATION_PATH = REPORT_DIR / "ridge_v2_validation_search.csv"
COMPARISON_PATH = REPORT_DIR / "ridge_v2_model_comparison.csv"
PARAMETERS_PATH = REPORT_DIR / "ridge_v2_selected_parameters.json"
EXPLANATION_PATH = REPORT_DIR / "ridge_v2_explanation.md"


def _score(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "mae_minutes": float(mean_absolute_error(y_true, prediction)),
        "rmse_minutes": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "r2": float(r2_score(y_true, prediction)),
    }


def _load_features() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    if not DATASET_PATH.exists() or not GROUPS_PATH.exists():
        raise FileNotFoundError("The saved v2 feature dataset and manifest are required.")
    frame = pd.read_csv(DATASET_PATH, compression="gzip", parse_dates=["date"])
    if frame.columns.duplicated().any():
        raise ValueError("Saved v2 feature dataset has duplicate column names.")
    definitions = pd.read_csv(GROUPS_PATH)
    groups = definitions.groupby("feature_group", sort=False)["feature"].apply(list).to_dict()
    for config in CONFIGURATIONS:
        for group in CONFIG_GROUPS[config]:
            if group not in groups:
                raise ValueError(f"Feature manifest is missing {group}.")
    return frame, groups


def _features_for(config: str, groups: dict[str, list[str]]) -> list[str]:
    return list(dict.fromkeys(
        feature for group in CONFIG_GROUPS[config] for feature in groups[group]
    ))


def _ridge(features: list[str], groups: dict[str, list[str]], alpha: float):
    categorical = [feature for feature in features if feature in CATEGORICAL_FEATURES]
    numeric = [feature for feature in features if feature not in CATEGORICAL_FEATURES]
    model = _ridge_pipeline(numeric, categorical)
    model.set_params(model__alpha=alpha)
    return model


def _append_validation(row: dict[str, object]) -> None:
    pd.DataFrame([row]).to_csv(
        VALIDATION_PATH,
        mode="a",
        header=not VALIDATION_PATH.exists(),
        index=False,
    )


def _comparison_rows(
    selected_config: str,
    selected_alpha: float,
    test_metrics: dict[str, float],
    test_rows: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    canonical = pd.read_csv(REPORT_DIR / "canonical_model_metrics.csv")
    for _, item in canonical.iterrows():
        rows.append({
            "source": "canonical_existing",
            "configuration": "canonical_features",
            "model": item["model"],
            "alpha": np.nan,
            "mae_minutes": item["mae_minutes"],
            "rmse_minutes": item["rmse_minutes"],
            "r2": item["r2"],
            "test_rows": test_rows,
        })

    ablation = pd.read_csv(REPORT_DIR / "feature_ablation_v2_ridge_only_comparison.csv")
    for _, item in ablation.iterrows():
        rows.append({
            "source": "v2_group_ablation_existing",
            "configuration": item["configuration"],
            "model": "Ridge (alpha=10)",
            "alpha": 10.0,
            "mae_minutes": item["mae_minutes"],
            "rmse_minutes": item["rmse_minutes"],
            "r2": item["r2"],
            "test_rows": int(item["test_rows"]),
        })

    v2_full = pd.read_csv(REPORT_DIR / "feature_ablation_v2_resumed_metrics.csv")
    for _, item in v2_full.iterrows():
        rows.append({
            "source": "v2_complete_model_comparison_existing",
            "configuration": item["configuration"],
            "model": item["model"],
            "alpha": np.nan,
            "mae_minutes": item["mae_minutes"],
            "rmse_minutes": item["rmse_minutes"],
            "r2": item["r2"],
            "test_rows": int(item["test_rows"]),
        })

    rows.append({
        "source": "v2_selected_once_on_test",
        "configuration": selected_config,
        "model": "Tuned Ridge",
        "alpha": selected_alpha,
        **test_metrics,
        "test_rows": test_rows,
    })
    return pd.DataFrame(rows)


def run() -> None:
    started = time.monotonic()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if not VALIDATION_PATH.exists():
        VALIDATION_PATH.write_text(
            "configuration,alpha,validation_train_end,validation_start,validation_end,fit_rows,validation_rows,mae_minutes,rmse_minutes,r2\n",
            encoding="utf-8",
        )
    validation_results = pd.read_csv(VALIDATION_PATH)

    print("Loading saved v2 features; feature construction is not called.", flush=True)
    frame, groups = _load_features()
    train_period = frame.loc[frame.date.between(TRAIN_START, TRAIN_END)]
    fit_period = train_period.loc[train_period.date.le(VALIDATION_TRAIN_END)]
    validation = train_period.loc[
        train_period.date.between(VALIDATION_START, VALIDATION_END)
    ]
    final_train = _fixed_date_stratified_sample(train_period)
    test = frame.loc[frame.date.between(TEST_START, TEST_END)]
    validation_fit = _fixed_date_stratified_sample(fit_period)
    if validation.empty or test.empty or validation_fit.empty:
        raise ValueError("Validation or test period is absent from saved features.")
    if fit_period.date.max() >= validation.date.min() or validation.date.max() >= test.date.min():
        raise AssertionError("Chronological fit/validation/test boundaries overlap.")

    completed = {
        (str(row.configuration), float(row.alpha))
        for row in validation_results.itertuples(index=False)
    }
    y_val = validation[TARGET].to_numpy(dtype=float)
    missing = [
        (configuration, alpha)
        for configuration in CONFIGURATIONS
        for alpha in ALPHAS
        if (configuration, alpha) not in completed
    ]
    print(
        f"Validation fit rows={len(validation_fit):,}; validation rows={len(validation):,}; "
        f"final fit rows={len(final_train):,}; test rows={len(test):,}; pending candidates={len(missing)}.",
        flush=True,
    )

    for configuration, alpha in missing:
        if time.monotonic() - started >= WALL_BUDGET_SECONDS:
            print("Five-minute time budget reached; stopping before the next candidate.", flush=True)
            return
        features = _features_for(configuration, groups)
        X_fit, _, _ = _model_frame(validation_fit, features)
        X_val, _, _ = _model_frame(validation, features)
        model = _ridge(features, groups, alpha)
        model.fit(X_fit, validation_fit[TARGET].to_numpy(dtype=float))
        validation_prediction = model.predict(X_val)
        score = _score(y_val, validation_prediction)
        row = {
            "configuration": configuration,
            "alpha": alpha,
            "validation_train_end": VALIDATION_TRAIN_END.date().isoformat(),
            "validation_start": VALIDATION_START.date().isoformat(),
            "validation_end": VALIDATION_END.date().isoformat(),
            "fit_rows": len(validation_fit),
            "validation_rows": len(validation),
            **score,
        }
        _append_validation(row)
        print(
            f"Saved validation {configuration} alpha={alpha:g}: "
            f"MAE={score['mae_minutes']:.6f}, RMSE={score['rmse_minutes']:.6f}, R2={score['r2']:.6f}",
            flush=True,
        )

    validation_results = pd.read_csv(VALIDATION_PATH)
    expected = {(config, alpha) for config in CONFIGURATIONS for alpha in ALPHAS}
    finished = {
        (str(row.configuration), float(row.alpha))
        for row in validation_results.itertuples(index=False)
    }
    if not expected.issubset(finished):
        print("Validation search remains incomplete; final test evaluation was not run.", flush=True)
        return

    candidates = validation_results.loc[
        validation_results.configuration.isin(CONFIGURATIONS)
        & validation_results.alpha.isin(ALPHAS)
    ].sort_values(["mae_minutes", "rmse_minutes", "alpha"], kind="mergesort")
    winner = candidates.iloc[0]
    selected_config = str(winner.configuration)
    selected_alpha = float(winner.alpha)

    # Refit selected settings on the same deterministic full-period sample used
    # by the saved v2 complete experiment; this is the only test-set evaluation.
    selected_features = _features_for(selected_config, groups)
    X_train, _, _ = _model_frame(final_train, selected_features)
    X_test, _, _ = _model_frame(test, selected_features)
    final_model = _ridge(selected_features, groups, selected_alpha)
    final_model.fit(X_train, final_train[TARGET].to_numpy(dtype=float))
    test_prediction = final_model.predict(X_test)
    test_metrics = _score(test[TARGET].to_numpy(dtype=float), test_prediction)

    comparison = _comparison_rows(selected_config, selected_alpha, test_metrics, len(test))
    comparison.to_csv(COMPARISON_PATH, index=False)
    parameters = {
        "selected_configuration": selected_config,
        "selected_alpha": selected_alpha,
        "selection_metric": "validation MAE (minutes)",
        "validation_mae_minutes": float(winner.mae_minutes),
        "validation_rmse_minutes": float(winner.rmse_minutes),
        "validation_r2": float(winner.r2),
        "candidate_alphas": list(ALPHAS),
        "candidate_configurations": list(CONFIGURATIONS),
        "validation_fit_dates": [TRAIN_START.date().isoformat(), VALIDATION_TRAIN_END.date().isoformat()],
        "validation_dates": [VALIDATION_START.date().isoformat(), VALIDATION_END.date().isoformat()],
        "final_fit_dates": [TRAIN_START.date().isoformat(), TRAIN_END.date().isoformat()],
        "test_dates": [TEST_START.date().isoformat(), TEST_END.date().isoformat()],
        "validation_fit_rows": len(validation_fit),
        "validation_rows": len(validation),
        "final_fit_rows": len(final_train),
        "test_rows": len(test),
        "test_metrics": test_metrics,
    }
    PARAMETERS_PATH.write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
    EXPLANATION_PATH.write_text(
        "# Ridge v2 model improvement\n\n"
        f"Selected **{selected_config}** with Ridge alpha **{selected_alpha:g}** by lowest MAE on the chronological validation period ({VALIDATION_START.date()}–{VALIDATION_END.date()}); model fitting used dates through {VALIDATION_TRAIN_END.date()}. The test period was not used for selection.\n\n"
        f"The selected model was refit on the saved v2 protocol's deterministic 150,000-row sample from {TRAIN_START.date()}–{TRAIN_END.date()}, then evaluated once on all {len(test):,} test rows dated {TEST_START.date()}–{TEST_END.date()}. Test MAE={test_metrics['mae_minutes']:.6f}, RMSE={test_metrics['rmse_minutes']:.6f}, R²={test_metrics['r2']:.6f}.\n\n"
        "The comparison file includes the existing canonical baselines/models, saved v2 model and Ridge ablation results, and the newly selected Ridge result. Comparisons share the September 24–30 target rows but use their original training features and training conditions, so they are contextual rather than a controlled model-only comparison. Results are limited to one month of data; target semantics, prior-day outcome availability, and network snapshot provenance remain unresolved.\n",
        encoding="utf-8",
    )

    print("Validation candidates (sorted by validation MAE):", flush=True)
    print(candidates[["configuration", "alpha", "mae_minutes", "rmse_minutes", "r2"]].to_string(index=False), flush=True)
    print("Selected test result:", test_metrics, flush=True)
    print(f"Wrote {VALIDATION_PATH.name}, {COMPARISON_PATH.name}, {PARAMETERS_PATH.name}, {EXPLANATION_PATH.name}.", flush=True)
    print(f"Elapsed seconds: {time.monotonic() - started:.1f}", flush=True)


if __name__ == "__main__":
    run()
