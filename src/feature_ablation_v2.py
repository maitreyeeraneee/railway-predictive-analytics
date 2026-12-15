"""Controlled, chronological feature-group ablation for v2 railway features.

Run from the repository root with ``python src/feature_ablation_v2.py``.
All configurations share one chronological holdout and one deterministic,
date-stratified training subset. No test period is used for fitting or tuning.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:  # Support both ``python src/feature_ablation_v2.py`` and package imports.
    from .advanced_features_v2 import (
        DATASET_PATH,
        GROUPS_PATH,
        PROCESSED_DIR,
        REPORT_DIR,
        TARGET,
        build_feature_dataset,
    )
except ImportError:
    from advanced_features_v2 import (
        DATASET_PATH,
        GROUPS_PATH,
        PROCESSED_DIR,
        REPORT_DIR,
        TARGET,
        build_feature_dataset,
    )


TRAIN_START = pd.Timestamp("2024-09-01")
TRAIN_END = pd.Timestamp("2024-09-23")
TEST_START = pd.Timestamp("2024-09-24")
TEST_END = pd.Timestamp("2024-09-30")
RANDOM_STATE = 42
MAX_TRAIN_ROWS = 150_000
RARE_CATEGORY_MIN_FREQUENCY = 25
HGB_MAX_ITER = 60

CONFIG_GROUPS = {
    "schedule_calendar": ["schedule_calendar"],
    "identity_only": ["train_station_identity"],
    "historical_only": ["historical_delays"],
    "network_only": ["railway_network"],
    "schedule_plus_identity": ["schedule_calendar", "train_station_identity"],
    "combined_non_network": [
        "schedule_calendar", "train_station_identity", "historical_delays"
    ],
    "complete_without_interactions": [
        "schedule_calendar", "train_station_identity", "historical_delays", "railway_network"
    ],
    "complete": [
        "schedule_calendar", "train_station_identity", "historical_delays", "railway_network", "interactions"
    ],
}
CATEGORICAL_FEATURES = {
    "train", "station", "scheduled_time_of_day", "network_component_id"
}


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = np.abs(actual - predicted)
    return {
        "mae_minutes": float(mean_absolute_error(actual, predicted)),
        "rmse_minutes": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "median_absolute_error_minutes": float(median_absolute_error(actual, predicted)),
        "within_15_minutes_pct": float((errors <= 15).mean() * 100),
        "within_30_minutes_pct": float((errors <= 30).mean() * 100),
    }


def _fixed_date_stratified_sample(train: pd.DataFrame) -> pd.DataFrame:
    """Select a deterministic, target-independent sample with every train day."""
    if len(train) <= MAX_TRAIN_ROWS:
        return train.copy()
    counts = train.groupby("date", sort=True).size()
    exact = counts * (MAX_TRAIN_ROWS / len(train))
    quotas = np.floor(exact).astype(int)
    remaining = MAX_TRAIN_ROWS - int(quotas.sum())
    if remaining:
        fractional_order = (exact - quotas).sort_values(ascending=False, kind="mergesort").index
        quotas.loc[fractional_order[:remaining]] += 1

    sampled = []
    for date, quota in quotas.items():
        day_rows = train.loc[train["date"].eq(date)]
        if quota >= len(day_rows):
            sampled.append(day_rows)
            continue
        hashes = pd.util.hash_pandas_object(
            day_rows["row_id"], index=False, hash_key="v2ablationseed42"
        )
        selected_indices = hashes.nsmallest(int(quota), keep="first").index
        sampled.append(day_rows.loc[selected_indices])
    result = pd.concat(sampled, ignore_index=False).sort_values("row_id", kind="mergesort")
    if len(result) != MAX_TRAIN_ROWS or result["date"].nunique() != train["date"].nunique():
        raise AssertionError("Deterministic training sample lost its size or date coverage.")
    return result.reset_index(drop=True)


def _model_frame(frame: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    numeric = [feature for feature in features if feature not in CATEGORICAL_FEATURES]
    categorical = [feature for feature in features if feature in CATEGORICAL_FEATURES]
    X = frame[features].copy()
    for column in categorical:
        X[column] = X[column].astype("string").fillna("__MISSING__").astype(str)
    for column in numeric:
        X[column] = pd.to_numeric(X[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return X, numeric, categorical


def _ridge_pipeline(numeric: list[str], categorical: list[str]) -> Pipeline:
    transformers = []
    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=RARE_CATEGORY_MIN_FREQUENCY,
            ),
            categorical,
        ))
    return Pipeline([
        ("preprocess", ColumnTransformer(transformers, remainder="drop")),
        ("model", Ridge(alpha=10.0, solver="lsqr")),
    ])


def _hgb_frame(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    categorical: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use native HGB categories, capped using training rows only."""
    train_out = X_train.copy()
    test_out = X_test.copy()
    for column in categorical:
        values = train_out[column].astype("string").fillna("__MISSING__")
        frequencies = values.value_counts(dropna=False)
        # Keep at most 253 observed values plus OTHER and MISSING (255 bins).
        top_values = frequencies.index[:253].astype(str).tolist()
        known = set(top_values)
        categories = list(dict.fromkeys([*top_values, "__OTHER__", "__MISSING__"]))
        if len(categories) > 255:
            categories = categories[:255]
        def encode(series: pd.Series) -> pd.Categorical:
            strings = series.astype("string").fillna("__MISSING__").astype(str)
            mapped = strings.where(strings.isin(known | {"__MISSING__"}), "__OTHER__")
            return pd.Categorical(mapped, categories=categories)
        train_out[column] = encode(train_out[column])
        test_out[column] = encode(test_out[column])
    return train_out, test_out


def _ridge_coefficients(
    pipeline: Pipeline,
    configuration: str,
    feature_groups: dict[str, list[str]],
) -> pd.DataFrame:
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    coefficients = pipeline.named_steps["model"].coef_
    feature_to_group = {
        feature: group
        for group, values in feature_groups.items()
        for feature in values
    }
    records = []
    for name, coefficient in zip(names, coefficients):
        clean = name.split("__", 1)[-1]
        # OHE names use the original column name followed by its category.
        candidates = sorted(feature_to_group, key=len, reverse=True)
        source = next(
            (feature for feature in candidates if clean == feature or clean.startswith(feature + "_")),
            clean,
        )
        records.append({
            "configuration": configuration,
            "encoded_feature": name,
            "source_feature": source,
            "feature_group": feature_to_group.get(source, "imputation_indicator_or_other"),
            "coefficient": float(coefficient),
            "absolute_coefficient": float(abs(coefficient)),
        })
    return pd.DataFrame(records).sort_values("absolute_coefficient", ascending=False)


def _save_visualizations(metrics: pd.DataFrame, report_dir: Path) -> None:
    model_metrics = metrics.loc[metrics["model"].ne("Training median baseline")]
    pivot = model_metrics.pivot(index="configuration", columns="model", values="mae_minutes")
    order = list(CONFIG_GROUPS)
    pivot = pivot.reindex(order)
    axes = pivot.plot(kind="bar", figsize=(15, 7), width=0.82)
    baseline = float(metrics.loc[metrics.model.eq("Training median baseline"), "mae_minutes"].iloc[0])
    axes.axhline(baseline, color="black", linestyle="--", linewidth=1.2, label="Training median baseline")
    axes.set_ylabel("Mean absolute error (minutes)")
    axes.set_xlabel("Feature configuration")
    axes.set_title("V2 feature ablation: holdout MAE by model")
    axes.tick_params(axis="x", labelrotation=25)
    axes.legend(title="Model", frameon=False)
    axes.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(report_dir / "feature_ablation_v2_mae_comparison.png", dpi=180)
    plt.close()

    marginals = []
    transitions = [
        ("Identity added to schedule", "schedule_calendar", "schedule_plus_identity"),
        ("History added to schedule + identity", "schedule_plus_identity", "combined_non_network"),
        ("Network added to non-network", "combined_non_network", "complete_without_interactions"),
        ("Interactions added to all feature groups", "complete_without_interactions", "complete"),
    ]
    for model in sorted(model_metrics.model.unique()):
        for label, lower, upper in transitions:
            lower_value = model_metrics.loc[
                model_metrics.configuration.eq(lower) & model_metrics.model.eq(model), "mae_minutes"
            ].iloc[0]
            upper_value = model_metrics.loc[
                model_metrics.configuration.eq(upper) & model_metrics.model.eq(model), "mae_minutes"
            ].iloc[0]
            marginals.append({"model": model, "addition": label, "delta_mae_minutes": upper_value - lower_value})
    marginal_frame = pd.DataFrame(marginals)
    fig, ax = plt.subplots(figsize=(13, 6))
    labels = [f"{row.addition}\n{row.model}" for row in marginal_frame.itertuples()]
    colors = ["#2b7bba" if value < 0 else "#c94c4c" for value in marginal_frame.delta_mae_minutes]
    ax.bar(np.arange(len(marginal_frame)), marginal_frame.delta_mae_minutes, color=colors)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    ax.set_ylabel("Change in MAE (minutes; negative is better)")
    ax.set_title("Marginal feature-group contribution in nested ablations")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(report_dir / "feature_ablation_v2_group_contribution.png", dpi=180)
    plt.close(fig)
    marginal_frame.to_csv(report_dir / "feature_ablation_v2_marginal_effects.csv", index=False)


def _write_interpretation(metrics: pd.DataFrame, report_dir: Path, train_period_rows: int, fit_rows: int, test_rows: int) -> None:
    learned = metrics.loc[metrics.model.ne("Training median baseline")].copy()
    best = learned.loc[learned.mae_minutes.idxmin()]
    lines = [
        "# V2 feature ablation: results and interpretation",
        "",
        f"This report was generated from one chronological split: training dates {TRAIN_START.date()}–{TRAIN_END.date()} and test dates {TEST_START.date()}–{TEST_END.date()}.",
        f"Training-period rows: {train_period_rows:,}; fixed date-stratified model-fit rows: {fit_rows:,}; identical test rows: {test_rows:,}.",
        "The model-fit sample is deterministic, target-independent, stratified by service date, and shared by every configuration. HGB uses fixed iteration settings with early stopping disabled. No test-period tuning was performed.",
        "",
        "## Findings",
        "",
        f"Best observed model/configuration by MAE: **{best.model} / {best.configuration}**, MAE {best.mae_minutes:.4f} minutes, RMSE {best.rmse_minutes:.4f}, R² {best.r2:.4f}.",
    ]
    for model in sorted(learned.model.unique()):
        subset = learned.loc[learned.model.eq(model)].set_index("configuration")
        identity_delta = subset.loc["schedule_plus_identity", "mae_minutes"] - subset.loc["schedule_calendar", "mae_minutes"]
        history_delta = subset.loc["combined_non_network", "mae_minutes"] - subset.loc["schedule_plus_identity", "mae_minutes"]
        network_delta = subset.loc["complete_without_interactions", "mae_minutes"] - subset.loc["combined_non_network", "mae_minutes"]
        interaction_delta = subset.loc["complete", "mae_minutes"] - subset.loc["complete_without_interactions", "mae_minutes"]
        nonnetwork_delta = subset.loc["combined_non_network", "mae_minutes"] - subset.loc["schedule_calendar", "mae_minutes"]
        lines.append(
            f"- **{model}:** identity addition ΔMAE {identity_delta:+.4f} min; history addition ΔMAE {history_delta:+.4f} min; network addition without interactions ΔMAE {network_delta:+.4f} min; interaction addition ΔMAE {interaction_delta:+.4f} min; combined non-network vs schedule-only ΔMAE {nonnetwork_delta:+.4f} min. Negative values indicate lower MAE."
        )
    lines.extend([
        "",
        "These are marginal comparisons along the stated nested sequence, not causal estimates; correlated feature groups and model-specific encodings can change their apparent contribution. Standalone group-only scores are available in the comparison CSV. A single month and one holdout cannot establish seasonal or timetable-shift robustness. Historical features assume prior service-date outcomes are available before the next daily forecast; source availability timestamps are absent. Static network features also lack effective-date provenance.",
        "The training median is the baseline. Results are reported as observed; a feature group may worsen the holdout score. Do not treat this one holdout as a tuning set.",
    ])
    (report_dir / "feature_ablation_v2_interpretation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def resume_unfinished_complete() -> pd.DataFrame:
    """Fit only the previously unfinished complete configuration.

    This path consumes the already-built v2 dataset and feature manifest. It
    deliberately does not call the feature builder or rewrite its artifacts.
    Results use resume-specific names because earlier completed ablations were
    not checkpointed by the interrupted original run.
    """
    if not DATASET_PATH.exists() or not GROUPS_PATH.exists():
        raise FileNotFoundError("Saved v2 feature dataset and group manifest are required for resume.")
    dataset = pd.read_csv(DATASET_PATH, compression="gzip", parse_dates=["date"])
    definitions = pd.read_csv(GROUPS_PATH)
    groups = definitions.groupby("feature_group", sort=False)["feature"].apply(list).to_dict()
    required_groups = CONFIG_GROUPS["complete"]
    absent_groups = set(required_groups) - set(groups)
    if absent_groups:
        raise ValueError(f"Saved feature manifest is missing groups: {sorted(absent_groups)}")

    train_period = dataset.loc[dataset.date.between(TRAIN_START, TRAIN_END)].copy()
    test = dataset.loc[dataset.date.between(TEST_START, TEST_END)].copy()
    if len(test) == 0 or train_period.empty:
        raise ValueError("Saved dataset lacks the expected chronological split rows.")
    train = _fixed_date_stratified_sample(train_period)
    features = list(dict.fromkeys(
        feature for group_name in required_groups for feature in groups[group_name]
    ))
    y_train = train[TARGET].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=float)
    median_prediction = np.full(len(test), float(np.median(y_train)))
    rows = [{
        "configuration": "baseline", "model": "Training median baseline",
        **_metrics(y_test, median_prediction), "train_period_rows": len(train_period),
        "fit_rows": len(train), "test_rows": len(test), "raw_feature_count": 0,
    }]
    prediction_output = test[["row_id", "train", "station", "date", TARGET]].rename(
        columns={TARGET: "actual_arrival_delay_minutes"}
    ).copy()
    prediction_output["training_median_baseline_prediction_minutes"] = median_prediction

    X_train, numeric, categorical = _model_frame(train, features)
    X_test, _, _ = _model_frame(test, features)

    ridge = _ridge_pipeline(numeric, categorical)
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)
    rows.append({
        "configuration": "complete", "model": "Ridge",
        **_metrics(y_test, ridge_pred), "train_period_rows": len(train_period),
        "fit_rows": len(train), "test_rows": len(test), "raw_feature_count": len(features),
    })
    prediction_output["complete__ridge_prediction_minutes"] = ridge_pred
    coefficients = _ridge_coefficients(ridge, "complete", groups)

    hgb_train, hgb_test = _hgb_frame(X_train, X_test, categorical)
    hgb = HistGradientBoostingRegressor(
        max_iter=HGB_MAX_ITER,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        max_bins=255,
        categorical_features="from_dtype",
        early_stopping=False,
        random_state=RANDOM_STATE,
    )
    hgb.fit(hgb_train, y_train)
    hgb_pred = hgb.predict(hgb_test)
    rows.append({
        "configuration": "complete", "model": "Histogram gradient boosting",
        **_metrics(y_test, hgb_pred), "train_period_rows": len(train_period),
        "fit_rows": len(train), "test_rows": len(test), "raw_feature_count": len(features),
    })
    prediction_output["complete__hist_gradient_boosting_prediction_minutes"] = hgb_pred

    forest = Pipeline([
        ("preprocess", _ridge_pipeline(numeric, categorical).named_steps["preprocess"]),
        ("model", RandomForestRegressor(
            n_estimators=30, max_depth=14, min_samples_leaf=10,
            max_features=0.8, n_jobs=-1, random_state=RANDOM_STATE,
        )),
    ])
    forest.fit(X_train, y_train)
    forest_pred = forest.predict(X_test)
    rows.append({
        "configuration": "complete", "model": "Random forest",
        **_metrics(y_test, forest_pred), "train_period_rows": len(train_period),
        "fit_rows": len(train), "test_rows": len(test), "raw_feature_count": len(features),
    })
    prediction_output["complete__random_forest_prediction_minutes"] = forest_pred

    metrics = pd.DataFrame(rows)
    metrics_path = REPORT_DIR / "feature_ablation_v2_resumed_metrics.csv"
    predictions_path = REPORT_DIR / "feature_ablation_v2_resumed_predictions.csv.gz"
    coefficients_path = REPORT_DIR / "feature_ablation_v2_resumed_ridge_coefficients.csv"
    status_path = REPORT_DIR / "feature_ablation_v2_resume_status.md"
    metrics.to_csv(metrics_path, index=False)
    prediction_output.to_csv(predictions_path, index=False, compression="gzip")
    coefficients.to_csv(coefficients_path, index=False)
    status_path.write_text(
        "# V2 ablation resume status\n\n"
        "The original run completed `schedule_calendar`, `identity_only`, `historical_only`, `network_only`, `schedule_plus_identity`, `combined_non_network`, and `complete_without_interactions` according to its captured console output. It stopped before completing `complete`. The original script did not checkpoint per-configuration metrics or predictions, so those completed configurations were not rerun and their scores cannot be recovered from repository artifacts. Only `complete` was resumed from the saved feature dataset and group manifest.\n\n"
        f"Resume used {len(train_period):,} rows in the chronological training period, the deterministic {len(train):,}-row fit sample, and all {len(test):,} test rows. See `{metrics_path.name}` and `{predictions_path.name}`.\n",
        encoding="utf-8",
    )
    print("Resumed only complete configuration from the saved v2 feature dataset.")
    print(metrics[["configuration", "model", "mae_minutes", "rmse_minutes", "r2", "median_absolute_error_minutes", "within_15_minutes_pct", "within_30_minutes_pct"]].to_string(index=False))
    print(f"Wrote {metrics_path.name}")
    print(f"Wrote {predictions_path.name}")
    print(f"Wrote {coefficients_path.name}")
    print(f"Wrote {status_path.name}")
    return metrics


def run(include_random_forest: bool = True) -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    dataset, groups, definitions = build_feature_dataset()
    dataset.to_csv(DATASET_PATH, index=False, compression="gzip")
    definitions.to_csv(GROUPS_PATH, index=False)

    train_period = dataset.loc[dataset.date.between(TRAIN_START, TRAIN_END)].copy()
    test = dataset.loc[dataset.date.between(TEST_START, TEST_END)].copy()
    if train_period.empty or test.empty:
        raise ValueError("Expected chronological train and test windows are missing.")
    if train_period.date.min() != TRAIN_START or train_period.date.max() != TRAIN_END:
        raise ValueError("Training dates do not match the documented split.")
    if test.date.min() != TEST_START or test.date.max() != TEST_END:
        raise ValueError("Test dates do not match the documented split.")
    if train_period.date.max() >= test.date.min():
        raise AssertionError("Train/test dates overlap.")

    train = _fixed_date_stratified_sample(train_period)
    y_train = train[TARGET].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=float)
    if not np.isfinite(y_train).all() or not np.isfinite(y_test).all():
        raise ValueError("Non-finite target values found in selected rows.")
    median_prediction = np.full(len(test), float(np.median(y_train)))
    metric_rows = [{
        "configuration": "baseline",
        "model": "Training median baseline",
        **_metrics(y_test, median_prediction),
        "train_period_rows": len(train_period),
        "fit_rows": len(train),
        "test_rows": len(test),
        "raw_feature_count": 0,
    }]
    prediction_output = test[["row_id", "train", "station", "date", TARGET]].rename(
        columns={TARGET: "actual_arrival_delay_minutes"}
    ).copy()
    prediction_output["training_median_baseline_prediction_minutes"] = median_prediction
    ridge_coefficients = []

    models = ["Ridge", "Histogram gradient boosting"]
    if include_random_forest:
        models.append("Random forest")
    for configuration, group_names in CONFIG_GROUPS.items():
        features = list(dict.fromkeys(
            feature for group_name in group_names for feature in groups[group_name]
        ))
        if not features:
            raise AssertionError(f"Configuration {configuration} has no features.")
        X_train, numeric, categorical = _model_frame(train, features)
        X_test, _, _ = _model_frame(test, features)

        ridge = _ridge_pipeline(numeric, categorical)
        ridge.fit(X_train, y_train)
        ridge_prediction = ridge.predict(X_test)
        metric_rows.append({
            "configuration": configuration, "model": "Ridge",
            **_metrics(y_test, ridge_prediction),
            "train_period_rows": len(train_period), "fit_rows": len(train),
            "test_rows": len(test), "raw_feature_count": len(features),
        })
        prediction_output[f"{configuration}__ridge_prediction_minutes"] = ridge_prediction
        if configuration == "complete":
            ridge_coefficients.append(_ridge_coefficients(ridge, configuration, groups))

        hgb_train, hgb_test = _hgb_frame(X_train, X_test, categorical)
        hgb = HistGradientBoostingRegressor(
            max_iter=HGB_MAX_ITER,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            max_bins=255,
            categorical_features="from_dtype",
            early_stopping=False,
            random_state=RANDOM_STATE,
        )
        hgb.fit(hgb_train, y_train)
        hgb_prediction = hgb.predict(hgb_test)
        metric_rows.append({
            "configuration": configuration, "model": "Histogram gradient boosting",
            **_metrics(y_test, hgb_prediction),
            "train_period_rows": len(train_period), "fit_rows": len(train),
            "test_rows": len(test), "raw_feature_count": len(features),
        })
        prediction_output[f"{configuration}__hist_gradient_boosting_prediction_minutes"] = hgb_prediction

        if include_random_forest:
            forest = Pipeline([
                ("preprocess", _ridge_pipeline(numeric, categorical).named_steps["preprocess"]),
                ("model", RandomForestRegressor(
                    n_estimators=30,
                    max_depth=14,
                    min_samples_leaf=10,
                    max_features=0.8,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                )),
            ])
            forest.fit(X_train, y_train)
            forest_prediction = forest.predict(X_test)
            metric_rows.append({
                "configuration": configuration, "model": "Random forest",
                **_metrics(y_test, forest_prediction),
                "train_period_rows": len(train_period), "fit_rows": len(train),
                "test_rows": len(test), "raw_feature_count": len(features),
            })
            prediction_output[f"{configuration}__random_forest_prediction_minutes"] = forest_prediction
        print(f"Completed {configuration}: {len(features)} raw features across {', '.join(models)}.", flush=True)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(REPORT_DIR / "feature_ablation_v2_metrics.csv", index=False)
    prediction_output.to_csv(
        REPORT_DIR / "feature_ablation_v2_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    if ridge_coefficients:
        pd.concat(ridge_coefficients, ignore_index=True).to_csv(
            REPORT_DIR / "feature_ablation_v2_ridge_coefficients.csv", index=False
        )
    _save_visualizations(metrics, REPORT_DIR)
    _write_interpretation(metrics, REPORT_DIR, len(train_period), len(train), len(test))
    print(f"Saved v2 feature dataset: {DATASET_PATH}")
    print(f"Saved v2 metrics and predictions under {REPORT_DIR}")
    print(metrics[["configuration", "model", "mae_minutes", "rmse_minutes", "r2"]].to_string(index=False))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-random-forest",
        action="store_true",
        help="Run Ridge and histogram boosting only; reduces repeated ablation compute.",
    )
    parser.add_argument(
        "--resume-unfinished",
        action="store_true",
        help="Resume only the complete configuration from saved v2 features; do not rebuild them.",
    )
    args = parser.parse_args()
    if args.resume_unfinished:
        resume_unfinished_complete()
    else:
        run(include_random_forest=not args.skip_random_forest)


if __name__ == "__main__":
    main()
