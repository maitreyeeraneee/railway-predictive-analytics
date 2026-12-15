"""Reproducible daily-rolling evaluation for railway arrival delays.

This script intentionally builds its features from raw inputs so the evaluation
does not depend on a previously materialized dataset with unknown provenance.
It does not modify existing models, datasets, or reports.
"""

from pathlib import Path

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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "Indian-Railway-Network-and-Delays"
REPORT_DIR = ROOT / "reports"
DELAY_PATH = RAW_DIR / "train_routes_delays_Sep2024.csv"
CENTRALITY_PATH = REPORT_DIR / "graph_centrality.csv"

TRAIN_END = pd.Timestamp("2024-09-23")
TRAIN_START = pd.Timestamp("2024-09-01")
TEST_START = pd.Timestamp("2024-09-24")
TEST_END = pd.Timestamp("2024-09-30")
RANDOM_STATE = 42

GRAPH_FEATURES = [
    "degree",
    "degree_centrality",
    "weighted_degree",
    "betweenness",
    "closeness",
]
HISTORY_FEATURES = [
    "station_previous_mean_delay",
    "station_previous_median_delay",
    "station_previous_record_count",
    "station_previous_on_time_rate",
    "station_rolling_mean_3",
    "station_rolling_mean_7",
    "station_rolling_median_7",
    "station_rolling_on_time_rate_7",
    "station_rolling_count_7",
    "has_station_history",
]
FEATURES = [
    "day",
    "day_of_week",
    "is_weekend",
    "scheduled_arrival_hour",
    "scheduled_arrival_minute",
    *GRAPH_FEATURES,
    *HISTORY_FEATURES,
]
TARGET = "arr_delay"


def build_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build prediction-time features and unmodified label diagnostics."""
    raw = pd.read_csv(DELAY_PATH)
    required = {
        "train", "date", "station", "sch_arr", "act_arr", TARGET
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Raw input is missing required columns: {missing}")

    data = raw.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data["train"] = data["train"].astype("string").str.strip()
    data["station"] = data["station"].astype("string").str.strip()
    data = data.dropna(subset=["date", "station", "train", TARGET]).copy()
    if data.empty:
        raise ValueError("No usable raw observations remain after required-field checks.")

    # Schedules and calendar values are known at forecast time. Actual arrival
    # and departure columns are deliberately never included in FEATURES.
    scheduled = pd.to_datetime(data["sch_arr"], format="%I:%M %p", errors="coerce")
    data["day"] = data["date"].dt.day
    data["day_of_week"] = data["date"].dt.day_of_week
    data["is_weekend"] = (data["day_of_week"] >= 5).astype("int8")
    data["scheduled_arrival_hour"] = scheduled.dt.hour
    data["scheduled_arrival_minute"] = scheduled.dt.minute

    centrality = pd.read_csv(CENTRALITY_PATH)
    expected_graph_cols = {"station", *GRAPH_FEATURES}
    if expected_graph_cols - set(centrality.columns):
        raise ValueError(
            "Graph centrality input lacks columns: "
            f"{sorted(expected_graph_cols - set(centrality.columns))}"
        )
    centrality["station"] = centrality["station"].astype("string").str.strip()
    if centrality["station"].duplicated().any():
        raise ValueError("Graph centrality must have at most one row per station.")
    for col in GRAPH_FEATURES:
        centrality[col] = pd.to_numeric(centrality[col], errors="coerce")
    data = data.merge(
        centrality[["station", *GRAPH_FEATURES]],
        how="left",
        on="station",
        validate="many_to_one",
    )
    data[GRAPH_FEATURES] = data[GRAPH_FEATURES].fillna(0)

    # Aggregate each station-day first, then shift the complete station-day
    # series so no arrival from the prediction day enters its history.
    daily = (
        data.groupby(["station", "date"], sort=True, observed=True)
        .agg(
            daily_mean_delay=(TARGET, "mean"),
            daily_median_delay=(TARGET, "median"),
            daily_delay_count=(TARGET, "size"),
            daily_on_time_rate=(TARGET, lambda s: (s <= 0).mean()),
        )
        .reset_index()
        .sort_values(["station", "date"], kind="mergesort")
        .reset_index(drop=True)
    )
    grouped = daily.groupby("station", sort=False, observed=True)
    daily["station_previous_mean_delay"] = grouped["daily_mean_delay"].shift(1)
    daily["station_previous_median_delay"] = grouped["daily_median_delay"].shift(1)
    daily["station_previous_record_count"] = grouped["daily_delay_count"].shift(1)
    daily["station_previous_on_time_rate"] = grouped["daily_on_time_rate"].shift(1)

    for window in (3, 7):
        daily[f"station_rolling_mean_{window}"] = (
            daily.groupby("station", sort=False, observed=True)["daily_mean_delay"]
            .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
        )
    daily["station_rolling_median_7"] = (
        daily.groupby("station", sort=False, observed=True)["daily_median_delay"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).median())
    )
    daily["station_rolling_on_time_rate_7"] = (
        daily.groupby("station", sort=False, observed=True)["daily_on_time_rate"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    )
    daily["station_rolling_count_7"] = (
        daily.groupby("station", sort=False, observed=True)["daily_delay_count"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    )

    history = daily[["station", "date", *HISTORY_FEATURES[:-1]]].copy()
    data = data.merge(
        history,
        on=["station", "date"],
        how="left",
        validate="many_to_one",
    )
    data["has_station_history"] = data["station_previous_mean_delay"].notna().astype("int8")

    # This audit uses actual time only to describe the label; it is not a model
    # feature and is excluded from all training matrices.
    actual = pd.to_datetime(data["act_arr"], format="%I:%M %p", errors="coerce")
    actual_clock = actual.dt.hour * 60 + actual.dt.minute
    scheduled_clock = scheduled.loc[data.index].dt.hour * 60 + scheduled.loc[data.index].dt.minute
    clock_delta = actual_clock - scheduled_clock
    modulo_match = (clock_delta.mod(1440) == data[TARGET].mod(1440))
    diagnostics = pd.DataFrame(
        [
            {"diagnostic": "usable_rows", "value": len(data)},
            {"diagnostic": "negative_arrival_delay_rows", "value": int((data[TARGET] < 0).sum())},
            {"diagnostic": "zero_arrival_delay_rows", "value": int((data[TARGET] == 0).sum())},
            {"diagnostic": "positive_arrival_delay_rows", "value": int((data[TARGET] > 0).sum())},
            {"diagnostic": "actual_clock_earlier_than_scheduled_rows", "value": int((clock_delta < 0).sum())},
            {"diagnostic": "delay_matches_clock_difference_mod_24h_rows", "value": int(modulo_match.sum())},
            {"diagnostic": "delay_mismatch_mod_24h_rows", "value": int((~modulo_match).sum())},
            {"diagnostic": "arrival_delay_over_24h_rows", "value": int((data[TARGET] >= 1440).sum())},
            {"diagnostic": "maximum_arrival_delay_minutes", "value": float(data[TARGET].max())},
            {"diagnostic": "duplicate_train_date_station_keys", "value": int(data.duplicated(["train", "date", "station"]).sum())},
        ]
    )
    return data, diagnostics


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = np.abs(actual - predicted)
    return {
        "mae_minutes": float(mean_absolute_error(actual, predicted)),
        "rmse_minutes": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "median_absolute_error_minutes": float(median_absolute_error(actual, predicted)),
        "within_15_minutes_pct": float(np.mean(error <= 15) * 100),
        "within_30_minutes_pct": float(np.mean(error <= 30) * 100),
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    forbidden_features = {"act_arr", "act_dep", "arr_delay", "dep_delay"}
    if forbidden_features.intersection(FEATURES):
        raise AssertionError("Actual-time or target columns cannot be model features.")
    frame, diagnostics = build_features()
    diagnostics.to_csv(REPORT_DIR / "canonical_target_diagnostics.csv", index=False)

    train = frame.loc[frame["date"] <= TRAIN_END].copy()
    test = frame.loc[frame["date"].between(TEST_START, TEST_END)].copy()
    if train.empty or test.empty:
        raise ValueError("Chronological train or test partition is empty.")
    if train["date"].max() >= test["date"].min():
        raise AssertionError("Chronological split overlaps.")
    if (
        train["date"].min() != TRAIN_START
        or train["date"].max() != TRAIN_END
        or test["date"].min() != TEST_START
        or test["date"].max() != TEST_END
    ):
        raise ValueError("Input dates do not cover the documented train/test windows.")

    # One fixed feature matrix and identical, complete train/test rows for each
    # learned model. Identifier columns and all actual-time fields are excluded.
    X_train = train[FEATURES].replace([np.inf, -np.inf], np.nan)
    X_test = test[FEATURES].replace([np.inf, -np.inf], np.nan)
    y_train = train[TARGET].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=float)
    if not np.isfinite(y_train).all() or not np.isfinite(y_test).all():
        raise ValueError("Non-finite targets found after required-field checks.")

    predictions: dict[str, np.ndarray] = {
        "Zero baseline": np.zeros(len(test), dtype=float),
        "Training mean baseline": np.full(len(test), y_train.mean()),
        "Training median baseline": np.full(len(test), np.median(y_train)),
    }

    numeric_preprocessor = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    ridge = make_pipeline(
        ColumnTransformer([("numeric", numeric_preprocessor, FEATURES)]),
        Ridge(alpha=10.0, solver="lsqr"),
    )
    ridge.fit(X_train, y_train)
    predictions["Ridge"] = ridge.predict(X_test)

    # The ensemble models use the same columns and rows as Ridge; median
    # imputation is learned from training rows only.
    imputer = SimpleImputer(strategy="median")
    X_train_numeric = imputer.fit_transform(X_train)
    X_test_numeric = imputer.transform(X_test)

    random_forest = RandomForestRegressor(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=5,
        max_features=0.8,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    random_forest.fit(X_train_numeric, y_train)
    predictions["Random forest"] = random_forest.predict(X_test_numeric)

    gradient_boosting = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
        early_stopping=True,
    )
    gradient_boosting.fit(X_train_numeric, y_train)
    predictions["Histogram gradient boosting"] = gradient_boosting.predict(X_test_numeric)

    rows = []
    for model_name, predicted in predictions.items():
        rows.append(
            {
                "model": model_name,
                **regression_metrics(y_test, predicted),
                "train_rows": len(train),
                "test_rows": len(test),
                "train_start": train["date"].min().date().isoformat(),
                "train_end": train["date"].max().date().isoformat(),
                "test_start": test["date"].min().date().isoformat(),
                "test_end": test["date"].max().date().isoformat(),
                "feature_count": len(FEATURES),
            }
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(REPORT_DIR / "canonical_model_metrics.csv", index=False)

    prediction_frame = test[["train", "date", "station", TARGET]].rename(
        columns={TARGET: "actual_arrival_delay_minutes"}
    ).copy()
    for name, predicted in predictions.items():
        safe_name = name.lower().replace(" ", "_")
        prediction_frame[f"{safe_name}_prediction_minutes"] = predicted
    prediction_frame.to_csv(REPORT_DIR / "canonical_test_predictions.csv", index=False)

    print("Canonical daily-rolling evaluation complete.")
    print(f"Train rows: {len(train):,}; test rows: {len(test):,}")
    print(f"Features: {len(FEATURES)} numeric features; test dates: {TEST_START.date()} to {TEST_END.date()}")
    print(metrics[["model", "mae_minutes", "rmse_minutes", "r2", "median_absolute_error_minutes", "within_15_minutes_pct", "within_30_minutes_pct"]].to_string(index=False))
    print("Wrote reports/canonical_model_metrics.csv")
    print("Wrote reports/canonical_test_predictions.csv")
    print("Wrote reports/canonical_target_diagnostics.csv")


if __name__ == "__main__":
    main()
