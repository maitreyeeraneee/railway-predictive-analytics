"""Leakage-safe v2 feature construction for railway arrival-delay research.

Only scheduled, calendar, static network, and strictly prior station/train
outcomes are emitted as features. Actual-time columns are never loaded.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "Indian-Railway-Network-and-Delays"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
DELAY_PATH = RAW_DIR / "train_routes_delays_Sep2024.csv"
EDGE_PATH = RAW_DIR / "IRN_edges.csv"
CENTRALITY_PATH = REPORT_DIR / "graph_centrality.csv"
DATASET_PATH = PROCESSED_DIR / "railway_features_v2.csv.gz"
GROUPS_PATH = REPORT_DIR / "feature_groups_v2.csv"

TARGET = "arr_delay"
GRAPH_FEATURES = [
    "degree",
    "degree_centrality",
    "weighted_degree",
    "betweenness",
    "closeness",
]


def _add_prior_history(
    frame: pd.DataFrame,
    group_keys: list[str],
    prefix: str,
    windows: tuple[int, ...] = (3, 7),
) -> tuple[pd.DataFrame, list[str]]:
    """Attach shifted group/day statistics; current-date targets never enter."""
    daily = (
        frame.groupby([*group_keys, "date"], sort=True, observed=True)
        .agg(
            mean=(TARGET, "mean"),
            median=(TARGET, "median"),
            std=(TARGET, "std"),
            on_time=(TARGET, lambda values: (values <= 0).mean()),
            observations=(TARGET, "size"),
        )
        .reset_index()
        .sort_values([*group_keys, "date"], kind="mergesort")
        .reset_index(drop=True)
    )
    grouped = daily.groupby(group_keys, sort=False, observed=True)
    generated: list[str] = []

    previous_sources = {
        "mean": "previous_mean",
        "median": "previous_median",
        "std": "previous_std",
        "on_time": "previous_on_time_rate",
        "observations": "previous_observation_count",
    }
    for source, suffix in previous_sources.items():
        # Train/station/date groups are singletons in this source, so their
        # within-day standard deviation is undefined for every observation.
        if source == "std" and not daily["std"].notna().any():
            continue
        name = f"{prefix}_{suffix}"
        daily[name] = grouped[source].shift(1)
        generated.append(name)

    mean_col = f"{prefix}_daily_mean"
    median_col = f"{prefix}_daily_median"
    std_col = f"{prefix}_daily_std"
    on_time_col = f"{prefix}_daily_on_time"
    obs_col = f"{prefix}_daily_observations"

    def grouped_rolling(source: str, window: int, operation: str, min_periods: int) -> pd.Series:
        shifted = daily.groupby(group_keys, sort=False, observed=True)[source].shift(1)
        by_keys = [daily[key] for key in group_keys]
        rolled = getattr(
            shifted.groupby(by_keys, sort=False, observed=True).rolling(
                window, min_periods=min_periods
            ),
            operation,
        )()
        # Rolling groupby returns the group keys and original daily index in a
        # MultiIndex; remove only group levels, then restore row order.
        rolled = rolled.reset_index(level=list(range(len(group_keys))), drop=True)
        return rolled.reindex(daily.index)

    # Statistics roll over previous observed group-days, not calendar gaps.
    for window in windows:
        name = f"{prefix}_rolling_{window}d_mean"
        daily[name] = grouped_rolling("mean", window, "mean", 1)
        generated.append(name)

    rolling_statistics = [
        ("median", "rolling_7d_median", "median", 1),
        ("on_time", "rolling_7d_on_time_rate", "mean", 1),
    ]
    if daily["std"].notna().any():
        rolling_statistics.append(("mean", "rolling_7d_std", "std", 2))
    for source, suffix, operation, min_periods in rolling_statistics:
        name = f"{prefix}_{suffix}"
        daily[name] = grouped_rolling(source, 7, operation, min_periods)
        generated.append(name)

    count_name = f"{prefix}_rolling_7d_observation_count"
    daily[count_name] = grouped_rolling("observations", 7, "sum", 1)
    generated.append(count_name)

    prior_days_name = f"{prefix}_prior_observed_days"
    daily[prior_days_name] = daily.groupby(
        group_keys, sort=False, observed=True
    ).cumcount()
    generated.append(prior_days_name)

    has_history_name = f"has_{prefix}_history"
    daily[has_history_name] = (daily[prior_days_name] > 0).astype("int8")
    generated.append(has_history_name)

    # Give the internal daily statistic names a unique prefix for a safe merge.
    internal = {"mean": mean_col, "median": median_col, "std": std_col,
                "on_time": on_time_col, "observations": obs_col}
    daily = daily.rename(columns=internal)
    keep = [*group_keys, "date", *generated]
    out = frame.merge(daily[keep], on=[*group_keys, "date"], how="left", validate="many_to_one")

    # Counts genuinely equal zero before the first observation; historical
    # statistics remain NaN and are paired with explicit availability flags.
    count_columns = [
        f"{prefix}_previous_observation_count",
        f"{prefix}_rolling_7d_observation_count",
        prior_days_name,
    ]
    out[count_columns] = out[count_columns].fillna(0)
    return out, generated


def _network_features(frame: pd.DataFrame) -> pd.DataFrame:
    edges = pd.read_csv(EDGE_PATH)
    needed = {"from", "to"}
    if needed - set(edges.columns):
        raise ValueError(f"Network edge file is missing {sorted(needed - set(edges.columns))}")
    graph = nx.from_pandas_edgelist(
        edges.dropna(subset=["from", "to"]), source="from", target="to"
    )
    components = sorted(
        (sorted(str(node) for node in component) for component in nx.connected_components(graph)),
        key=lambda members: members[0],
    )
    component_lookup: dict[str, tuple[str, int]] = {}
    for index, members in enumerate(components):
        component_name = f"component_{index:04d}"
        for station in members:
            component_lookup[station] = (component_name, len(members))

    frame["station"] = frame["station"].astype("string")
    component_ids = {station: values[0] for station, values in component_lookup.items()}
    component_sizes = {station: values[1] for station, values in component_lookup.items()}
    frame["network_component_id"] = frame["station"].map(component_ids).astype("string")
    frame["network_component_size"] = frame["station"].map(component_sizes).astype(float)
    frame["network_component_available"] = frame["network_component_id"].notna().astype("int8")

    centrality = pd.read_csv(CENTRALITY_PATH)
    required = {"station", *GRAPH_FEATURES}
    if required - set(centrality.columns):
        raise ValueError(f"Centrality file is missing {sorted(required - set(centrality.columns))}")
    centrality["station"] = centrality["station"].astype("string").str.strip()
    if centrality["station"].duplicated().any():
        raise ValueError("Centrality file must have at most one row per station.")
    for column in GRAPH_FEATURES:
        centrality[column] = pd.to_numeric(centrality[column], errors="coerce")
    frame = frame.merge(
        centrality[["station", *GRAPH_FEATURES]],
        on="station",
        how="left",
        validate="many_to_one",
    )
    frame["network_centrality_available"] = frame["degree"].notna().astype("int8")
    frame["network_weighted_degree_log1p"] = np.log1p(
        frame["weighted_degree"].where(frame["weighted_degree"] >= 0)
    )
    return frame


def build_feature_dataset() -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame]:
    """Build all v2 features and feature-group metadata from repository inputs."""
    print("Loading scheduled service rows and constructing calendar features...", flush=True)
    required_raw = ["train", "date", "station", "sch_arr", TARGET]
    data = pd.read_csv(DELAY_PATH, usecols=required_raw)
    missing = set(required_raw) - set(data.columns)
    if missing:
        raise ValueError(f"Delay data is missing required columns: {sorted(missing)}")

    data["row_id"] = np.arange(len(data), dtype=np.int64)
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data["train"] = data["train"].astype("string").str.strip()
    data["station"] = data["station"].astype("string").str.strip()
    data = data.dropna(subset=["date", "train", "station", TARGET]).copy()
    if data.empty:
        raise ValueError("No valid date, train, station, and target rows were found.")

    scheduled = pd.to_datetime(data["sch_arr"], format="%I:%M %p", errors="coerce")
    hour = scheduled.dt.hour
    minute = scheduled.dt.minute
    minute_of_day = hour * 60 + minute
    dow = data["date"].dt.day_of_week
    dom = data["date"].dt.day
    doy = data["date"].dt.day_of_year

    data["scheduled_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["scheduled_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    data["scheduled_minute_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    data["scheduled_minute_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
    data["day_of_week_sin"] = np.sin(2 * np.pi * dow / 7)
    data["day_of_week_cos"] = np.cos(2 * np.pi * dow / 7)
    data["is_weekend"] = (dow >= 5).astype("int8")
    data["day_of_month_sin"] = np.sin(2 * np.pi * (dom - 1) / 31)
    data["day_of_month_cos"] = np.cos(2 * np.pi * (dom - 1) / 31)
    data["day_of_year_sin"] = np.sin(2 * np.pi * (doy - 1) / 366)
    data["day_of_year_cos"] = np.cos(2 * np.pi * (doy - 1) / 366)
    data["scheduled_time_of_day"] = pd.cut(
        hour,
        bins=[-1, 5, 11, 17, 23],
        labels=["late_night", "morning", "afternoon", "evening"],
    ).astype("string").fillna("unknown")

    data = _network_features(data)
    print("Attached static network centrality and connected-component features.", flush=True)

    data, station_history = _add_prior_history(data, ["station"], "station")
    print("Built shifted station history.", flush=True)
    data, train_history = _add_prior_history(data, ["train"], "train")
    print("Built shifted train history.", flush=True)
    data, train_station_history = _add_prior_history(
        data, ["train", "station"], "train_station"
    )
    print("Built shifted train-station history.", flush=True)

    # Context interactions use only scheduled time, prior delay, and static
    # station properties. Missing history remains missing for model handling.
    data["station_rolling_7d_mean_x_hour_sin"] = (
        data["station_rolling_7d_mean"] * data["scheduled_hour_sin"]
    )
    data["station_rolling_7d_mean_x_hour_cos"] = (
        data["station_rolling_7d_mean"] * data["scheduled_hour_cos"]
    )
    data["train_station_rolling_7d_mean_x_degree_centrality"] = (
        data["train_station_rolling_7d_mean"] * data["degree_centrality"]
    )

    schedule_features = [
        "scheduled_hour_sin", "scheduled_hour_cos",
        "scheduled_minute_sin", "scheduled_minute_cos",
        "day_of_week_sin", "day_of_week_cos", "is_weekend",
        "day_of_month_sin", "day_of_month_cos",
        "day_of_year_sin", "day_of_year_cos", "scheduled_time_of_day",
    ]
    identity_features = ["train", "station"]
    history_features = [
        *station_history,
        *train_history,
        *train_station_history,
    ]
    network_features = [
        *GRAPH_FEATURES,
        "network_component_id",
        "network_component_size",
        "network_component_available",
        "network_centrality_available",
        "network_weighted_degree_log1p",
    ]
    interaction_features = [
        "station_rolling_7d_mean_x_hour_sin",
        "station_rolling_7d_mean_x_hour_cos",
        "train_station_rolling_7d_mean_x_degree_centrality",
    ]
    groups = {
        "schedule_calendar": schedule_features,
        "train_station_identity": identity_features,
        "historical_delays": history_features,
        "railway_network": network_features,
        "interactions": interaction_features,
    }
    all_features = list(dict.fromkeys(feature for values in groups.values() for feature in values))
    forbidden = {"act_arr", "act_dep", "dep_delay", TARGET}
    if forbidden.intersection(all_features):
        raise AssertionError("A target or future-observed field entered the feature groups.")

    dataset_columns = list(dict.fromkeys(["row_id", "train", "station", "date", *all_features, TARGET]))
    dataset = data[dataset_columns].copy()
    dataset = dataset.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    definitions = []
    rationale = {
        "schedule_calendar": "Known timetable and calendar context; time values use cyclical encodings.",
        "train_station_identity": "Train and station identifiers known from the scheduled service.",
        "historical_delays": "Shifted previous observed station, train, and train-station days; missing values remain NaN with availability indicators.",
        "railway_network": "Static graph centrality and component membership from repository network inputs; timestamp provenance is unavailable.",
        "interactions": "Interactions between prior history and scheduled hour or static station centrality.",
    }
    for group_name, columns in groups.items():
        for column in columns:
            definitions.append({
                "feature_group": group_name,
                "feature": column,
                "availability": "scheduled/static" if group_name in {"schedule_calendar", "train_station_identity", "railway_network"} else ("scheduled/static plus strictly prior observed dates" if group_name == "interactions" else "strictly prior observed dates"),
                "rationale": rationale[group_name],
            })
    return dataset, groups, pd.DataFrame(definitions)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    dataset, _, definitions = build_feature_dataset()
    dataset.to_csv(DATASET_PATH, index=False, compression="gzip")
    definitions.to_csv(GROUPS_PATH, index=False)
    print(f"Saved v2 feature dataset: {DATASET_PATH} ({len(dataset):,} rows, {len(dataset.columns) - 5} features)")
    print(f"Saved feature definitions: {GROUPS_PATH} ({len(definitions)} feature rows)")
    print("Target and identity keys are retained for evaluation; actual-time columns are not loaded.")


if __name__ == "__main__":
    main()
