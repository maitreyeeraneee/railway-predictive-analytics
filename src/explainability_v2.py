"""Create final v2 explainability and diagnostic reports from saved artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PREDICTIONS_PATH = REPORTS / "feature_ablation_v2_resumed_predictions.csv.gz"
COEFFICIENTS_PATH = REPORTS / "feature_ablation_v2_resumed_ridge_coefficients.csv"
NETWORK_STATIONS_PATH = REPORTS / "network_v2_station_connectivity.csv"
NETWORK_GROUPS_PATH = REPORTS / "network_v2_delay_by_centrality_group.csv"
CANONICAL_METRICS_PATH = REPORTS / "canonical_model_metrics.csv"
V2_METRICS_PATH = REPORTS / "feature_ablation_v2_resumed_metrics.csv"
RIDGE_COMPARISON_PATH = REPORTS / "ridge_v2_model_comparison.csv"
TREE_COMPARISON_PATH = REPORTS / "tree_v2_model_comparison.csv"
RIDGE_ABLATION_PATH = REPORTS / "feature_ablation_v2_ridge_only_comparison.csv"

OUTPUTS = [
    "explainability_v2_actual_vs_predicted.png",
    "explainability_v2_ridge_coefficients.png",
    "explainability_v2_residual_distribution.png",
    "explainability_v2_model_comparison.png",
    "explainability_v2_network_delay_relationship.png",
    "explainability_v2_performance_summary.csv",
    "explainability_v2_top_ridge_coefficients.csv",
    "explainability_v2_error_by_delay_band.csv",
    "explainability_v2_error_by_centrality_group.csv",
    "explainability_v2_report.md",
]
MODEL_PREDICTIONS = {
    "Ridge complete (alpha 10)": "complete__ridge_prediction_minutes",
    "HGB complete": "complete__hist_gradient_boosting_prediction_minutes",
    "Random forest complete": "complete__random_forest_prediction_minutes",
}


def _metrics_from_saved_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    actual = predictions["actual_arrival_delay_minutes"].to_numpy(dtype=float)
    rows = []
    for model, column in MODEL_PREDICTIONS.items():
        predicted = predictions[column].to_numpy(dtype=float)
        error = actual - predicted
        abs_error = np.abs(error)
        rows.append({
            "model": model,
            "source": "saved v2 complete predictions",
            "mae_minutes": float(abs_error.mean()),
            "rmse_minutes": float(np.sqrt(np.mean(error ** 2))),
            "r2": float(1 - np.sum(error ** 2) / np.sum((actual - actual.mean()) ** 2)),
            "median_absolute_error_minutes": float(np.median(abs_error)),
            "within_15_minutes_pct": float(np.mean(abs_error <= 15) * 100),
            "within_30_minutes_pct": float(np.mean(abs_error <= 30) * 100),
            "test_rows": len(predictions),
        })
    return pd.DataFrame(rows)


def _load_performance_comparison(saved_prediction_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    canonical = pd.read_csv(CANONICAL_METRICS_PATH)
    for _, item in canonical.iterrows():
        rows.append({
            "model": item["model"],
            "configuration": "canonical",
            "source": "canonical saved metrics",
            "mae_minutes": item["mae_minutes"],
            "rmse_minutes": item["rmse_minutes"],
            "r2": item["r2"],
        })

    v2 = pd.read_csv(V2_METRICS_PATH)
    for _, item in v2.iterrows():
        rows.append({
            "model": item["model"],
            "configuration": item["configuration"],
            "source": "existing v2 saved metrics",
            "mae_minutes": item["mae_minutes"],
            "rmse_minutes": item["rmse_minutes"],
            "r2": item["r2"],
        })

    ridge = pd.read_csv(RIDGE_COMPARISON_PATH)
    for _, item in ridge.loc[ridge.source.eq("v2_selected_once_on_test")].iterrows():
        rows.append({
            "model": item["model"],
            "configuration": item["configuration"],
            "source": "saved tuned Ridge test metrics",
            "mae_minutes": item["mae_minutes"],
            "rmse_minutes": item["rmse_minutes"],
            "r2": item["r2"],
        })

    tree = pd.read_csv(TREE_COMPARISON_PATH)
    for _, item in tree.loc[tree.source.eq("v2_tuned_once_on_test")].iterrows():
        rows.append({
            "model": item["model"],
            "configuration": item["configuration"],
            "source": "saved tuned tree test metrics",
            "mae_minutes": item["mae_minutes"],
            "rmse_minutes": item["rmse_minutes"],
            "r2": item["r2"],
        })

    saved_prediction_metrics["configuration"] = "complete"
    return pd.concat([pd.DataFrame(rows), saved_prediction_metrics], ignore_index=True)


def _plot_actual_predicted(predictions: pd.DataFrame) -> None:
    actual = predictions.actual_arrival_delay_minutes.to_numpy(dtype=float)
    upper = float(np.quantile(actual, 0.99))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharex=True, sharey=True)
    for ax, (label, column) in zip(axes, MODEL_PREDICTIONS.items()):
        predicted = predictions[column].to_numpy(dtype=float)
        ax.hexbin(actual, predicted, gridsize=55, bins="log", mincnt=1, cmap="viridis")
        ax.plot([0, upper], [0, upper], linestyle="--", color="#c0392b", linewidth=1.2)
        ax.set_xlim(0, upper)
        ax.set_ylim(0, upper)
        ax.set_title(label)
        ax.set_xlabel("Actual arrival delay (minutes)")
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Predicted arrival delay (minutes)")
    fig.suptitle("Actual vs predicted delays for saved v2 complete-model predictions\n(axes end at actual-delay 99th percentile; metrics use all test rows)", y=1.05)
    fig.tight_layout()
    fig.savefig(REPORTS / OUTPUTS[0], dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_ridge_coefficients(coefficients: pd.DataFrame) -> pd.DataFrame:
    coefficients = coefficients.sort_values("absolute_coefficient", ascending=False).copy()
    coefficients.to_csv(REPORTS / "explainability_v2_top_ridge_coefficients.csv", index=False)
    categorical = coefficients.loc[
        coefficients.source_feature.isin(["train", "station", "scheduled_time_of_day", "network_component_id"])
    ].head(12).copy()
    numeric = coefficients.loc[
        ~coefficients.source_feature.isin(["train", "station", "scheduled_time_of_day", "network_component_id"])
    ].drop_duplicates("source_feature").head(12).copy()
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    for ax, subset, title in [
        (axes[0], categorical, "Largest one-hot category coefficients"),
        (axes[1], numeric, "Largest numeric-feature coefficients"),
    ]:
        subset = subset.sort_values("coefficient")
        labels = subset.encoded_feature.str.replace("categorical__", "", regex=False).str.replace("numeric__", "", regex=False)
        colors = ["#2878b5" if value >= 0 else "#d1495b" for value in subset.coefficient]
        ax.barh(labels, subset.coefficient, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Ridge coefficient")
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Saved complete Ridge coefficients (alpha 10)", y=1.02)
    fig.tight_layout()
    fig.savefig(REPORTS / OUTPUTS[1], dpi=180, bbox_inches="tight")
    plt.close(fig)
    return coefficients


def _error_tables(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    actual = predictions.actual_arrival_delay_minutes
    bands = [-np.inf, 0, 15, 30, 60, 180, 720, np.inf]
    labels = ["on_time_or_zero", "1_to_15", "16_to_30", "31_to_60", "61_to_180", "181_to_720", "over_720"]
    work = predictions.copy()
    work["actual_delay_band"] = pd.cut(actual, bins=bands, labels=labels, include_lowest=True)
    band_rows = []
    all_errors = {}
    for model, column in MODEL_PREDICTIONS.items():
        error = work["actual_arrival_delay_minutes"] - work[column]
        work[f"{model}_absolute_error"] = error.abs()
        work[f"{model}_signed_error"] = error
        all_errors[model] = error
        for band, subset in work.groupby("actual_delay_band", observed=True):
            abs_error = subset[f"{model}_absolute_error"]
            signed_error = subset[f"{model}_signed_error"]
            band_rows.append({
                "model": model,
                "actual_delay_band": str(band),
                "row_count": len(subset),
                "mae_minutes": float(abs_error.mean()),
                "median_absolute_error_minutes": float(abs_error.median()),
                "mean_signed_error_actual_minus_predicted": float(signed_error.mean()),
                "within_15_minutes_pct": float((abs_error <= 15).mean() * 100),
                "within_30_minutes_pct": float((abs_error <= 30).mean() * 100),
            })
    band_table = pd.DataFrame(band_rows)
    band_table.to_csv(REPORTS / "explainability_v2_error_by_delay_band.csv", index=False)

    stations = pd.read_csv(NETWORK_STATIONS_PATH)
    stations = stations.sort_values("station", kind="mergesort").copy()
    valid = stations.loc[stations.degree_centrality.notna()].copy()
    valid["centrality_quartile"] = pd.qcut(
        valid.degree_centrality.rank(method="first"), q=4,
        labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"],
    )
    group_map = valid[["station", "centrality_quartile"]]
    work = work.merge(group_map, on="station", how="left", validate="many_to_one")
    work["centrality_quartile"] = work.centrality_quartile.astype("string").fillna("unavailable")
    centrality_rows = []
    for model in MODEL_PREDICTIONS:
        for group, subset in work.groupby("centrality_quartile", sort=False):
            abs_error = subset[f"{model}_absolute_error"]
            centrality_rows.append({
                "model": model,
                "degree_centrality_group": str(group),
                "row_count": len(subset),
                "mean_absolute_error_minutes": float(abs_error.mean()),
                "median_absolute_error_minutes": float(abs_error.median()),
                "within_15_minutes_pct": float((abs_error <= 15).mean() * 100),
                "within_30_minutes_pct": float((abs_error <= 30).mean() * 100),
            })
    centrality_table = pd.DataFrame(centrality_rows)
    centrality_table.to_csv(REPORTS / "explainability_v2_error_by_centrality_group.csv", index=False)
    return band_table, centrality_table


def _plot_residuals(predictions: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label, column in MODEL_PREDICTIONS.items():
        residual = predictions.actual_arrival_delay_minutes - predictions[column]
        low, high = residual.quantile([0.01, 0.99])
        axes[0].hist(residual.clip(low, high), bins=100, density=True, histtype="step", linewidth=1.7, label=label)
        sorted_errors = np.sort(np.abs(residual.to_numpy()))
        y = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
        axes[1].plot(sorted_errors, y, label=label, linewidth=1.7)
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Residual: actual minus predicted (minutes; clipped to 1st–99th percentiles)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Residual distribution")
    axes[0].grid(alpha=0.2)
    axes[1].axvline(15, color="#777777", linestyle="--", linewidth=1)
    axes[1].axvline(30, color="#333333", linestyle=":", linewidth=1)
    axes[1].set_xlim(left=0, right=float(np.quantile(np.abs(predictions.actual_arrival_delay_minutes - predictions[MODEL_PREDICTIONS["Random forest complete"]]), 0.99)))
    axes[1].set_xlabel("Absolute error (minutes; x-axis to 99th percentile)")
    axes[1].set_ylabel("Cumulative share of test rows")
    axes[1].set_title("Absolute-error cumulative distribution")
    axes[1].grid(alpha=0.2)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / OUTPUTS[2], dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_performance(performance: pd.DataFrame) -> None:
    plot_data = performance.drop_duplicates(
        subset=["model", "configuration", "source"], keep="last"
    ).sort_values("mae_minutes", ascending=True).copy()
    labels = (plot_data.model + " · " + plot_data.source.str.replace(" saved metrics", "", regex=False)).tolist()
    y = np.arange(len(plot_data))
    fig, axes = plt.subplots(1, 2, figsize=(16, max(6, len(plot_data) * 0.38)))
    axes[0].barh(y, plot_data.mae_minutes, color="#2878b5")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("MAE (minutes)")
    axes[0].set_title("Lower is better")
    axes[0].grid(axis="x", alpha=0.2)
    axes[1].barh(y, plot_data.r2, color="#53a548")
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("R²")
    axes[1].set_title("Higher is better")
    axes[1].grid(axis="x", alpha=0.2)
    fig.suptitle("Saved canonical and v2 test-set model comparisons", y=1.01)
    fig.tight_layout()
    fig.savefig(REPORTS / OUTPUTS[3], dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_network(stations: pd.DataFrame) -> tuple[float, int]:
    valid = stations.dropna(subset=["weighted_degree_graph_all_components", "mean_arrival_delay"]).copy()
    x = np.log1p(valid.weighted_degree_graph_all_components.clip(lower=0))
    y = valid.mean_arrival_delay
    rho = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
    fig, ax = plt.subplots(figsize=(9, 6))
    sizes = 8 + 35 * np.sqrt(valid.observation_count / valid.observation_count.max())
    ax.scatter(x, y, s=sizes, alpha=0.32, color="#574b90", edgecolors="none")
    rank_bins = pd.qcut(x.rank(method="first"), q=10, labels=False, duplicates="drop")
    trend = pd.DataFrame({"x": x, "y": y, "bin": rank_bins}).groupby("bin", observed=True).agg(
        x=("x", "median"), y=("y", "median")
    )
    ax.plot(trend.x, trend.y, color="#e07a32", marker="o", linewidth=2, label="Weighted-degree decile medians")
    ax.set_ylim(0, float(y.quantile(0.99)))
    ax.set_xlabel("log(1 + station weighted degree)")
    ax.set_ylabel("Mean observed arrival delay (minutes)")
    ax.set_title(f"Network connectivity and station delay (Spearman ρ={rho:.3f})")
    ax.text(0.02, 0.98, f"{len(valid):,} stations; point size scales with observation count; y capped at p99", transform=ax.transAxes, va="top")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(REPORTS / OUTPUTS[4], dpi=180, bbox_inches="tight")
    plt.close(fig)
    return rho, len(valid)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    collisions = [name for name in OUTPUTS if (REPORTS / name).exists()]
    if collisions:
        raise FileExistsError(f"Refusing to overwrite existing explainability outputs: {collisions}")
    required = [
        PREDICTIONS_PATH, COEFFICIENTS_PATH, NETWORK_STATIONS_PATH,
        CANONICAL_METRICS_PATH, V2_METRICS_PATH, RIDGE_COMPARISON_PATH,
        TREE_COMPARISON_PATH, RIDGE_ABLATION_PATH,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required saved artifacts are missing: {missing}")

    predictions = pd.read_csv(PREDICTIONS_PATH, compression="gzip")
    actual = predictions.actual_arrival_delay_minutes
    if len(predictions) != 300_392 or predictions.station.isna().any():
        raise ValueError("Saved v2 predictions do not match the expected complete test rows.")
    saved_metrics = _metrics_from_saved_predictions(predictions)
    saved_metrics.to_csv(REPORTS / "explainability_v2_performance_summary.csv", index=False)

    _plot_actual_predicted(predictions)
    coefficients = pd.read_csv(COEFFICIENTS_PATH)
    coefficients = _plot_ridge_coefficients(coefficients)
    band_errors, centrality_errors = _error_tables(predictions)
    _plot_residuals(predictions)

    performance = _load_performance_comparison(saved_metrics)
    performance.to_csv(REPORTS / "explainability_v2_model_comparison.csv", index=False)
    _plot_performance(performance)
    network_stations = pd.read_csv(NETWORK_STATIONS_PATH)
    network_rho, network_stations_count = _plot_network(network_stations)

    worst_bands = band_errors.groupby("actual_delay_band").mae_minutes.mean().sort_values(ascending=False)
    worst_band = str(worst_bands.index[0])
    group_error = centrality_errors.groupby("degree_centrality_group").mean_absolute_error_minutes.mean().sort_values(ascending=False)
    worst_centrality = str(group_error.index[0])
    full_v2 = pd.read_csv(V2_METRICS_PATH)
    v2_ridge = full_v2.loc[full_v2.model.eq("Ridge")].iloc[0]
    v2_hgb = full_v2.loc[full_v2.model.eq("Histogram gradient boosting")].iloc[0]
    v2_rf = full_v2.loc[full_v2.model.eq("Random forest")].iloc[0]
    ridge_ablation = pd.read_csv(RIDGE_ABLATION_PATH).set_index("configuration")
    history_only_mae = float(ridge_ablation.loc["historical_only", "mae_minutes"])
    network_only_mae = float(ridge_ablation.loc["network_only", "mae_minutes"])
    complete_without_interactions_mae = float(ridge_ablation.loc["complete_without_interactions", "mae_minutes"])
    combined_nonnetwork_mae = float(ridge_ablation.loc["combined_non_network", "mae_minutes"])
    network_delta = complete_without_interactions_mae - combined_nonnetwork_mae

    top_numeric = coefficients.loc[
        ~coefficients.source_feature.isin(["train", "station", "scheduled_time_of_day", "network_component_id"])
    ].drop_duplicates("source_feature").head(5)
    top_numeric_text = ", ".join(
        f"{row.source_feature} ({row.coefficient:+.2f})" for row in top_numeric.itertuples()
    )
    report = [
        "# V2 model explainability and error analysis",
        "",
        "## Data and methods",
        "",
        f"Diagnostics use the saved v2 complete-model predictions for {len(predictions):,} test rows dated September 24–30. No models were retrained. Ridge influence is summarized from saved complete Ridge coefficients (alpha 10). The tree-model outputs were not saved as fitted estimators, so SHAP/permutation importance for those models is unavailable without retraining; their saved predictions and metrics are reused instead.",
        "",
        "## Feature influence",
        "",
        f"The largest saved Ridge coefficients are mostly train-identity one-hot terms. Among numeric features, the largest saved coefficients include {top_numeric_text}. These are signed Ridge coefficients, not causal effects or a comparable global importance scale: numeric features were standardized while one-hot indicators were not, and rare identity levels can receive large coefficients. The feature-group ablation is a separate predictive check: historical-only MAE was {history_only_mae:.3f}, network-only MAE {network_only_mae:.3f}, and complete-without-interactions MAE {complete_without_interactions_mae:.3f} minutes.",
        "",
        "## Prediction errors",
        "",
        f"On the saved complete predictions, Ridge MAE/RMSE/R² were {v2_ridge.mae_minutes:.3f}/{v2_ridge.rmse_minutes:.3f}/{v2_ridge.r2:.3f}; HGB {v2_hgb.mae_minutes:.3f}/{v2_hgb.rmse_minutes:.3f}/{v2_hgb.r2:.3f}; Random Forest {v2_rf.mae_minutes:.3f}/{v2_rf.rmse_minutes:.3f}/{v2_rf.r2:.3f}. Error-band summaries show the largest average absolute error in the `{worst_band}` actual-delay band. Delays with the largest magnitudes are the hardest to predict; the report retains all observations and uses percentile caps only for readable plots.",
        f"By degree-centrality quartile, `{worst_centrality}` has the largest average absolute error in the saved predictions. See the detailed error tables for each model, counts, bias, and threshold-hit rates.",
        "",
        "## Network relationship and performance context",
        "",
        f"The saved station analysis gives Spearman ρ={network_rho:.3f} between weighted degree and mean station delay across {network_stations_count:,} stations. This association is confounded by traffic volume and does not imply network position causes delay. Existing Ridge ablations show adding network features without interactions changed MAE by {network_delta:+.3f} minutes versus combined non-network features; network-only features performed worse than the median baseline.",
        "The model-comparison chart combines saved canonical, v2 complete, and tuned test metrics. Training samples and feature schemas differ across sources, so it is descriptive rather than a controlled ranking. Tuned Ridge/tree models have saved metrics but no saved detailed predictions; actual-vs-predicted and residual plots therefore use the untuned saved v2 complete predictions.",
        "",
        "## Limitations",
        "",
        "The test period is one week from a single month. The target source definition, extreme delay semantics, previous-day label availability, and effective date of the network snapshot remain unresolved. Coefficient magnitudes do not provide tree-model explanations. Saved tree predictions do not enable feature permutation without access to their fitted estimators. Correlations and centrality-group error differences are exploratory and may reflect train/station mix and observation volume.",
    ]
    (REPORTS / OUTPUTS[9]).write_text("\n".join(report) + "\n", encoding="utf-8")
    print("V2 explainability reports complete.")
    print(saved_metrics[["model", "mae_minutes", "rmse_minutes", "r2"]].to_string(index=False))
    print(f"Largest error band by MAE: {worst_band}; largest centrality-group error: {worst_centrality}.")
    print("Created files:")
    for name in OUTPUTS:
        print(f"- reports/{name}")


if __name__ == "__main__":
    main()
