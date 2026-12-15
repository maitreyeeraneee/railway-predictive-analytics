"""Analyze existing railway graph structure and its association with delays.

This module reuses the saved graph centralities, edge list, and v2 feature
dataset. It does not regenerate centrality features or rebuild the ML dataset.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "Indian-Railway-Network-and-Delays"
REPORT_DIR = ROOT / "reports"
EDGE_PATH = RAW_DIR / "IRN_edges.csv"
CENTRALITY_PATH = REPORT_DIR / "graph_centrality.csv"
V2_DATASET_PATH = ROOT / "data" / "processed" / "railway_features_v2.csv.gz"

OUTPUTS = [
    "network_v2_station_connectivity.csv",
    "network_v2_component_summary.csv",
    "network_v2_top_stations.csv",
    "network_v2_centrality_delay_correlations.csv",
    "network_v2_delay_by_centrality_group.csv",
    "network_v2_centrality_delay_scatter.png",
    "network_v2_centrality_group_patterns.png",
    "network_v2_prediction_ablation_context.csv",
    "network_v2_analysis.md",
]
CENTRALITY_COLUMNS = [
    "degree", "degree_centrality", "weighted_degree", "betweenness", "closeness"
]


def _component_table(graph: nx.Graph) -> tuple[pd.DataFrame, pd.DataFrame]:
    components = [sorted(map(str, nodes)) for nodes in nx.connected_components(graph)]
    # Match v2 component IDs: alphabetical ordering by the smallest station.
    components.sort(key=lambda nodes: nodes[0])
    membership = {}
    summaries = []
    for index, stations in enumerate(components):
        component_id = f"component_{index:04d}"
        for station in stations:
            membership[station] = component_id
        subgraph = graph.subgraph(stations)
        summaries.append({
            "component_id": component_id,
            "station_count": len(stations),
            "edge_count": subgraph.number_of_edges(),
            "is_largest_component": False,
        })
    summary = pd.DataFrame(summaries).sort_values(
        "station_count", ascending=False, kind="mergesort"
    ).reset_index(drop=True)
    if not summary.empty:
        summary.loc[0, "is_largest_component"] = True
    membership_df = pd.DataFrame(
        [(station, component_id) for station, component_id in membership.items()],
        columns=["station", "network_component_id"],
    )
    return membership_df, summary


def _quartile_labels(values: pd.Series) -> pd.Series:
    ranked = values.rank(method="first")
    codes = pd.qcut(ranked, q=4, labels=False, duplicates="drop")
    names = {0: "Q1 lowest", 1: "Q2", 2: "Q3", 3: "Q4 highest"}
    return codes.map(names)


def _centrality_correlations(stations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    centrality_measures = [
        "degree", "weighted_degree", "betweenness", "closeness", "degree_centrality"
    ]
    outcomes = ["mean_arrival_delay", "median_arrival_delay", "on_time_rate", "observation_count"]
    for centrality in centrality_measures:
        for outcome in outcomes:
            valid = stations[[centrality, outcome]].dropna()
            if len(valid) < 3 or valid[centrality].nunique() < 2 or valid[outcome].nunique() < 2:
                rho, p_value = np.nan, np.nan
            else:
                result = spearmanr(valid[centrality], valid[outcome])
                rho, p_value = float(result.statistic), float(result.pvalue)
            rows.append({
                "centrality_measure": centrality,
                "delay_or_coverage_outcome": outcome,
                "spearman_rho_station_level": rho,
                "p_value_exploratory": p_value,
                "stations_used": len(valid),
            })
    return pd.DataFrame(rows)


def _delay_group_summary(events: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for centrality in ("degree_centrality", "betweenness"):
        usable = stations.loc[stations[centrality].notna()].copy()
        usable["quartile"] = _quartile_labels(usable[centrality])
        for quartile in ("Q1 lowest", "Q2", "Q3", "Q4 highest"):
            selected = usable.loc[usable.quartile.eq(quartile)]
            if selected.empty:
                continue
            selected_stations = set(selected.station)
            values = events.loc[events.station.isin(selected_stations), "arr_delay"]
            rows.append({
                "centrality_measure": centrality,
                "quartile": quartile,
                "station_count": len(selected),
                "observation_count": len(values),
                "centrality_min": float(selected[centrality].min()),
                "centrality_median": float(selected[centrality].median()),
                "centrality_max": float(selected[centrality].max()),
                "station_equal_weighted_mean_delay": float(selected.mean_arrival_delay.mean()),
                "station_equal_weighted_median_station_delay": float(selected.mean_arrival_delay.median()),
                "observation_weighted_mean_delay": float(values.mean()),
                "observation_weighted_median_delay": float(values.median()),
                "observation_weighted_p90_delay": float(values.quantile(0.90)),
                "observation_weighted_on_time_rate": float((values <= 0).mean()),
            })
    return pd.DataFrame(rows)


def _make_plots(stations: pd.DataFrame, grouped: pd.DataFrame) -> None:
    valid = stations.dropna(subset=["betweenness", "mean_arrival_delay"]).copy()
    x = np.log1p(valid["betweenness"].clip(lower=0))
    y = valid["mean_arrival_delay"]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(x, y, s=13, alpha=0.28, color="#286090", edgecolors="none")
    bins = pd.qcut(x.rank(method="first"), q=10, labels=False, duplicates="drop")
    trend = pd.DataFrame({"x": x, "y": y, "bin": bins}).groupby("bin", observed=True).agg(
        x=("x", "median"), y=("y", "median")
    )
    ax.plot(trend.x, trend.y, color="#d1495b", marker="o", linewidth=2, label="Station-level decile medians")
    rho = spearmanr(valid["betweenness"], valid["mean_arrival_delay"])
    upper = float(y.quantile(0.99))
    ax.set_ylim(bottom=min(0, float(y.min())), top=upper)
    ax.set_xlabel("log(1 + weighted betweenness centrality)")
    ax.set_ylabel("Mean observed arrival delay per station (minutes)")
    ax.set_title(f"Station centrality and mean arrival delay (Spearman ρ={rho.statistic:.3f})")
    ax.text(0.02, 0.98, f"n={len(valid):,} stations; y-axis capped at 99th percentile", transform=ax.transAxes, va="top")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "network_v2_centrality_delay_scatter.png", dpi=180)
    plt.close(fig)

    measures = ["degree_centrality", "betweenness"]
    metrics = [
        ("observation_weighted_mean_delay", "Mean delay (minutes)"),
        ("observation_weighted_median_delay", "Median delay (minutes)"),
        ("observation_weighted_on_time_rate", "On-time rate"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    order = ["Q1 lowest", "Q2", "Q3", "Q4 highest"]
    for ax, (metric, ylabel) in zip(axes, metrics):
        for centrality, label, color in [
            ("degree_centrality", "Degree centrality", "#2878b5"),
            ("betweenness", "Betweenness", "#d1495b"),
        ]:
            sub = grouped.loc[grouped.centrality_measure.eq(centrality)].set_index("quartile").reindex(order)
            ax.plot(order, sub[metric], marker="o", linewidth=2, label=label, color=color)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Station centrality quartile")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    axes[0].set_title("Average")
    axes[1].set_title("Median")
    axes[2].set_title("On-time share")
    fig.suptitle("Arrival-delay patterns across station centrality groups", y=1.03)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "network_v2_centrality_group_patterns.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _prediction_value_addition() -> tuple[pd.DataFrame, float | None]:
    path = REPORT_DIR / "feature_ablation_v2_ridge_only_comparison.csv"
    if not path.exists():
        return pd.DataFrame(), None
    ablation = pd.read_csv(path).set_index("configuration")
    if not {"combined_non_network", "complete_without_interactions"}.issubset(ablation.index):
        return pd.DataFrame(), None
    non_network = ablation.loc["combined_non_network"]
    with_network = ablation.loc["complete_without_interactions"]
    delta = float(with_network.mae_minutes - non_network.mae_minutes)
    summary = pd.DataFrame([
        {"comparison": "Ridge complete_without_interactions minus combined_non_network", "mae_minutes": with_network.mae_minutes, "rmse_minutes": with_network.rmse_minutes, "r2": with_network.r2},
        {"comparison": "Ridge combined_non_network", "mae_minutes": non_network.mae_minutes, "rmse_minutes": non_network.rmse_minutes, "r2": non_network.r2},
    ])
    return summary, delta


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    collisions = [name for name in OUTPUTS if (REPORT_DIR / name).exists()]
    if collisions:
        raise FileExistsError(f"Refusing to overwrite existing network-v2 outputs: {collisions}")
    for path in (EDGE_PATH, CENTRALITY_PATH, V2_DATASET_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required existing input is missing: {path}")

    edges = pd.read_csv(EDGE_PATH)
    if not {"from", "to"}.issubset(edges.columns):
        raise ValueError("Edge input must contain 'from' and 'to' columns.")
    for column in ("distance", "ntrains"):
        if column in edges.columns:
            edges[column] = pd.to_numeric(edges[column], errors="coerce")
    graph = nx.from_pandas_edgelist(
        edges.dropna(subset=["from", "to"]),
        source="from",
        target="to",
        edge_attr=[column for column in ("distance", "ntrains") if column in edges.columns],
    )
    membership, component_summary = _component_table(graph)

    degree = dict(graph.degree())
    weighted_degree = dict(graph.degree(weight="ntrains"))
    degree_centrality = nx.degree_centrality(graph)
    graph_nodes = pd.DataFrame({
        "station": list(graph.nodes()),
        "degree_graph_all_components": [degree[node] for node in graph.nodes()],
        "weighted_degree_graph_all_components": [weighted_degree[node] for node in graph.nodes()],
        "degree_centrality_all_components": [degree_centrality[node] for node in graph.nodes()],
    })
    graph_nodes["station"] = graph_nodes.station.astype(str).str.strip()
    graph_nodes = graph_nodes.merge(membership, on="station", validate="one_to_one")

    centrality = pd.read_csv(CENTRALITY_PATH)
    expected = {"station", *CENTRALITY_COLUMNS}
    if expected - set(centrality.columns):
        raise ValueError(f"Existing centrality file is missing {sorted(expected - set(centrality.columns))}")
    centrality["station"] = centrality.station.astype(str).str.strip()
    if centrality.station.duplicated().any():
        raise ValueError("Existing centrality file contains duplicate station rows.")
    for column in CENTRALITY_COLUMNS:
        centrality[column] = pd.to_numeric(centrality[column], errors="coerce")
    graph_nodes = graph_nodes.merge(
        centrality[["station", *CENTRALITY_COLUMNS]], on="station", how="left", validate="one_to_one"
    )
    graph_nodes["has_saved_centrality"] = graph_nodes["degree"].notna().astype("int8")

    events = pd.read_csv(
        V2_DATASET_PATH,
        compression="gzip",
        usecols=["station", "arr_delay"],
    )
    events["station"] = events.station.astype(str).str.strip()
    events["arr_delay"] = pd.to_numeric(events.arr_delay, errors="coerce")
    events = events.dropna(subset=["station", "arr_delay"])
    delay_summary = events.groupby("station", sort=False).agg(
        observation_count=("arr_delay", "size"),
        mean_arrival_delay=("arr_delay", "mean"),
        median_arrival_delay=("arr_delay", "median"),
        delay_std=("arr_delay", "std"),
        on_time_rate=("arr_delay", lambda values: (values <= 0).mean()),
    ).reset_index()
    stations = delay_summary.merge(graph_nodes, on="station", how="left", validate="one_to_one")
    stations["in_edge_graph"] = stations["network_component_id"].notna().astype("int8")
    stations["has_saved_centrality"] = stations["has_saved_centrality"].fillna(0).astype("int8")
    stations.to_csv(REPORT_DIR / "network_v2_station_connectivity.csv", index=False)
    component_summary.to_csv(REPORT_DIR / "network_v2_component_summary.csv", index=False)

    # Top-k lists are separate rows by measure. Betweenness/closeness are only
    # ranked where the existing centrality artifact supplied values.
    ranking_specs = [
        ("degree_graph_all_components", "Most connected by graph degree", graph_nodes),
        ("weighted_degree_graph_all_components", "Most connected by weighted degree", graph_nodes),
        ("betweenness", "Most central by saved betweenness", graph_nodes),
        ("closeness", "Most central by saved closeness", graph_nodes),
    ]
    top_rows = []
    for measure, label, source in ranking_specs:
        selected = source.dropna(subset=[measure]).nlargest(20, measure)
        for rank, (_, row) in enumerate(selected.iterrows(), start=1):
            top_rows.append({
                "ranking_measure": label,
                "rank": rank,
                "station": row.station,
                "value": float(row[measure]),
                "network_component_id": row.network_component_id,
                "degree": row.get("degree", np.nan),
                "weighted_degree": row.get("weighted_degree", np.nan),
                "betweenness": row.get("betweenness", np.nan),
                "closeness": row.get("closeness", np.nan),
            })
    top_stations = pd.DataFrame(top_rows)
    top_stations.to_csv(REPORT_DIR / "network_v2_top_stations.csv", index=False)

    correlations = _centrality_correlations(stations)
    correlations.to_csv(REPORT_DIR / "network_v2_centrality_delay_correlations.csv", index=False)
    grouped = _delay_group_summary(events, stations)
    grouped.to_csv(REPORT_DIR / "network_v2_delay_by_centrality_group.csv", index=False)
    _make_plots(stations, grouped)

    predictive_summary, network_delta = _prediction_value_addition()
    if not predictive_summary.empty:
        predictive_summary.to_csv(REPORT_DIR / "network_v2_prediction_ablation_context.csv", index=False)

    components = nx.number_connected_components(graph)
    largest = component_summary.iloc[0]
    centrality_coverage = int(graph_nodes.has_saved_centrality.sum())
    corr_lookup = correlations.set_index(["centrality_measure", "delay_or_coverage_outcome"])
    rho_betweenness = corr_lookup.loc[("betweenness", "mean_arrival_delay"), "spearman_rho_station_level"]
    rho_degree = corr_lookup.loc[("degree_centrality", "mean_arrival_delay"), "spearman_rho_station_level"]
    most_degree = top_stations.loc[top_stations.ranking_measure.eq("Most connected by graph degree")].iloc[0]
    most_weighted = top_stations.loc[top_stations.ranking_measure.eq("Most connected by weighted degree")].iloc[0]
    most_between = top_stations.loc[top_stations.ranking_measure.eq("Most central by saved betweenness")].iloc[0]
    most_close = top_stations.loc[top_stations.ranking_measure.eq("Most central by saved closeness")].iloc[0]

    report_lines = [
        "# Railway network structure and arrival-delay analysis",
        "",
        "## Graph overview",
        "",
        f"The existing edge list produces **{graph.number_of_nodes():,} stations**, **{graph.number_of_edges():,} undirected connections**, and **{components} connected component(s)**. The largest component contains {int(largest.station_count):,} stations and {int(largest.edge_count):,} edges. Station connectivity and weighted degree were computed from the existing edge list; betweenness and closeness were reused from `reports/graph_centrality.csv`.",
        f"Saved centrality covers {centrality_coverage:,} of {len(graph_nodes):,} graph nodes. The existing graph script calculates betweenness/closeness on the largest component's positive-distance subgraph and sampled betweenness with k=500, seed 42. Missing centralities are left missing, not interpreted as zero.",
        "",
        "## Top stations",
        "",
        f"Highest graph degree: **{most_degree.station}** ({most_degree.value:.0f}). Highest weighted degree: **{most_weighted.station}** ({most_weighted.value:.2f}). Highest saved betweenness: **{most_between.station}** ({most_between.value:.6g}). Highest saved closeness: **{most_close.station}** ({most_close.value:.6g}). See the top-20 CSV for each measure.",
        "",
        "## Centrality and delay association",
        "",
        f"At the station level, Spearman correlation between mean observed delay and betweenness is {rho_betweenness:.4f}; for degree centrality it is {rho_degree:.4f}. Correlations are descriptive, use stations with saved centrality only, and do not establish that network position causes delay.",
        "Delay quartiles use equal-count station groups by degree centrality and betweenness. The group CSV reports both station-equal and observation-weighted delay summaries, on-time rate, and row counts. The figures show station mean delays (scatter y-axis capped at its 99th percentile for readability) and group-level means, medians, and on-time rates.",
        "",
        "## Do network features help prediction?",
        "",
    ]
    if network_delta is not None:
        report_lines.append(
            f"The existing Ridge ablation reports MAE {predictive_summary.iloc[1].mae_minutes:.4f} for combined non-network features and {predictive_summary.iloc[0].mae_minutes:.4f} after adding network features without interactions (ΔMAE {network_delta:+.4f} minutes; negative favors the network addition). Network-only MAE was {pd.read_csv(REPORT_DIR / 'feature_ablation_v2_ridge_only_comparison.csv').set_index('configuration').loc['network_only','mae_minutes']:.4f}, worse than the training-median baseline. This suggests a modest marginal benefit only in combination in this one-month Ridge holdout; network features alone are not predictive enough."
        )
    else:
        report_lines.append("No saved v2 feature-ablation comparison was available, so predictive value is not assessed here.")
    report_lines.extend([
        "",
        "## Limitations",
        "",
        "The data covers one month and arrival-delay labels have unresolved source semantics and extreme values. Correlations can be influenced by traffic volume, route/service mix, and the large delay tail. Centralities are static and the edge/centrality files have no effective-date provenance. The existing centrality file covers the largest component rather than all graph nodes; comparisons exclude stations without those centrality values. Quartile summaries are exploratory, not causal or out-of-time validation.",
        "",
        "Outputs were created from existing graph and v2 feature files. The feature pipeline and existing reports were not rewritten.",
    ])
    (REPORT_DIR / "network_v2_analysis.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("Network v2 analysis complete.")
    print(f"Graph: {graph.number_of_nodes():,} nodes, {graph.number_of_edges():,} edges, {components} components; largest={int(largest.station_count):,} nodes.")
    print(f"Top degree={most_degree.station}; weighted degree={most_weighted.station}; betweenness={most_between.station}; closeness={most_close.station}.")
    print(f"Spearman mean-delay rho: betweenness={rho_betweenness:.4f}; degree centrality={rho_degree:.4f}.")
    print("Outputs:")
    for name in OUTPUTS:
        print(f"- reports/{name}")


if __name__ == "__main__":
    main()
