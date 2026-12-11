
import pandas as pd
import networkx as nx
from pathlib import Path

# --------------------------------------------------
# 1. PATHS AND DATA LOADING
# --------------------------------------------------

BASE = Path("data/raw/Indian-Railway-Network-and-Delays")
OUTPUT = Path("reports")
OUTPUT.mkdir(exist_ok=True)

edges = pd.read_csv(BASE / "IRN_edges.csv")

print("\n--- DISTANCE VALIDATION ---")

print("Minimum distance:", edges["distance"].min())
print("Maximum distance:", edges["distance"].max())
print("Negative distances:", (edges["distance"] < 0).sum())
print("Zero distances:", (edges["distance"] == 0).sum())

print("\nInvalid distance records:")
print(edges[edges["distance"] <= 0].to_string(index=False))


# --------------------------------------------------
# 2. BUILD ORIGINAL NETWORK
# --------------------------------------------------

G = nx.from_pandas_edgelist(
    edges,
    source="from",
    target="to",
    edge_attr=["distance", "ntrains"]
)

print("\n--- NETWORK OVERVIEW ---")

print("Stations:", G.number_of_nodes())
print("Connections:", G.number_of_edges())
print("Components:", nx.number_connected_components(G))

components = sorted(
    nx.connected_components(G),
    key=len,
    reverse=True
)

largest_nodes = components[0]
H = G.subgraph(largest_nodes).copy()

print("Largest component:", H.number_of_nodes())


# --------------------------------------------------
# 3. DEGREE AND WEIGHTED CONNECTIVITY
# --------------------------------------------------

degree = dict(H.degree())

degree_centrality = nx.degree_centrality(H)

weighted_degree = dict(
    H.degree(weight="ntrains")
)


# --------------------------------------------------
# 4. DISTANCE DATA VALIDATION
# --------------------------------------------------

valid_edges = edges[edges["distance"] > 0].copy()

print("\n--- DISTANCE WEIGHT HANDLING ---")
print("Original edges:", len(edges))
print("Valid positive-distance edges:", len(valid_edges))
print("Excluded edges:", len(edges) - len(valid_edges))

G_distance = nx.from_pandas_edgelist(
    valid_edges,
    source="from",
    target="to",
    edge_attr=["distance", "ntrains"]
)

H_distance = G_distance.subgraph(largest_nodes).copy()

print("Distance graph nodes:", H_distance.number_of_nodes())
print("Distance graph edges:", H_distance.number_of_edges())


# --------------------------------------------------
# 5. BETWEENNESS CENTRALITY
# --------------------------------------------------

print("\nCalculating betweenness centrality...")

betweenness = nx.betweenness_centrality(
    H_distance,
    k=500,
    weight="distance",
    seed=42
)


# --------------------------------------------------
# 6. CLOSENESS CENTRALITY
# --------------------------------------------------

print("Calculating closeness centrality...")

closeness = nx.closeness_centrality(
    H_distance,
    distance="distance"
)


# --------------------------------------------------
# 7. COMBINE GRAPH FEATURES
# --------------------------------------------------

results = pd.DataFrame({
    "station": list(H.nodes()),
    "degree": [degree[n] for n in H.nodes()],
    "degree_centrality": [
        degree_centrality[n] for n in H.nodes()
    ],
    "weighted_degree": [
        weighted_degree[n] for n in H.nodes()
    ],
    "betweenness": [
        betweenness.get(n, 0) for n in H.nodes()
    ],
    "closeness": [
        closeness.get(n, 0) for n in H.nodes()
    ]
})

results.to_csv(
    OUTPUT / "graph_centrality.csv",
    index=False
)


# --------------------------------------------------
# 8. TOP STATIONS BY CENTRALITY
# --------------------------------------------------

print("\n--- TOP 20 BY DEGREE ---")

print(
    results.nlargest(20, "degree")[
        ["station", "degree", "weighted_degree"]
    ].to_string(index=False)
)

print("\n--- TOP 20 BY BETWEENNESS ---")

print(
    results.nlargest(20, "betweenness")[
        ["station", "betweenness"]
    ].to_string(index=False)
)

print("\n--- TOP 20 BY CLOSENESS ---")

print(
    results.nlargest(20, "closeness")[
        ["station", "closeness"]
    ].to_string(index=False)
)


# --------------------------------------------------
# 9. NETWORK VULNERABILITY ANALYSIS
# --------------------------------------------------

print("\n--- NETWORK VULNERABILITY ---")

baseline_size = H.number_of_nodes()

top_stations = (
    results.nlargest(10, "betweenness")["station"]
)

vulnerability = []

for station in top_stations:

    modified = H.copy()
    modified.remove_node(station)

    components_after = list(
        nx.connected_components(modified)
    )

    largest_after = max(
        len(component) for component in components_after
    )

    vulnerability.append({
        "removed_station": station,
        "remaining_stations": modified.number_of_nodes(),
        "number_of_components": len(components_after),
        "largest_component_after_removal": largest_after,
        "stations_outside_largest_component":
            modified.number_of_nodes() - largest_after
    })

vulnerability_df = pd.DataFrame(vulnerability)

print(vulnerability_df.to_string(index=False))

vulnerability_df.to_csv(
    OUTPUT / "network_vulnerability.csv",
    index=False
)


# --------------------------------------------------
# 10. FINAL OUTPUT
# --------------------------------------------------

print("\n--- GRAPH ANALYSIS COMPLETE ---")

print("Saved files:")
print("1. reports/graph_centrality.csv")
print("2. reports/network_vulnerability.csv")

print("\nRailway network analysis completed successfully.")
