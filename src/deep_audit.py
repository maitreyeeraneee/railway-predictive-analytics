
import pandas as pd
import networkx as nx

BASE = "data/raw/Indian-Railway-Network-and-Delays/"

delays = pd.read_csv(BASE + "train_routes_delays_Sep2024.csv")
routes = pd.read_csv(BASE + "train_routes_Sep2024.csv")
edges = pd.read_csv(BASE + "IRN_edges.csv")

# 1. Dataset coverage
print("\n--- DATASET COVERAGE ---")
print("Date range:", delays["date"].min(), "to", delays["date"].max())
print("Unique trains:", delays["train"].nunique())
print("Unique stations:", delays["station"].nunique())
print("Total observations:", len(delays))

# 2. Arrival delay statistics
print("\n--- ARRIVAL DELAY STATISTICS ---")
print(delays["arr_delay"].describe())

print("\nEarly arrivals:", (delays["arr_delay"] < 0).sum())
print("On-time arrivals:", (delays["arr_delay"] == 0).sum())
print("Delayed arrivals:", (delays["arr_delay"] > 0).sum())

# 3. Extreme values
print("\n--- EXTREME DELAYS ---")
print(delays.nlargest(10, "arr_delay")[
    ["train", "date", "station", "arr_delay"]
])

# 4. Route-data consistency
print("\n--- ROUTE CONSISTENCY ---")
print("Unique route trains:", routes["trainNumber"].nunique())
print("Unique route stations:", routes["station_code"].nunique())

print("Delay train IDs absent from routes:",
      len(set(delays["train"]) - set(routes["trainNumber"])))

print("Delay stations absent from network:",
      len(set(delays["station"]) -
          (set(edges["from"]) | set(edges["to"]))))

# 5. Railway graph statistics
print("\n--- NETWORK STATISTICS ---")
G = nx.from_pandas_edgelist(
    edges,
    source="from",
    target="to",
    edge_attr=["distance", "ntrains"]
)

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Connected components:", nx.number_connected_components(G))
print("Largest component size:",
      len(max(nx.connected_components(G), key=len)))

print("\n--- AUDIT COMPLETE ---")
