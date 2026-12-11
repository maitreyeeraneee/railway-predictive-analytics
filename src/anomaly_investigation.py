
import pandas as pd
import networkx as nx

BASE = "data/raw/Indian-Railway-Network-and-Delays/"

delays = pd.read_csv(BASE + "train_routes_delays_Sep2024.csv")
routes = pd.read_csv(BASE + "train_routes_Sep2024.csv")
edges = pd.read_csv(BASE + "IRN_edges.csv")

# 1. Investigate extreme delays
print("\n--- EXTREME DELAY RECORDS ---")

extreme = delays.nlargest(20, "arr_delay")

print(extreme[
    ["train", "date", "station", "sch_arr",
     "act_arr", "arr_delay", "dep_delay"]
].to_string(index=False))

# 2. Identify station absent from network
network_stations = set(edges["from"]) | set(edges["to"])
delay_stations = set(delays["station"])

missing = delay_stations - network_stations

print("\n--- STATIONS ABSENT FROM NETWORK ---")
print("Missing station codes:", missing)

for station in missing:
    print(delays[delays["station"] == station].head(10))

# 3. Investigate network components
G = nx.from_pandas_edgelist(
    edges,
    source="from",
    target="to",
    edge_attr=["distance", "ntrains"]
)

components = sorted(
    nx.connected_components(G),
    key=len,
    reverse=True
)

print("\n--- NETWORK COMPONENTS ---")

for i, component in enumerate(components, 1):
    print(f"Component {i}: {len(component)} stations")

# 4. Check potential duplicate observation keys
print("\n--- KEY UNIQUENESS ---")

key = ["train", "date", "station"]

print("Duplicate train-date-station records:",
      delays.duplicated(subset=key).sum())

print("\n--- ZERO AND EXTREME DELAY COUNTS ---")
print("Zero arrival delays:",
      (delays["arr_delay"] == 0).sum())

print("Delays above 180 minutes:",
      (delays["arr_delay"] > 180).sum())

print("\nINVESTIGATION COMPLETE")

