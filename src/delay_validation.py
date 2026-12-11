
import pandas as pd

BASE = "data/raw/Indian-Railway-Network-and-Delays/"

df = pd.read_csv(BASE + "train_routes_delays_Sep2024.csv")

print("Loaded:", len(df), "records")

# Parse all times together instead of row by row
scheduled = pd.to_datetime(
    df["sch_arr"], format="%I:%M %p"
)
actual = pd.to_datetime(
    df["act_arr"], format="%I:%M %p"
)

# Convert times into minutes after midnight
sch_min = scheduled.dt.hour * 60 + scheduled.dt.minute
act_min = actual.dt.hour * 60 + actual.dt.minute

# Calculate clock difference, accounting for midnight
clock_diff = (act_min - sch_min) % 1440

# Compare with recorded delay modulo 24 hours
consistent = clock_diff == (df["arr_delay"] % 1440)

print("\n--- DELAY VALIDATION ---")
print("Total records:", len(df))
print("Consistent:", consistent.sum())
print("Inconsistent:", (~consistent).sum())

print(
    "Consistency percentage:",
    round(consistent.mean() * 100, 2), "%"
)

print("\n--- INCONSISTENT EXAMPLES ---")

print(
    df.loc[~consistent, [
        "train", "date", "station",
        "sch_arr", "act_arr", "arr_delay"
    ]].head(20).to_string(index=False)
)

print("\nVALIDATION COMPLETE")
