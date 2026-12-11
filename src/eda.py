
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE = Path("data/raw/Indian-Railway-Network-and-Delays")
OUTPUT = Path("reports")
OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(BASE / "train_routes_delays_Sep2024.csv")

sns.set_theme(style="whitegrid")

# 1. Arrival delay distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["arr_delay"], bins=60)
plt.xlim(0, 180)
plt.title("Distribution of Arrival Delays (0–180 minutes)")
plt.xlabel("Arrival Delay (minutes)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(OUTPUT / "arrival_delay_distribution.png", dpi=300)
plt.close()

# 2. Delay category distribution
df["delay_category"] = pd.cut(
    df["arr_delay"],
    bins=[-1, 0, 15, 60, float("inf")],
    labels=["On time", "1–15 min", "16–60 min", "Above 60 min"]
)

plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="delay_category")
plt.title("Arrival Delay Categories")
plt.xlabel("Delay category")
plt.ylabel("Number of observations")
plt.tight_layout()
plt.savefig(OUTPUT / "delay_categories.png", dpi=300)
plt.close()

# 3. Daily average delay
daily = df.groupby("date")["arr_delay"].mean().reset_index()

plt.figure(figsize=(12, 5))
sns.lineplot(data=daily, x="date", y="arr_delay", marker="o")
plt.xticks(rotation=45)
plt.title("Daily Average Arrival Delay")
plt.xlabel("Date")
plt.ylabel("Average delay (minutes)")
plt.tight_layout()
plt.savefig(OUTPUT / "daily_average_delay.png", dpi=300)
plt.close()

# 4. Print statistical findings
print("\n--- EDA SUMMARY ---")
print(df["arr_delay"].describe())

print("\nDelay categories:")
print(df["delay_category"].value_counts())

print("\nDaily average delay:")
print(daily.sort_values("arr_delay", ascending=False).head(10))

print("\nGraphs saved in reports/")

