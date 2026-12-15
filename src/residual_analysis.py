
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_PATH = ROOT / "reports" / "advanced_model_predictions.csv"
REPORTS = ROOT / "reports"

# Load predictions
df = pd.read_csv(PREDICTIONS_PATH)

actual = df["actual_delay"]
predicted = df["Ridge Regression"]

# Calculate residuals
df["residual"] = actual - predicted
df["absolute_error"] = df["residual"].abs()

print("\nRESIDUAL ANALYSIS")
print("-" * 45)

print("Mean Residual:", round(df["residual"].mean(), 3))
print("Median Residual:", round(df["residual"].median(), 3))
print("Residual Standard Deviation:", round(df["residual"].std(), 3))
print("Maximum Residual:", round(df["residual"].max(), 3))
print("Minimum Residual:", round(df["residual"].min(), 3))

# Residual summary
summary = pd.DataFrame({
    "Metric": [
        "Mean Residual",
        "Median Residual",
        "Standard Deviation",
        "Maximum Residual",
        "Minimum Residual"
    ],
    "Value": [
        df["residual"].mean(),
        df["residual"].median(),
        df["residual"].std(),
        df["residual"].max(),
        df["residual"].min()
    ]
})

summary.to_csv(REPORTS / "residual_summary.csv", index=False)

# 1. Residual distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["residual"], bins=100, kde=True)
plt.axvline(0, linestyle="--", color="red")
plt.title("Ridge Regression - Residual Distribution")
plt.xlabel("Residual (Actual - Predicted)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(REPORTS / "residual_distribution.png")
plt.close()

# 2. Residuals vs predicted values
plt.figure(figsize=(10, 6))
plt.scatter(predicted, df["residual"], alpha=0.15, s=5)
plt.axhline(0, linestyle="--", color="red")
plt.title("Residuals vs Predicted Delay")
plt.xlabel("Predicted Delay (minutes)")
plt.ylabel("Residual (minutes)")
plt.tight_layout()
plt.savefig(REPORTS / "residuals_vs_predicted.png")
plt.close()

# 3. Actual vs predicted
plt.figure(figsize=(10, 6))
plt.scatter(actual, predicted, alpha=0.15, s=5)
plt.plot(
    [actual.min(), actual.max()],
    [actual.min(), actual.max()],
    linestyle="--",
    color="red"
)
plt.title("Actual vs Predicted Arrival Delay")
plt.xlabel("Actual Delay (minutes)")
plt.ylabel("Predicted Delay (minutes)")
plt.tight_layout()
plt.savefig(REPORTS / "actual_vs_predicted.png")
plt.close()

print("\nSaved:")
print("1. residual_summary.csv")
print("2. residual_distribution.png")
print("3. residuals_vs_predicted.png")
print("4. actual_vs_predicted.png")

print("\nResidual analysis completed!")
