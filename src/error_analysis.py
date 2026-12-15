
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("reports", exist_ok=True)

# Load predictions
df = pd.read_csv("reports/advanced_model_predictions.csv")

actual = df["actual_delay"]

models = [
    "Zero Baseline",
    "Median Baseline",
    "Mean Baseline",
    "Ridge Regression",
    "Random Forest",
    "HistGradientBoosting"
]

results = []

# Calculate errors for each model
for model in models:

    predicted = df[model]

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    bias = np.mean(errors)

    results.append({
        "Model": model,
        "MAE": mae,
        "RMSE": rmse,
        "Mean Error": bias
    })

# Create comparison table
results_df = pd.DataFrame(results)

print("\nMODEL ERROR ANALYSIS")
print(results_df.round(3))

# Save results
results_df.to_csv(
    "reports/error_analysis_summary.csv",
    index=False
)

print("\nSaved: reports/error_analysis_summary.csv")

# Analyse delay categories using Ridge predictions
df["delay_category"] = pd.cut(
    actual,
    bins=[-np.inf, 0, 15, 60, 180, np.inf],
    labels=[
        "On Time/Early",
        "1-15 min",
        "15-60 min",
        "60-180 min",
        "Above 180 min"
    ],
    right=True
)

df["absolute_error"] = np.abs(
    actual - df["Ridge Regression"]
)

category_analysis = df.groupby(
    "delay_category",
    observed=False
).agg(
    Records=("actual_delay", "count"),
    Average_Actual_Delay=("actual_delay", "mean"),
    Average_Absolute_Error=("absolute_error", "mean")
).reset_index()

print("\nRIDGE PERFORMANCE BY DELAY CATEGORY")
print(category_analysis.round(2))

category_analysis.to_csv(
    "reports/delay_category_analysis.csv",
    index=False
)

# Plot model MAE
plt.figure(figsize=(10, 5))
plt.bar(results_df["Model"], results_df["MAE"])
plt.title("Model Comparison - MAE")
plt.ylabel("Mean Absolute Error (minutes)")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("reports/model_mae_comparison.png")
plt.close()

# Plot model RMSE
plt.figure(figsize=(10, 5))
plt.bar(results_df["Model"], results_df["RMSE"])
plt.title("Model Comparison - RMSE")
plt.ylabel("Root Mean Squared Error (minutes)")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("reports/model_rmse_comparison.png")
plt.close()

print("\nError analysis completed successfully!")
print("Check the reports folder for results and graphs.")