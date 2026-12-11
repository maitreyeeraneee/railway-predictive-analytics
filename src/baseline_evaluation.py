
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/railway_ml_dataset.csv"

df = pd.read_csv(DATA_PATH)

# Same chronological split
train_df = df[df["day"] <= 23]
test_df = df[df["day"] >= 24]

y_train = train_df["arr_delay"]
y_test = test_df["arr_delay"]

# Baseline predictions using training data only
predictions = {
    "Predict zero delay": np.zeros(len(test_df)),
    "Predict training mean": np.full(len(test_df), y_train.mean()),
    "Predict training median": np.full(len(test_df), y_train.median())
}

results = []

for name, pred in predictions.items():
    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred)
    })

results_df = pd.DataFrame(results)

print("\n========== BASELINE COMPARISON ==========")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    BASE_DIR / "reports/baseline_evaluation.csv",
    index=False
)

print("\nSaved: reports/baseline_evaluation.csv")
