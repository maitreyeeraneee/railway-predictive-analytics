
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# 1. PATHS AND DATA
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "railway_ml_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("Loading railway dataset...")

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(
    "2024-09-" + df["day"].astype(str).str.zfill(2)
)

df["train"] = df["train"].astype(str)
df["station"] = df["station"].astype(str)

print("Dataset shape:", df.shape)

# --------------------------------------------------
# 2. CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

train_df = df[df["day"] <= 23].copy()
test_df = df[df["day"] >= 24].copy()

print("\nTRAINING PERIOD: September 1–23")
print("Training records:", len(train_df))

print("\nTESTING PERIOD: September 24–30")
print("Testing records:", len(test_df))

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing dataset is empty.")

# --------------------------------------------------
# 3. FEATURES AND TARGET
# --------------------------------------------------

target = "arr_delay"

numeric_features = [
    "day",
    "day_of_week",
    "is_weekend",
    "scheduled_arrival_hour",
    "scheduled_arrival_minute",
    "degree",
    "degree_centrality",
    "weighted_degree",
    "betweenness",
    "closeness"
]

categorical_features = [
    "train",
    "station"
]

X_train = train_df[numeric_features + categorical_features]
y_train = train_df[target]

X_test = test_df[numeric_features + categorical_features]
y_test = test_df[target]

# --------------------------------------------------
# 4. MODEL 1: REGULARIZED LINEAR REGRESSION
# --------------------------------------------------

print("\nTraining Model 1: Linear Regression...")

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=50
            ),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numeric_features
        )
    ]
)

linear_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", Ridge(alpha=1.0, solver="lsqr"))
    ]
)

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

# Save model
joblib.dump(
    linear_model,
    MODEL_DIR / "linear_regression_model.pkl"
)

print("Linear Regression training completed.")

# --------------------------------------------------
# 5. MODEL 2: RANDOM FOREST
# --------------------------------------------------

print("\nTraining Model 2: Random Forest...")

# Use numerical features for Random Forest.
# This avoids assigning artificial numerical order
# to train and station identifiers.

rf_train = train_df.sample(
    n=min(100000, len(train_df)),
    random_state=42
)

rf_features = numeric_features

X_rf_train = rf_train[rf_features]
y_rf_train = rf_train[target]

X_rf_test = test_df[rf_features]

random_forest = RandomForestRegressor(
    n_estimators=100,
    max_depth=18,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

random_forest.fit(X_rf_train, y_rf_train)

rf_predictions = random_forest.predict(X_rf_test)

# Save model
joblib.dump(
    random_forest,
    MODEL_DIR / "random_forest_model.pkl"
)

print("Random Forest training completed.")

# --------------------------------------------------
# 6. MODEL EVALUATION
# --------------------------------------------------

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }


results = []

results.append(
    evaluate_model(
        "Linear Regression (Ridge)",
        y_test,
        linear_predictions
    )
)

results.append(
    evaluate_model(
        "Random Forest",
        y_test,
        rf_predictions
    )
)

results_df = pd.DataFrame(results)

# Save evaluation results
results_df.to_csv(
    REPORT_DIR / "model_evaluation.csv",
    index=False
)

print("\n========== MODEL PERFORMANCE ==========")
print(results_df.to_string(index=False))

# --------------------------------------------------
# 7. SAVE SAMPLE PREDICTIONS
# --------------------------------------------------

prediction_df = pd.DataFrame({
    "Actual_Delay": y_test.to_numpy(),
    "Linear_Regression_Prediction": linear_predictions,
    "Random_Forest_Prediction": rf_predictions
})

prediction_df.head(1000).to_csv(
    REPORT_DIR / "sample_predictions.csv",
    index=False
)

# --------------------------------------------------
# 8. FEATURE IMPORTANCE
# --------------------------------------------------

importance_df = pd.DataFrame({
    "Feature": rf_features,
    "Importance": random_forest.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    REPORT_DIR / "random_forest_feature_importance.csv",
    index=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance_df.to_string(index=False))

# --------------------------------------------------
# 9. COMPLETION
# --------------------------------------------------

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")

print("\nSaved files:")
print("1. models/linear_regression_model.pkl")
print("2. models/random_forest_model.pkl")
print("3. reports/model_evaluation.csv")
print("4. reports/sample_predictions.csv")
print("5. reports/random_forest_feature_importance.csv")
