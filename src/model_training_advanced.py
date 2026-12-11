
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==================================================
# 1. PATHS AND SETTINGS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "railway_advanced_dataset.csv"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

TRAIN_END_DAY = 23

RF_SAMPLE_SIZE = 100_000
HGB_SAMPLE_SIZE = 300_000


# ==================================================
# 2. LOAD DATA
# ==================================================

print("\nLoading advanced railway dataset...")

df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)

required_columns = [
    "train",
    "station",
    "day",
    "arr_delay"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["train"] = df["train"].astype(str)
df["station"] = df["station"].astype(str)

df["arr_delay"] = pd.to_numeric(
    df["arr_delay"], errors="coerce"
)

df["day"] = pd.to_numeric(
    df["day"], errors="coerce"
)

df = df.dropna(
    subset=["arr_delay", "day"]
).copy()

df["day"] = df["day"].astype(int)

# Chronological split
train_df = df[df["day"] <= TRAIN_END_DAY].copy()
test_df = df[df["day"] > TRAIN_END_DAY].copy()

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing dataset is empty.")

print("\nTraining period: September 1-23")
print("Testing period: September 24-30")

print("Training records:", len(train_df))
print("Testing records:", len(test_df))


# ==================================================
# 3. DEFINE FEATURES AND TARGET
# ==================================================

target = "arr_delay"

categorical_features = [
    "train",
    "station"
]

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
    "closeness",

    "station_previous_mean_delay",
    "station_previous_median_delay",
    "station_previous_record_count",
    "station_previous_on_time_rate",

    "station_rolling_mean_3",
    "station_rolling_mean_7",
    "station_rolling_median_7",
    "station_rolling_on_time_rate_7",
    "station_rolling_count_7",

    "has_station_history"
]

all_features = categorical_features + numeric_features

missing_features = [
    col for col in all_features
    if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

X_train = train_df[all_features].copy()
X_test = test_df[all_features].copy()

y_train = train_df[target].copy()
y_test = test_df[target].copy()

# Clean numeric values
X_train[numeric_features] = (
    X_train[numeric_features]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

X_test[numeric_features] = (
    X_test[numeric_features]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

print("\nFeatures used:", len(all_features))


# ==================================================
# 4. EVALUATION FUNCTION
# ==================================================

results = []
predictions = pd.DataFrame({
    "actual_delay": y_test.to_numpy()
})


def evaluate_model(name, y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(y_true, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    predictions[name] = y_pred

    print(f"\n{name}")
    print("-" * 40)
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")


# ==================================================
# 5. BASELINE MODELS
# ==================================================

print("\n" + "=" * 55)
print("BASELINE MODELS")
print("=" * 55)

# Zero-delay baseline
zero_predictions = np.zeros(len(y_test))

evaluate_model(
    "Zero Baseline",
    y_test,
    zero_predictions
)

# Training median baseline
median_value = y_train.median()

median_predictions = np.full(
    len(y_test),
    median_value
)

evaluate_model(
    "Median Baseline",
    y_test,
    median_predictions
)

# Training mean baseline
mean_value = y_train.mean()

mean_predictions = np.full(
    len(y_test),
    mean_value
)

evaluate_model(
    "Mean Baseline",
    y_test,
    mean_predictions
)


# ==================================================
# 6. RIDGE REGRESSION
# ==================================================

print("\n" + "=" * 55)
print("RIDGE REGRESSION")
print("=" * 55)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=50
            ),
            categorical_features
        )
    ]
)

ridge_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            Ridge(
                alpha=10.0,
                solver="lsqr"
            )
        )
    ]
)

ridge_model.fit(X_train, y_train)

ridge_predictions = ridge_model.predict(X_test)

evaluate_model(
    "Ridge Regression",
    y_test,
    ridge_predictions
)

joblib.dump(
    ridge_model,
    MODEL_DIR / "ridge_model.pkl"
)

print("Ridge model saved.")


# ==================================================
# 7. RANDOM FOREST
# ==================================================

print("\n" + "=" * 55)
print("RANDOM FOREST")
print("=" * 55)

rf_train = train_df.sample(
    n=min(RF_SAMPLE_SIZE, len(train_df)),
    random_state=RANDOM_STATE
)

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=18,
    min_samples_leaf=5,
    max_features=0.8,
    n_jobs=-1,
    random_state=RANDOM_STATE
)

rf_model.fit(
    rf_train[numeric_features],
    rf_train[target]
)

rf_predictions = rf_model.predict(
    X_test[numeric_features]
)

evaluate_model(
    "Random Forest",
    y_test,
    rf_predictions
)

joblib.dump(
    rf_model,
    MODEL_DIR / "random_forest_model.pkl"
)

# Feature importance
rf_importance = pd.DataFrame({
    "Feature": numeric_features,
    "Importance": rf_model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

rf_importance.to_csv(
    REPORT_DIR / "random_forest_feature_importance.csv",
    index=False
)

print("Random Forest model saved.")


# ==================================================
# 8. HISTOGRAM GRADIENT BOOSTING
# ==================================================

print("\n" + "=" * 55)
print("HISTOGRAM GRADIENT BOOSTING")
print("=" * 55)

hgb_train = train_df.sample(
    n=min(HGB_SAMPLE_SIZE, len(train_df)),
    random_state=RANDOM_STATE
)

hgb_model = HistGradientBoostingRegressor(
    max_iter=150,
    learning_rate=0.08,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    random_state=RANDOM_STATE,
    early_stopping=True
)

hgb_model.fit(
    hgb_train[numeric_features],
    hgb_train[target]
)

hgb_predictions = hgb_model.predict(
    X_test[numeric_features]
)

evaluate_model(
    "HistGradientBoosting",
    y_test,
    hgb_predictions
)

joblib.dump(
    hgb_model,
    MODEL_DIR / "hist_gradient_boosting_model.pkl"
)

print("Gradient Boosting model saved.")


# ==================================================
# 9. COMPARE ALL MODELS
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "MAE"
).reset_index(drop=True)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

results_df.to_csv(
    REPORT_DIR / "advanced_model_comparison.csv",
    index=False
)

predictions.to_csv(
    REPORT_DIR / "advanced_model_predictions.csv",
    index=False
)


# ==================================================
# 10. BEST MODEL
# ==================================================

best_model = results_df.iloc[0]

print("\n" + "=" * 55)
print("BEST MODEL BASED ON MAE")
print("=" * 55)

print("Model:", best_model["Model"])
print(f"MAE: {best_model['MAE']:.4f}")
print(f"RMSE: {best_model['RMSE']:.4f}")
print(f"R2: {best_model['R2']:.4f}")


# ==================================================
# 11. SAVE SUMMARY
# ==================================================

print("\nSaved files:")

print(
    MODEL_DIR / "ridge_model.pkl"
)

print(
    MODEL_DIR / "random_forest_model.pkl"
)

print(
    MODEL_DIR / "hist_gradient_boosting_model.pkl"
)

print(
    REPORT_DIR / "advanced_model_comparison.csv"
)

print(
    REPORT_DIR / "advanced_model_predictions.csv"
)

print(
    REPORT_DIR / "random_forest_feature_importance.csv"
)

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY.")
