
import pandas as pd
import os

DATA_PATH = "data/raw/Indian-Railway-Network-and-Delays"

files = [
    "IRN_edges.csv",
    "train_routes_delays_Sep2024.csv",
    "train_routes_Sep2024.csv"
]

for file in files:
    path = os.path.join(DATA_PATH, file)

    print("\n" + "=" * 60)
    print(f"DATASET: {file}")
    print("=" * 60)

    df = pd.read_csv(path)

    print("\nShape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nData types:\n", df.dtypes)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nFirst 5 rows:\n", df.head())
