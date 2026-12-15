# Repository organisation and cleanup audit

## Decisions

- Raw files under `data/raw/`, processed tables under `data/processed/`, model artifacts under `models/`, reports under `reports/`, and Python source under `src/` were preserved.
- The two protocol documents were moved from the repository root to `docs/`. No content was discarded; README links were updated.
- The empty `tests/` and `notebooks/` directories were preserved as project extension points. No temporary or research output was removed because each existing report is referenced by a script or records a prior experiment.
- The old and v2 scripts are intentional historical alternatives, not safe duplicates to delete. Their feature schemas, preprocessing, sample sizes, and reported results differ.

## Pipeline ownership

The current reference path is `graph_analysis.py` -> `advanced_features_v2.py` -> `feature_ablation_v2.py` / `canonical_evaluation.py` -> the v2 tuning scripts -> `finalize_best_model_v2.py` -> `predict_arrival_delay_v2.py`. `network_analysis_v2.py` and `explainability_v2.py` consume saved artifacts for research interpretation. Legacy scripts remain available for historical comparison and are not part of the controlled v2 ranking.

## Path and dependency audit

The v2, canonical, tuning, network, explainability, finalization, and prediction modules derive paths from the repository location. Several older exploratory scripts still use paths relative to the current working directory; they are documented historical scripts and should be run from the repository root. Converting all of them would risk changing validated research outputs, so no broad refactor was applied.

Every package in `requirements.txt` is used by the source scripts or core app: NumPy, pandas, SciPy, scikit-learn, Matplotlib, Seaborn, NetworkX, joblib, and Streamlit. Additional dashboard dependencies were not added.

## Verification performed

- All 23 project Python files passed AST parsing and the new model/helper files passed bytecode compilation.
- The saved v2 Random Forest was loaded from disk, used for five-row inference, and checked against the saved full-test MAE, RMSE, and R2 values.
- All four legacy `.pkl` artifacts loaded and accepted inference rows using their recorded feature schemas.
- Existing canonical, v2, network, and explainability CSV reports loaded.
- No model was retrained and no existing research result was overwritten.

## Known issues

- There is no project-owned automated test suite; verification is currently syntax, artifact, report, and inference smoke checking.
- The v2 joblib artifact is ignored by Git due to the existing model-file rule; the manifest records its schema and metrics, but the binary must be preserved separately for deployment.
- Legacy scripts have inconsistent path style and execute work at import time. They remain unchanged to protect prior outputs.
- The prediction helper takes engineered v2 rows and does not provide a live raw-data feature service.
