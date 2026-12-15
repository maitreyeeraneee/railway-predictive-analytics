# Railway Arrival Delay Prediction

**Can railway network structure help explain and predict train delays?**

An applied machine learning project investigating Indian Railway delays through network science, temporal feature engineering, historical station performance, and predictive modelling.

![Python](https://img.shields.io/badge/Python-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-orange)
![NetworkX](https://img.shields.io/badge/Network%20Science-NetworkX-green)

## Overview

Using Indian Railway data from September 2024, this project explores the relationship between railway network structure, historical station behaviour, and train arrival delays.

Key components include:

- Exploratory data analysis and delay pattern analysis
- Railway network modelling using NetworkX
- Graph centrality, connectivity, and component analysis
- Historical and rolling station, train, and train-station features
- Ridge, Random Forest, and Histogram Gradient Boosting models
- Leakage-safe chronological evaluation and explainability analysis

## Visual insights

![Arrival Delay Distribution](reports/arrival_delay_distribution.png)

![Daily Average Delay](reports/daily_average_delay.png)

![Delay Categories](reports/delay_categories.png)

Additional network, error, and explainability visualisations are available in `reports/`.

## Modelling and evaluation

| Model | Approach |
|---|---|
| Zero, mean, median | Baselines |
| Ridge Regression | Regularised linear model |
| Random Forest | Ensemble learning |
| Histogram Gradient Boosting | Gradient boosting |

The canonical and v2 evaluations use a chronological split: September 1-23 for training and September 24-30 for testing. The v2 tuning experiments use September 19-23 as a chronological validation window and select parameters by validation MAE only.

The canonical median baseline has MAE 29.196 minutes. The v2 complete-feature experiment reports MAE 27.167 for its saved Random Forest. The validation-selected v2 Random Forest reports test MAE 27.229, RMSE 62.811, and R2 0.314. These are different experiments with different feature schemas and training conditions, so they are contextual rather than one controlled model ranking.

The prediction scenario is a daily rolling forecast: the model is held fixed while test-day history may use completed observations from earlier service dates. The source data does not provide label-publication timestamps, so next-day availability is an assumption. Actual arrival, departure, and departure-delay fields are excluded from model features.

## Workflow

```mermaid
flowchart TD
    A[Railway data] --> B[Exploratory analysis]
    B --> C[Network modelling]
    C --> D[Leakage-safe feature engineering]
    D --> E[Chronological model evaluation]
    E --> F[Tuning and explainability]
    F --> G[Streamlit interface]
```

Recommended research commands:

```powershell
python src/graph_analysis.py
python src/advanced_features_v2.py
python src/feature_ablation_v2.py
python src/canonical_evaluation.py
python src/ridge_tuning_v2.py
python src/tree_tuning_v2.py
python src/finalize_best_model_v2.py
python src/network_analysis_v2.py
python src/explainability_v2.py
```

Feature-building and evaluation scripts write fixed filenames. Preserve existing reports before deliberately rebuilding them. Older feature and model scripts are retained as historical pipelines; their schemas and sampling rules differ from v2.

## Repository structure

```text
data/raw/       Source delay, route, edge, and station-zone files
data/processed/ Legacy and v2 engineered feature tables
models/         Legacy estimators and the selected v2 Random Forest artifact
reports/        Metrics, predictions, diagnostics, tables, plots, and reports
src/            Feature, graph, training, evaluation, and analysis scripts
app/            Streamlit overview, prediction, and analytics dashboards
docs/           Evaluation protocols and repository audit documentation
tests/          Reserved for project tests
notebooks/      Reserved for exploratory notebooks
```

Raw and processed datasets are retained. Large generated data and model files are excluded from Git by `.gitignore`, but remain available in the working repository when present.

## Streamlit application

Install dependencies and launch from the repository root:

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app/app.py
```

The application includes Overview, Prediction, Model Performance, Network Analysis, and Explainability pages. Analytics pages reuse verified saved reports and do not retrain models.

The selected v2 artifact is `models/railway_random_forest_v2.joblib`. The prediction helper accepts an already engineered v2 feature frame:

```python
import pandas as pd
from src.predict_arrival_delay_v2 import load_model, predict_arrival_delay

artifact = load_model()
features = pd.read_csv("data/processed/railway_features_v2.csv.gz", compression="gzip", nrows=5)
predictions = predict_arrival_delay(features, artifact)
```

The Streamlit Prediction page uses a real saved feature record as a demonstration. A production form for arbitrary future services requires a feature service that computes strictly prior history and network features at a defined prediction cutoff.

## Technology and dependencies

`Python` `Pandas` `NumPy` `SciPy` `Scikit-learn` `NetworkX` `Matplotlib` `Seaborn` `joblib` `Streamlit`

The dependency list in `requirements.txt` contains the packages used by the source scripts and application. No unnecessary dashboard dependencies are included.

Read [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md) for the canonical split and leakage controls. Read [docs/FEATURE_ABLATION_V2.md](docs/FEATURE_ABLATION_V2.md) for v2 feature groups. The repository cleanup audit is in [docs/REPOSITORY_GUIDE.md](docs/REPOSITORY_GUIDE.md), and the integrated research report is in [reports/FINAL_PROJECT_REPORT.md](reports/FINAL_PROJECT_REPORT.md).

## Limitations

The test period is one week from one month. The target source definition, overnight time handling, availability of prior-day actuals, and graph snapshot date need source-owner confirmation. Network-delay relationships are observational and may reflect traffic volume or service mix. The repository does not yet include a project-owned automated test suite or a raw-event feature service.

---

**Maitreyee Rane**

*Exploring the intersection of network science and predictive analytics.*
