# 🚆 Railway Predictive Analytics

\<p align="center">
&#x20; \*\*Can railway network structure help predict train delays?\*\*
&#x20; \<br/>
&#x20; A Data Science project combining graph theory, feature engineering and machine learning.
\</p>

\<p align="center">
&#x20; ![Python]\([https://img.shields.io/badge/Python-blue?logo=python](https://img.shields.io/badge/Python-blue?logo=python))
&#x20; ![ML]\([https://img.shields.io/badge/Machine_Learning-Regression-orange](https://img.shields.io/badge/Machine_Learning-Regression-orange))
&#x20; ![NetworkX]\([https://img.shields.io/badge/Graph_Theory-NetworkX-green](https://img.shields.io/badge/Graph_Theory-NetworkX-green))
\</p>

## ⚡ About

Exploring Indian Railway delays using September 2024 data.

This project covers:

- Exploratory Data Analysis (EDA)
- Railway network analysis using NetworkX
- Graph centrality and historical delay features
- Machine learning regression models
- Chronological model evaluation

## 📊 Visuals

\<p align="center">   \<img src="reports/arrival_delay_distribution.png" width="48%"/>   \<img src="reports/daily_average_delay.png" width="48%"/> \</p>

\<p align="center">   \<img src="reports/delay_categories.png" width="65%"/> \</p>

## 🤖 Models & Evaluation

| Models     |                                            |
| ---------- | ------------------------------------------ |
| Baselines  | Zero, Mean, Median                         |
| Regression | Ridge                                      |
| Ensemble   | Random Forest, Histogram Gradient Boosting |

**Metrics:** MAE · RMSE · R²

**Advanced model split:** September 1–23 (training), September 24–30 (testing).

## 🔄 Workflow

```mermaid
flowchart TD
 A[Railway Data] --> B[EDA & Cleaning]
 B --> C[Network Analysis]
 C --> D[Feature Engineering]
 D --> E[ML Models]
 E --> F[Evaluation & Predictions]
```

## 🛠️ Tech Stack

`Python` `Pandas` `NumPy` `Scikit-learn` `NetworkX` `Matplotlib` `Seaborn`

## 📁 Structure

```text
railway-predictive-analytics/
├── data/
├── reports/
├── src/
├── requirements.txt
└── README.md
```

## 🚀 Run Locally

```bash
git clone https://github.com/maitreyeeraneee/railway-predictive-analytics.git
cd railway-predictive-analytics
python -m venv .venv
```

Activate environment (Windows PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Add the required datasets to `data/raw/Indian-Railway-Network-and-Delays/` before running the scripts.

Example:

```bash
python src/graph_analysis.py
python src/advanced_feature_engineering.py
python src/model_training_advanced.py
```

*Large datasets and trained models are excluded from GitHub.*

## 👩‍💻 About

**Maitreyee Rane** | Data Science

*Making sense of railway delays, one feature at a time.* 🚆
