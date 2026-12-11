# 🚆 Railway Predictive Analytics

**Can railway network structure help explain and predict train delays?**

An applied machine learning project investigating railway delays through network science, temporal feature engineering and predictive modelling.

![Python](https://img.shields.io/badge/Python-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-orange)
![NetworkX](https://img.shields.io/badge/Network%20Science-NetworkX-green)

## Overview

Using Indian Railway data from September 2024, this project explores the relationship between railway network structure, historical station performance and train arrival delays.

**Key components**
- Exploratory data analysis and delay pattern analysis
- Railway network modelling using NetworkX
- Graph centrality and connectivity measures
- Historical and rolling station-level features
- Regression modelling and performance evaluation

## Visual Insights

![Arrival Delay Distribution](reports/arrival_delay_distribution.png)

![Daily Average Delay](reports/daily_average_delay.png)

![Delay Categories](reports/delay_categories.png)

## Modelling

| Model | Approach |
|---|---|
| Zero, Mean, Median | Baselines |
| Ridge Regression | Regularised linear model |
| Random Forest | Ensemble learning |
| Histogram Gradient Boosting | Gradient boosting |

**Evaluation:** MAE · RMSE · R²

**Validation strategy:** Chronological split — September 1–23 for training and September 24–30 for testing.

## Workflow

```mermaid
flowchart TD
    A[Railway Data] --> B[Exploratory Analysis]
    B --> C[Network Modelling]
    C --> D[Temporal Feature Engineering]
    D --> E[Predictive Modelling]
    E --> F[Model Evaluation]
```

## Technology

`Python` `Pandas` `NumPy` `Scikit-learn` `NetworkX` `Matplotlib` `Seaborn`

## Repository Structure

```text
├── data/       # Raw and processed datasets
├── reports/    # Analysis outputs and visualisations
├── src/        # Data processing and ML pipelines
├── requirements.txt
└── README.md
```

*Large datasets and trained model files are excluded from the repository.*

---

**Maitreyee Rane**

*Exploring the intersection of network science and predictive analytics.*
