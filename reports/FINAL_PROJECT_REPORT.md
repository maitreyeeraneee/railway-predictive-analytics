# Final Project Report: Railway Arrival Delay Prediction

## Project and data

The repository studies arrival delays for Indian Railway services in September
2024. It contains raw route, delay, edge, and station-zone files; multiple
processed datasets; graph analysis; legacy model pipelines; and chronological
canonical and v2 experiments. The v2 dataset has 1,282,325 service rows and
uses scheduled arrival, date, train, station, `arr_delay`, and graph inputs.
The v2 feature builder does not load actual arrival/departure columns as model
inputs.

## Prediction setup and evaluation

The canonical and v2 evaluations train on September 1–23 and test on September
24–30. The canonical models use all 981,933 training rows; v2 ablation and
tuned experiments use the same deterministic, date-stratified 150,000-row
training sample and all 300,392 test rows. Hyperparameters in the Ridge and
tree tuning experiments are selected on the earlier chronological validation
window (fit September 1–18, validate September 19–23), using validation MAE.

The intended operating scenario is daily rolling prediction: the estimator is
held fixed across the seven test days, and history for a day may use observed
service outcomes from prior dates, including earlier dates in the test period.
This is not one simultaneous forecast of all test dates produced before
September 24. The dataset has no label-publication timestamps, so the assumed
availability of prior-day actuals is not verified. Same-day outcomes are
excluded from history by daily aggregation, chronological sorting, and shifting
by one entity-day.

## Features and graph analysis

Canonical features include calendar and scheduled-arrival time, graph
centrality, and shifted station history. V2 adds cyclical schedule/calendar
inputs, train/station identity, prior station/train/train-station delay
statistics (mean, median, variability, on-time rates, counts), network
centrality/component features, and history-context interactions. Missing
history is preserved and signaled; model preprocessing is learned from
training rows. Centrality is a static snapshot from the repository graph and
its effective date is not documented.

Across the analyzed stations, weighted degree and mean arrival delay had a
positive Spearman association (ρ about 0.37). Weighted degree was also strongly
associated with the number of observations (about 0.95), so traffic volume and
service composition can confound this relationship. In the Ridge ablation,
adding network features to combined non-network features changed MAE by about
−0.54 minutes; network-only features had MAE about 37.99 minutes versus 29.20
for the median baseline. This suggests a small marginal contribution in that
single holdout, not a causal network effect.

## Evaluation results

Canonical results use one shared feature matrix and the same rows for all
baselines and learned models:

| Model | MAE | RMSE | R² | Median AE | Within 15 min | Within 30 min |
|---|---:|---:|---:|---:|---:|---:|
| Zero baseline | 30.516 | 81.729 | -0.162 | 8.000 | 62.46% | 76.83% |
| Training mean | 38.079 | 75.883 | -0.002 | 30.625 | 18.67% | 47.75% |
| Training median | 29.196 | 79.091 | -0.088 | 8.000 | 71.43% | 81.17% |
| Ridge | 34.105 | 73.832 | 0.052 | 20.315 | 38.09% | 66.82% |
| Random Forest | 34.696 | 73.085 | 0.071 | 20.720 | 38.33% | 65.02% |
| Histogram Gradient Boosting | 33.079 | 73.107 | 0.070 | 18.949 | 41.69% | 68.40% |

The separate v2 complete-feature run used a 150,000-row sample and 64 raw
features. Its saved results are:

| Model | MAE | RMSE | R² | Median AE | Within 15 min | Within 30 min |
|---|---:|---:|---:|---:|---:|---:|
| Training median | 29.196 | 79.091 | -0.088 | 8.000 | 71.43% | 81.17% |
| Ridge | 29.974 | 64.424 | 0.278 | 14.715 | 50.67% | 74.90% |
| Histogram Gradient Boosting | 28.149 | 63.546 | 0.298 | 11.793 | 58.96% | 78.10% |
| Random Forest | 27.167 | 62.956 | 0.311 | 11.304 | 59.21% | 78.60% |

The subsequent small chronological search selected Ridge alpha 100,
Random Forest `n_estimators=20, max_depth=12, min_samples_leaf=15,
max_features=0.8`, and HistGradientBoosting with 60 iterations and the saved
settings. Test metrics for the selected Ridge were MAE 27.646, RMSE 63.139,
R² 0.307; selected Random Forest MAE 27.229, RMSE 62.811, R² 0.314; selected
HistGradientBoosting reproduced its 60-iteration v2 result (MAE 28.149, RMSE
63.546, R² 0.298). These are the previously reported test evaluations; the
new model finalization step refits only the selected RF deterministically and
checks full-test metric parity before saving it. The canonical, v2, and legacy
scores are not a single controlled ranking because their feature schemas,
sampling, and preprocessing differ.

## Explainability and error patterns

Saved Ridge coefficients and v2 ablations are the available feature-level
evidence. Several train-identity terms have large coefficients; among numeric
terms, calendar and lagged delay statistics rank prominently. Coefficient size
is not a comparable global importance measure across scaled numeric variables
and unscaled one-hot indicators, and it is not causal. No fitted tree
estimators were saved by the original v2 tuning run, so SHAP or permutation
importance was not available from those outputs without fitting a model again.

Saved error summaries show very large errors for the rare actual-delay-over-12
hours group, with systematic underprediction; zero-delay observations also
show appreciable overprediction. The highest degree-centrality quartile has
larger absolute error than the lowest group, but its service volume and mix
differ. See the `explainability_v2_*` figures and CSV tables for per-model
details. The model-comparison visualization combines distinct evaluations and
should be read descriptively.

## Saved model and inference

The existing `.pkl` models are legacy artifacts using the older advanced
feature schema. They load successfully, but are not the v2 validation-selected
model. `src/finalize_best_model_v2.py` builds a new artifact at
`models/railway_random_forest_v2.joblib` from the saved v2 features and exact
deterministic fitting protocol. It checks the serialized object after loading,
performs a five-row inference smoke check, and verifies recomputed test MAE,
RMSE, and R² against the saved selected result. `src/predict_arrival_delay_v2.py`
offers a small function interface for already-engineered v2 rows. It does not
derive leakage-safe history from a raw live feed.

To reproduce the v2 selected model artifact after the required reports and
feature dataset are present:

```powershell
python src/finalize_best_model_v2.py
```

For feature construction/ablation, canonical evaluation, and graph or
explainability outputs, see the command sequence in `README.md` and the
specific protocols in `docs/EVALUATION_PROTOCOL.md` and
`docs/FEATURE_ABLATION_V2.md`.
Scripts that target existing filenames should be run only after preserving
those outputs.

## Limitations and unresolved questions

- `arr_delay` is supplied by the source; calculation/rounding/clamping rules
  are unavailable. The audit found no negative labels despite some actual
  clock times preceding scheduled times, and found extreme values including a
  maximum above 4,000 minutes. Clock-only comparisons cannot verify elapsed
  delay across midnight. Values were retained; source-owner validation is
  needed.
- Prior-day label availability before the next prediction time is assumed,
  not established by event timestamps.
- The graph file has no provenance or effective date.
- One month and one one-week holdout cannot establish seasonal or future
  robustness.
- Earlier scripts vary in path conventions, feature sets, preprocessing, and
  sampling. Some scripts write fixed report/model paths; the repository does
  not yet offer one orchestrator with safe, versioned output directories.
- No formal test suite or packaging metadata is present. Verification in this
  integration pass is syntax, artifact, row/metric consistency, and inference
  smoke checks rather than broad unit/integration coverage.
- The prediction interface assumes pre-engineered v2 features. A production
  raw-event feature service, model registry/version policy, and retraining
  schedule remain future work.
