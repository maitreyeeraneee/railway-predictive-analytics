# V2 feature engineering and ablation

Run from the repository root:

```powershell
python src/advanced_features_v2.py
python src/feature_ablation_v2.py
```

The ablation script rebuilds and saves the feature dataset itself, so it can
also be run alone. Add `--skip-random-forest` to run Ridge and histogram
gradient boosting only. The original feature and model scripts are unchanged.

## Prediction and leakage controls

The scenario matches the canonical daily rolling evaluation: fit on September
1–23, predict September 24–30 with the fitted model held fixed. Before each
test date, history features may use completed observed service dates through
the prior date. The raw source has no actual-data publication timestamps, so
next-day availability remains an assumption. Actual arrival/departure times
and departure delay are not loaded into the v2 feature builder.

History is aggregated at station/date, train/date, and train/station/date,
sorted by the grouping keys and date, shifted one observed group-day, and then
rolled over previous observed days. Historical statistics remain missing when
no prior observations exist; explicit history flags and prior-day counts
distinguish those cases. Count features are zero when the true prior count is
zero. Model imputers are fitted on training rows only, while histogram
gradient boosting handles numeric missing values directly.

## Feature groups and configurations

The authoritative feature-to-group list is
`reports/feature_groups_v2.csv`. It covers cyclical schedule/calendar inputs,
train/station identities, shifted historical mean/median/variability/on-time
and count features, network centrality/component features, and interactions
between prior history and schedule/network context.

Experiments include schedule/calendar only, identity only, history only,
network only, schedule plus identity, combined non-network, complete without
interactions, and complete. The nested comparisons isolate marginal additions
in this order: identity, history, network, then interactions. Group-only
scores are also reported to show standalone signal.

## Split and comparable training conditions

The chronological holdout uses the same date boundaries as the canonical
protocol. Every configuration/model uses the same deterministic,
target-independent, date-stratified sample of up to 150,000 rows from the
training period and all test rows. The sample keeps representation from each
training date and limits the cost of repeating a large ablation. The median
baseline uses this same fitting sample. Row counts and date windows are stored
in the metrics output. No random train/test split, test-based feature selection,
or test tuning is performed.

Ridge uses one-hot encoding for categoricals, training-only median imputation,
scaling, and fixed alpha 10. Histogram gradient boosting uses native
categorical inputs with rare/unseen levels grouped using training rows only;
its fixed 60 iterations run without random early-stopping validation. The
optional random forest uses the same categorical preprocessing and rows with
30 trees, depth 14, and leaf size 10. These are fixed comparison settings, not
tuned hyperparameters.

## Outputs and interpretation

The feature dataset is gzip-compressed CSV at
`data/processed/railway_features_v2.csv.gz`. Reports are written with distinct
`feature_ablation_v2_*` names: feature definitions, model metrics, detailed
predictions, Ridge coefficients, marginal-effect values, two charts, and an
automatically generated research interpretation. The marginal interpretation
is descriptive of this single September holdout; correlated feature groups,
one-month coverage, source target semantics, service-date availability, and
network snapshot provenance limit conclusions about general performance.
