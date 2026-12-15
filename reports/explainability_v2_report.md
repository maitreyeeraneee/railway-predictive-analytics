# V2 model explainability and error analysis

## Data and methods

Diagnostics use the saved v2 complete-model predictions for 300,392 test rows dated September 24–30. No models were retrained. Ridge influence is summarized from saved complete Ridge coefficients (alpha 10). The tree-model outputs were not saved as fitted estimators, so SHAP/permutation importance for those models is unavailable without retraining; their saved predictions and metrics are reused instead.

## Feature influence

The largest saved Ridge coefficients are mostly train-identity one-hot terms. Among numeric features, the largest saved coefficients include day_of_year_sin (+17.82), train_station_rolling_7d_median (+14.83), train_previous_mean (-11.70), station_prior_observed_days (+10.33), train_previous_median (+10.32). These are signed Ridge coefficients, not causal effects or a comparable global importance scale: numeric features were standardized while one-hot indicators were not, and rare identity levels can receive large coefficients. The feature-group ablation is a separate predictive check: historical-only MAE was 28.037, network-only MAE 37.990, and complete-without-interactions MAE 29.910 minutes.

## Prediction errors

On the saved complete predictions, Ridge MAE/RMSE/R² were 29.974/64.424/0.278; HGB 28.149/63.546/0.298; Random Forest 27.167/62.956/0.311. Error-band summaries show the largest average absolute error in the `over_720` actual-delay band. Delays with the largest magnitudes are the hardest to predict; the report retains all observations and uses percentile caps only for readable plots.
By degree-centrality quartile, `Q4 highest` has the largest average absolute error in the saved predictions. See the detailed error tables for each model, counts, bias, and threshold-hit rates.

## Network relationship and performance context

The saved station analysis gives Spearman ρ=0.372 between weighted degree and mean station delay across 4,735 stations. This association is confounded by traffic volume and does not imply network position causes delay. Existing Ridge ablations show adding network features without interactions changed MAE by -0.541 minutes versus combined non-network features; network-only features performed worse than the median baseline.
The model-comparison chart combines saved canonical, v2 complete, and tuned test metrics. Training samples and feature schemas differ across sources, so it is descriptive rather than a controlled ranking. Tuned Ridge/tree models have saved metrics but no saved detailed predictions; actual-vs-predicted and residual plots therefore use the untuned saved v2 complete predictions.

## Limitations

The test period is one week from a single month. The target source definition, extreme delay semantics, previous-day label availability, and effective date of the network snapshot remain unresolved. Coefficient magnitudes do not provide tree-model explanations. Saved tree predictions do not enable feature permutation without access to their fitted estimators. Correlations and centrality-group error differences are exploratory and may reflect train/station mix and observation volume.
