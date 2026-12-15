# Random Forest and HistGradientBoosting v2 tuning

Hyperparameters were selected by validation MAE only. The fit window was September 1–18 and the validation window September 19–23. After selection, each winner was refit on the same deterministic 150,000-row September 1–23 sample used in the saved v2 experiments and evaluated once on the 300,392 rows dated September 24–30.

- **HistGradientBoosting:** selected `hgb_60_iter` with validation MAE 29.935826; test MAE 28.149467, RMSE 63.546470, R² 0.297529.
- **Random Forest:** selected `rf_compact` with validation MAE 29.728083; test MAE 27.228555, RMSE 62.811241, R² 0.313690.

The comparison CSV includes the previously tuned Ridge result and existing v2 baseline/models. Model comparisons use the same test rows, but legacy models may have different feature transformations or training samples. This is one month of data; target semantics, prior-day outcome availability, and graph snapshot timing remain limitations. No test metric was used for candidate selection.
