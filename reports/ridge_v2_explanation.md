# Ridge v2 model improvement

Selected **complete** with Ridge alpha **100** by lowest MAE on the chronological validation period (2024-09-19–2024-09-23); model fitting used dates through 2024-09-18. The test period was not used for selection.

The selected model was refit on the saved v2 protocol's deterministic 150,000-row sample from 2024-09-01–2024-09-23, then evaluated once on all 300,392 test rows dated 2024-09-24–2024-09-30. Test MAE=27.646041, RMSE=63.139056, R²=0.306507.

The comparison file includes the existing canonical baselines/models, saved v2 model and Ridge ablation results, and the newly selected Ridge result. Comparisons share the September 24–30 target rows but use their original training features and training conditions, so they are contextual rather than a controlled model-only comparison. Results are limited to one month of data; target semantics, prior-day outcome availability, and network snapshot provenance remain unresolved.
