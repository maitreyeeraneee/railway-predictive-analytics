# V2 ablation resume status

The original run completed `schedule_calendar`, `identity_only`, `historical_only`, `network_only`, `schedule_plus_identity`, `combined_non_network`, and `complete_without_interactions` according to its captured console output. It stopped before completing `complete`. The original script did not checkpoint per-configuration metrics or predictions, so those completed configurations were not rerun and their scores cannot be recovered from repository artifacts. Only `complete` was resumed from the saved feature dataset and group manifest.

Resume used 981,933 rows in the chronological training period, the deterministic 150,000-row fit sample, and all 300,392 test rows. See `feature_ablation_v2_resumed_metrics.csv` and `feature_ablation_v2_resumed_predictions.csv.gz`.
