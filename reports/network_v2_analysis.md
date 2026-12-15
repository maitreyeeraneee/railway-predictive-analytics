# Railway network structure and arrival-delay analysis

## Graph overview

The existing edge list produces **4,735 stations**, **9,336 undirected connections**, and **3 connected component(s)**. The largest component contains 4,727 stations and 9,330 edges. Station connectivity and weighted degree were computed from the existing edge list; betweenness and closeness were reused from `reports/graph_centrality.csv`.
Saved centrality covers 4,727 of 4,735 graph nodes. The existing graph script calculates betweenness/closeness on the largest component's positive-distance subgraph and sampled betweenness with k=500, seed 42. Missing centralities are left missing, not interpreted as zero.

## Top stations

Highest graph degree: **CNB** (40). Highest weighted degree: **CNB** (810.00). Highest saved betweenness: **BZA** (0.155226). Highest saved closeness: **KMZ** (0.00101211). See the top-20 CSV for each measure.

## Centrality and delay association

At the station level, Spearman correlation between mean observed delay and betweenness is 0.2930; for degree centrality it is 0.3560. Correlations are descriptive, use stations with saved centrality only, and do not establish that network position causes delay.
Delay quartiles use equal-count station groups by degree centrality and betweenness. The group CSV reports both station-equal and observation-weighted delay summaries, on-time rate, and row counts. The figures show station mean delays (scatter y-axis capped at its 99th percentile for readability) and group-level means, medians, and on-time rates.

## Do network features help prediction?

The existing Ridge ablation reports MAE 30.4506 for combined non-network features and 29.9095 after adding network features without interactions (ΔMAE -0.5411 minutes; negative favors the network addition). Network-only MAE was 37.9904, worse than the training-median baseline. This suggests a modest marginal benefit only in combination in this one-month Ridge holdout; network features alone are not predictive enough.

## Limitations

The data covers one month and arrival-delay labels have unresolved source semantics and extreme values. Correlations can be influenced by traffic volume, route/service mix, and the large delay tail. Centralities are static and the edge/centrality files have no effective-date provenance. The existing centrality file covers the largest component rather than all graph nodes; comparisons exclude stations without those centrality values. Quartile summaries are exploratory, not causal or out-of-time validation.

Outputs were created from existing graph and v2 feature files. The feature pipeline and existing reports were not rewritten.
