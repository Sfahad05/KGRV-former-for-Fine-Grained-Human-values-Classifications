# Seed-42 paired statistical analysis

## Scope

This analysis uses the original seed-42 predictions from Standard BERT,
Controlled BERT, and KGRV-Former on the same held-out test set (n=1671).
No model was retrained and no test observations were removed.

## Verified model performance

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Standard BERT | 75.82% [73.79, 77.80] | 77.16% [73.32, 80.20] | 75.75% |\n| Controlled BERT | 78.82% [76.90, 80.67] | 79.18% [75.53, 82.03] | 78.51% |\n| KGRV-Former | 78.76% [76.84, 80.61] | 80.52% [77.26, 83.08] | 78.65% |\n
Intervals in square brackets are 95% class-stratified bootstrap confidence
intervals for each model's metric.

## Paired comparisons

The macro-F1 difference is calculated as KGRV-Former minus the comparator.
The accuracy difference uses the same direction.

| Comparison | Macro-F1 difference (pp) | Paired 95% CI (pp) | Approx. randomization p | Holm p |
|---|---:|---:|---:|---:|
| KGRV-Former vs Controlled BERT | 1.345 | [-0.345, 3.560] | 0.177958 | 0.177958 |
| KGRV-Former vs Standard BERT | 3.361 | [1.367, 5.761] | 0.000710 | 0.001420 |

| Comparison | Accuracy difference (pp) | Paired 95% CI (pp) | Exact McNemar p | Holm p |
|---|---:|---:|---:|---:|
| KGRV-Former vs Controlled BERT | -0.060 | [-1.436, 1.317] | 1.000000 | 1.000000 |
| KGRV-Former vs Standard BERT | 2.932 | [1.376, 4.488] | 0.000309 | 0.000617 |


## Methods

Macro-F1 differences were tested using paired approximate randomization
with 100,000 permutations. Confidence intervals were estimated
using 20,000 paired class-stratified bootstrap resamples, with
resampling performed within each true class. Accuracy differences were
tested using the exact two-sided McNemar test. Holm correction was applied
separately to the two primary pairwise comparisons for macro-F1 and accuracy.
As a sensitivity analysis, identical review hashes were treated as clusters
for cluster bootstrap and cluster-level swap randomization.
