INFERENCE-ONLY ANALYSIS
====================================

Files

KGRV-Former-run-computational-&-fusion_analysis.py

The script uses the existing final KGRV-Former and Controlled BERT checkpoints.
It does NOT retrain, fine-tune, or alter either model. It extracts the required
model source files, final checkpoints, and summary.json files directly from the
original ZIP archives (or accepts already-extracted directories).

EXACT DATA/SPLIT PROTOCOL
-------------------------
- Dataset: exact original 11,140-row CSV used for the original experiments.
- Model text input: Base_Reviews only. Title is retained as metadata; it is not
  concatenated to the model input.
- Label column: category (as in the original scripts). If category is absent,
  Value_category is accepted as an alias.
- Split: sklearn train_test_split on row indices and labels, stratify=y,
  test_size=0.15, random_state=42.
- Expected train pool: 9,469 reviews.
- Expected held-out test set: 1,671 reviews.
- Tokenization: bert-base-uncased, max_length=128, truncation=True,
  padding='max_length'.
- No augmentation, weighted sampling, or resampling is applied to test data.
- The script checks reconstructed training-pool class counts against the
  counts stored in the original KGRV-Former run summary. It also compares
  reproduced test metrics with the original run summaries.

REQUIREMENTS

Run inside the same Python environment used for the original experiments.
Required packages include torch, transformers, pandas, numpy, scikit-learn,
matplotlib, and the dependencies imported by the original training scripts.
The matching bert-base-uncased files must be available from the local Hugging
Face cache or through the network. If offline, pass --model-name with the same
local Hugging Face model directory used in training.

RUN

If the two ZIP files and original CSV are in the paths below, run:

python KGRV-Former-run-computational-&-fusion_analysis.py \
  --data-path /path/to/newextendeddataset.csv \
  --kgrv-archive /path/to/Full_KGRV-former_with_compute_metrics.zip \
  --controlled-archive /path/to/controlled_bert.zip \
  --output-dir ./results \
  --device cuda \
  --repeats 10

If the ZIP archives have already been extracted,
pass the extracted directories to --kgrv-archive and --controlled-archive.

OUTPUTS

fusion-results/
  fusion_weights_per_review.csv
  fusion_weights_summary_overall.csv
  fusion_weights_by_true_class.csv
  fusion_weights_by_predicted_class.csv
  fusion_weights_correct_vs_incorrect.csv
  fusion_confidence_correlations.csv
  fusion_case_studies_correct_low_confidence.csv
  fusion_case_studies_incorrect_high_confidence.csv
  classification_report_reproduced.json
  confusion_matrix_reproduced.csv
  fusion_analysis_summary.json
  fusion_weight_distribution.png
  fusion_weights_by_true_class_heatmap.png
  fusion_weights_vs_confidence.png
  fusion_weights_correct_vs_incorrect.png

deployment-results/
  deployment_benchmark_summary.json/.csv
  deployment_benchmark_runs.csv
  deployment_batch_latency.csv
  end_to_end_latency_comparison.png
  end_to_end_throughput_comparison.png

Top-level validation files:
  test_split_manifest.json
  checkpoint_split_reproduction_checks.json
  controlled_bert_test_predictions.csv
  run_environment.json