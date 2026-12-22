# Reproducibility guide

This guide documents the dataset, partitions, label text, relation encoding, seeds, training configuration, baselines, and ablations available in this repository. It distinguishes runnable experiments from artifacts whose original inputs or search history are not checked in; do not infer missing details from reported scores.

## 1. Dataset and exact partitions

The primary dataset is the checked-in `AmazonHVV.csv`:

```bash
DATA='KGRV-Former_Ablation-runs/Independent-seeds-&-robutnesss-experiments/KGRV-Former-run-computational-&-fusion_analysis/AmazonHVV.csv'
sha256sum "$DATA"
# fecbf2578fc0754be424f4882aed8d7eeb73af1bcb3382676258c4f4da6e090e
```

It contains 11,140 rows and the columns `category`, `Tilte` (spelled this way in the source file), and `Base_Reviews`. The model uses `Base_Reviews` as text, does not concatenate the title, fills missing text with `"none"`, and normalizes category names before mapping them to the model's label order. No rows are removed as duplicates.

The exact row assignments for the seed-42 KGRV-Former split are published as row-indexed CSV and JSON manifests:

- [`kgrv_split_manifest_seed42.csv`](KGRV-Former_Ablation-runs/Independent-seeds-&-robutnesss-experiments/Contemparay-baselines/hiagm_la-&-contrastive-htc_Baselines/shared/reference/kgrv_split_manifest_seed42.csv)
- [`kgrv_split_manifest_seed42.json`](KGRV-Former_Ablation-runs/Independent-seeds-&-robutnesss-experiments/Contemparay-baselines/hiagm_la-&-contrastive-htc_Baselines/shared/reference/kgrv_split_manifest_seed42.json)

The manifest hash matches the CSV above. It records the outer stratified `train_test_split` (`test_size=0.15`, `random_state=42`) and the stratified selection split (`random_state=42`, validation fraction 0.15 of the outer training pool). The resulting partitions are:

| KGRV-Former partition | Rows |
|---|---:|
| Selection training | 8,048 |
| Selection validation | 1,421 |
| Held-out test | 1,671 |
| **Total** | **11,140** |

`outer_split` and `selection_split` in the CSV identify every source row. Full mode uses the 15% selection-validation split and performs five-fold CV on the outer training pool. Quick mode uses a 10% selection-validation split and skips CV. In both modes the held-out test rows remain excluded from selection and training.

The comparison-baseline package deliberately uses a different, unstratified split to retain the upstream WOS preprocessing sequence. Its exact row IDs are in [`baseline_split_original_wos_protocol_test15.csv`](KGRV-Former_Ablation-runs/Independent-seeds-&-robutnesss-experiments/Contemparay-baselines/hiagm_la-&-contrastive-htc_Baselines/shared/baseline_split_original_wos_protocol_test15.csv) and [`baseline_split_original_wos_protocol_test15.json`](KGRV-Former_Ablation-runs/Independent-seeds-&-robutnesss-experiments/Contemparay-baselines/hiagm_la-&-contrastive-htc_Baselines/shared/baseline_split_original_wos_protocol_test15.json). That procedure shuffles row indices with NumPy seed 7, uses `train_test_split(random_state=0)` with test fraction 0.15, then takes 20% of the remaining pool for validation without stratification. It produces 7,575 train, 1,894 validation, and 1,671 test rows. **Its test rows are not the same examples as the KGRV-Former test set**; equal test-set sizes do not make those baseline results paired comparisons.

The KGRV-Former class support in the seed-42 split is:

| Label | Train | Validation | Test |
|---|---:|---:|---:|
| self_direction | 2,006 | 354 | 417 |
| stimulation | 767 | 135 | 159 |
| hedonism | 1,310 | 231 | 272 |
| achievement | 457 | 81 | 95 |
| power | 210 | 37 | 43 |
| security | 599 | 106 | 125 |
| conformity | 1,510 | 267 | 313 |
| tradition | 47 | 8 | 10 |
| benevolence | 1,056 | 187 | 219 |
| universalism | 86 | 15 | 18 |

## 2. Class order and semantic descriptions

The following is the exact order used for output logits and the exact text supplied as semantic label descriptions in `Model-KGRV-former.py`. These descriptions are model prompts/anchors, not additional data labels.

| Index | Label | Semantic description |
|---:|---|---|
| 0 | self_direction | `self direction independent thought creativity curiosity freedom choosing own goals` |
| 1 | stimulation | `stimulation excitement novelty challenge varied life adventure` |
| 2 | hedonism | `hedonism pleasure enjoyment fun comfort satisfaction gratification` |
| 3 | achievement | `achievement success ambition competence capability recognition accomplishment` |
| 4 | power | `power authority social status control dominance influence resources` |
| 5 | security | `security safety stability order protection privacy reliability social harmony` |
| 6 | conformity | `conformity obedience rules compliance discipline social norms politeness avoiding violation` |
| 7 | tradition | `tradition respect customs religion culture heritage commitment humility` |
| 8 | benevolence | `benevolence helping caring loyalty support responsibility welfare of close others family friends` |
| 9 | universalism | `universalism equality justice tolerance broad-mindedness nature environment social welfare` |

The higher-order soft mapping, in order `openness_to_change`, `self_enhancement`, `conservation`, `self_transcendence`, is: self-direction `[1,0,0,0]`; stimulation `[1,0,0,0]`; hedonism `[0.5,0.5,0,0]`; achievement `[0,1,0,0]`; power `[0,1,0,0]`; security `[0,0,1,0]`; conformity `[0,0,1,0]`; tradition `[0,0,1,0]`; benevolence `[0,0,0,1]`; universalism `[0,0,0,1]`.

## 3. Relation-type matrix

The relation matrix is symmetric, ordered by the labels above, and generated by `build_schwartz_relation_type_matrix`. Integer codes are `0=self`, `1=compatible neighbor`, `2=same higher-order region`, `3=opposing`, `4=empirical-confusion pair`, and `5=neutral`. The dominant higher-order assignment is the argmax of the soft mapping above (so hedonism's dominant assignment is openness to change). The builder assigns types in this precedence: self; empirical-confusion pairs; opposite positions on the ten-label ring; same dominant higher-order region; adjacent ring positions; otherwise neutral.

| Row \ Column | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 self_direction | 0 | 2 | 2 | 5 | 5 | 3 | 5 | 5 | 5 | 1 |
| 1 stimulation | 2 | 0 | 2 | 5 | 5 | 5 | 3 | 5 | 5 | 5 |
| 2 hedonism | 2 | 2 | 0 | 1 | 5 | 5 | 5 | 3 | 5 | 5 |
| 3 achievement | 5 | 5 | 1 | 0 | 2 | 5 | 5 | 5 | 3 | 5 |
| 4 power | 5 | 5 | 5 | 2 | 0 | 1 | 5 | 5 | 5 | 3 |
| 5 security | 3 | 5 | 5 | 5 | 1 | 0 | 2 | 2 | 5 | 5 |
| 6 conformity | 5 | 3 | 5 | 5 | 5 | 2 | 0 | 2 | 4 | 5 |
| 7 tradition | 5 | 5 | 3 | 5 | 5 | 2 | 2 | 0 | 1 | 5 |
| 8 benevolence | 5 | 5 | 5 | 3 | 5 | 5 | 4 | 1 | 0 | 2 |
| 9 universalism | 1 | 5 | 5 | 5 | 3 | 5 | 5 | 5 | 2 | 0 |

The empirical-confusion pairs are `(conformity, benevolence)`, `(conformity, hedonism)`, and `(benevolence, hedonism)`. The "all neutral" control replaces every off-diagonal entry with 5. The randomized control shuffles the 45 upper-triangle relation types while preserving their counts, mirrors the result to keep symmetry, and fixes the diagonal at 0. Its relation-shuffle RNG seed is 42.

## 4. Seeds and training configuration

The primary seed is 42. The code seeds Python `random`, NumPy, PyTorch CPU and all CUDA devices, and sets cuDNN deterministic mode with benchmarking disabled. It does not enable `torch.use_deterministic_algorithms`, so exact bitwise reproducibility across hardware/software versions is not guaranteed. In full mode the five CV folds use `StratifiedKFold(shuffle=True, random_state=42)`; fold model seeds are 43–47 and the training-augmentation seeds are 1043–1047. Selection and final model seed is 42; their augmentation seeds are 143 and 244 respectively.

The primary entry point uses `bert-base-uncased`, max length 128, batch size 8, up to 8 epochs, AdamW, gradient clipping at 1.0, linear warmup over 10% of training steps, and no early-stopping patience (the best validation macro-F1 epoch is selected). The final fit trains on the complete outer training pool for the selected epoch count. Other configured components include a weighted replacement sampler, synthetic minority-text augmentation, FGM embedding perturbation, focal loss (`alpha=0.25`, `gamma=1.5`), supervised contrastive loss (temperature 0.10), a target-similarity regularizer, semantic label prototypes, label-wise cross-attention, the higher-order auxiliary head, and sample-adaptive fusion. Their constants and feature switches are specified in `KGRV-former_model/Model-KGRV-former.py`.

The current checked-in training script **does not run hyperparameter optimization**. It loads a fixed configuration recorded as `fixed_previous_pso_config_no_search`:

| Parameter | Applied value |
|---|---:|
| learning rate | 0.00005 |
| weight decay | 0.010984 |
| dropout | 0.084418 |
| GAT dropout | 0.270805 |
| contrastive weight | 0.046682 |
| value-regularization weight | 0.024336 |
| graph-mix initialization | 0.117678 |
| FGM epsilon | 0.204652 |
| logit-scale initialization | 11.707882 |

The source retains PSO settings from the previous search: swarm size 4, 3 iterations, inertia `w=0.72`, `c1=c2=1.49`; search ranges are learning rate `[1e-5,5e-5]`, weight decay `[0,0.03]`, dropout `[0.05,0.20]`, GAT dropout `[0.10,0.30]`, contrastive weight `[0,0.08]`, value-regularization weight `[0,0.05]`, graph-mix initialization `[0.05,0.30]`, FGM epsilon `[0.15,0.60]`, and logit-scale initialization `[6,14]`. The original PSO implementation, optimization trace, initialization/particle history, and selection logs are not present in the repository. Therefore the selected configuration is reproducible, but the optimization that selected it is not independently reproducible from the checked-in materials.

## 5. Environment and primary run

The reported environment is Ubuntu 22.04, Python 3.12, PyTorch 2.5.1, CUDA 12.4, NVIDIA RTX 4090 (24 GB), Intel Xeon Gold 6430, and 120 GB RAM. Install the pinned package set from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

The source default `DATA_PATH` is an author-machine absolute path. Always override it with the checked-in CSV using `--data_path`. Full mode reproduces the primary protocol; use a separate output directory for each run:

```bash
DATA='KGRV-Former_Ablation-runs/Independent-seeds-&-robutnesss-experiments/KGRV-Former-run-computational-&-fusion_analysis/AmazonHVV.csv'
python KGRV-former_model/Model-KGRV-former.py \
  --mode full --seed 42 --data_path "$DATA" \
  --output_dir outputs/kgrv_full_seed42
```

Use `--mode quick` only when intentionally reproducing quick-mode controls: it omits CV and changes the selection validation fraction to 10%. The model and tokenizer are downloaded from Hugging Face as `bert-base-uncased`; the repository does not pin a Hub commit SHA.

## 6. Baselines

### HiAGM-LA and Contrastive-HTC

The implementations, split manifests, package-specific requirements, exact run scripts, output files, and upstream references are documented in [`Contemparay-baselines/hiagm_la-&-contrastive-htc_Baselines/README.md`](KGRV-Former_Ablation-runs/Independent-seeds-&-robutnesss-experiments/Contemparay-baselines/hiagm_la-&-contrastive-htc_Baselines/README.md). From that directory, install each baseline's requirements, prepare the fixed split, download GloVe for HiAGM-LA, then run:

```bash
bash run_hiagm.sh
bash run_contrastive_htc.sh
```

The scripts encode the seeds and training parameters. HiAGM-LA uses seed 2019 and GloVe; Contrastive-HTC uses seed 3 and BERT. Both use the saved baseline-specific split, train without a final refit, and select checkpoints on validation data. The split differs from KGRV-Former, as detailed in Section 1.

### Controlled BERT

The matched-training controlled BERT implementation is `KGRV-Former-run-computational-&-fusion_analysis/model_files/controlled/controlled_bert_matched_training_WITH_COMPUTE_METRICS.py`. Run it on the KGRV-Former split and with the same mode when making a direct controlled comparison:

```bash
python 'KGRV-Former_Ablation-runs/Independent-seeds-&-robutnesss-experiments/KGRV-Former-run-computational-&-fusion_analysis/model_files/controlled/controlled_bert_matched_training_WITH_COMPUTE_METRICS.py' \
  --mode full --seed 42 --data_path "$DATA" \
  --output_dir outputs/controlled_bert_full_seed42
```

Its default data path is also author-machine-specific; pass `--data_path` as above.

### Knowledge Graph-HTC

**Status: excluded from the reproducible AmazonHVV baseline set.** The `Contemparay-baselines/Knowledge Graph-HTC/` folder contains an upstream-style K-HTC implementation configured for the WOS hierarchy (141 classes), plus archived `khtc_seed0-results_leafargmax` outputs. The implementation expects preprocessed train/validation/test JSON, label-name token/concept inputs, label-relation edges, ConceptNet-derived concepts, and entity embeddings. The repository does not include those inputs, their generators, an AmazonHVV-to-K-HTC hierarchy adaptation, or a split manifest matching those archived results,beacuse the size if these fodlers and files is more then the specified size accepted by the github repository. It therefore has no supported AmazonHVV reproduction command in this repository.

## 7. Ablations

The seed-42 ablation scripts are self-contained variants under `KGRV-Former_Ablation-runs/Seed-42-ablation-runs/`. Each accepts the same `--data_path`, `--mode`, `--seed`, and `--output_dir` options as the main entry point. Use the script shown in the table and a unique output directory:

| Ablation | Script (repository-root-relative) | Mode | Change |
|---|---|---|---|
| All-neutral relations | `KGRV-Former_Ablation-runs/Seed-42-ablation-runs/KGRV-former_all_neutral_relations/KGRV-former_all_neutral_relations.py` | quick | Replaces off-diagonal relation types with neutral. |
| Randomized relations | `KGRV-Former_Ablation-runs/Seed-42-ablation-runs/KGRV-former_randomized_relations_seed42/KGRV-former_randomized_relations.py` | quick | Shuffles relation types with relation seed 42 while preserving type counts and symmetry. |
| Without structure regularization | `KGRV-Former_Ablation-runs/Seed-42-ablation-runs/KGRV-former_without_Structure_regularization/KGRV-former_without_structure_regularization.py` | quick | Disables target-structure regularization. |
| Without higher-order branch | `KGRV-Former_Ablation-runs/Seed-42-ablation-runs/KGRV-former_without_higher_order_branch/KGRV-former_without_higher_order_branch.py` | quick | Removes higher-order auxiliary supervision/logit branch. |
| Without label-conditioned attention | `KGRV-Former_Ablation-runs/Seed-42-ablation-runs/KGRV-former_without_label_conditioned_attention/KGRV-former_without_label_conditioned_attention.py` | quick | Disables label-wise cross-attention. |
| Without relational Transformer | `KGRV-Former_Ablation-runs/Seed-42-ablation-runs/KGRV-former_without_relational_transformer_FIXED/KGRV-former_without_relational_transformer.py` | quick | Removes relation-biased label Transformer. |
| Without sample-adaptive fusion | `KGRV-Former_Ablation-runs/Seed-42-ablation-runs/KGRV-former_without_sample_adaptive_fusion/KGRV-former_without_sample_adaptive_fusion.py` | quick | Disables sample-adaptive logit fusion. |
| Without semantic label knowledge | `KGRV-Former_Ablation-runs/Seed-42-ablation-runs/KGRV-former_without_semantic label knowledge/KGRV-former_without_semantic label knowledge.py` | full | Disables semantic label-prototype knowledge. |

For each entry, run:

```bash
SCRIPT='path/from/the/table.py'
NAME='short_unique_run_name'
MODE='quick' # use full for the final row
python "$SCRIPT" --mode "$MODE" --seed 42 --data_path "$DATA" \
  --output_dir "outputs/ablations/$NAME"
```

All use the fixed configuration in Section 4. Seven variants use quick mode (10% selection validation, no CV); the semantic-label-knowledge ablation uses full mode (15% validation and five-fold CV). Although these runs share the same held-out test partition, their model-selection protocols are not identical; preserve this distinction when comparing scores. Existing `summary.json`, history, and classification-report artifacts are stored beside each script.

## 8. Repeated-seed stability experiment

The five-seed analysis is defined by `kgrv_former_minority-class-stabilty_5seeds/experiment_manifest.json` and `KGRV_Former_Repeated_5Seeds.py`. It fixes the data split at seed 42 and repeats model training at seeds 42, 43, 44, 45, and 46 in full mode, with batch size 8, maximum 8 epochs, maximum length 128, weighted sampling, synthetic augmentation, and FGM. CV is run once. Per-class bootstrap intervals use 5,000 class-stratified percentile bootstrap replicates; across-seed summaries are descriptive and no p-values are computed. The manifest contains the exact train/test row indices; per-seed run artifacts are under `runs/seed_42` through `runs/seed_46`. The script's saved manifest and summaries are the authoritative record of this experiment's settings.

Run it from the repository root with the same original CSV:

```bash
python 'KGRV-Former_Ablation-runs/Independent-seeds-&-robutnesss-experiments/kgrv_former_minority-class-stabilty_5seeds/KGRV_Former_Repeated_5Seeds.py' \
  --mode full --seed 42 --seeds 42,43,44,45,46 \
  --data_path "$DATA" --output_dir outputs/minority_stability_5seeds
```

### Sanitized-data sensitivity experiment

`KGRV-Former-sanitized-dataset-experiment/Model-KGRV-former_R2-03_sanitized.py` performs deduplication before the same full KGRV-Former training protocol. It removes 918 raw exact duplicates, 242 additional normalized exact duplicates, and 275 near-duplicate rows (1,435 total). Near duplicates are grouped by complete-link character TF-IDF cosine similarity with threshold 0.95, character n-grams 3–5, and minimum review length 40 characters and 8 tokens. Within a duplicate group, the majority normalized label is retained; ties use the earliest original row among tied labels. The resulting checked-in dataset is `kgrv_former_sanitized-results/sanitized_dataset.csv` (9,705 rows; SHA-256 `4bd352dedb798773018c5c8c6b136a895125d625e92eb40e331889fef263c063`).

Run the sanitizer and its full training experiment from the repository root:

```bash
python 'KGRV-Former_Ablation-runs/Independent-seeds-&-robutnesss-experiments/KGRV-Former-sanitized-dataset-experiment/Model-KGRV-former_R2-03_sanitized.py' \
  --mode full --seed 42 --data_path "$DATA" \
  --output_dir outputs/kgrv_sanitized_full_seed42
```

The script writes its sanitized CSV and sanitization audit into the output directory before training. Unlike the primary raw-data experiment, the sanitized experiment does not check in a separate row-index split manifest; its fixed seed and ordered sanitized output determine those splits.

## 9. Remaining reproducibility limits
- Extra validation, paired-statistics, and compute/fusion-analysis artifacts have their own scripts and result folders under `KGRV-Former_Ablation-runs/Independent-seeds-&-robutnesss-experiments/`; they are distinct from the main baselines and the architectural/data-sensitivity ablations documented here. Use their local manifests and run metadata rather than assuming they share the primary protocol.
