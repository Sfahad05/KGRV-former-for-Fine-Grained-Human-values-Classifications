# Source audit and implementation changes

## 1. Scope

The uploaded source archive was `HTC_Baselines_AutoDL(2).zip`. It contained 29 files, including the original AmazonHVV CSV, two adapted baseline projects, the common data/metric utilities, a seed-42 stratified manifest, and training scripts.

This update is a correction of that package. It does not modify KGRV-Former.

The source repositories were checked against these pinned upstream revisions:

- HiAGM: `Alibaba-NLP/HiAGM`, inspected revision `d215dc7d4de4c2eafc1fe63be3afdab34a047aa6`.
- Contrastive-HTC: `wzh9969/contrastive-htc`, inspected revision `322a7ff2d83c878534bed25bb288cf4479d00363`.

## 2. Why the previous ZIP was not compliant

The previous ZIP used the KGRV-Former seed-42 stratified 85:15 split and a second validation split, followed by final refitting on the full outer training pool. It also used seed 42 for both baselines.

Specific departures included:

- HiAGM Top-K=3 rather than the released GCNLA configuration's Top-K=1.
- HiAGM vocabulary built only from the training rows, with maximum size 60,000, rather than the original Vocab procedure (`min_freq=5`, `max_size=50,000`, pretrained GloVe vocabulary plus all train/validation/test text).
- HiAGM training used a selection/refit workflow, selected only one macro-F1 checkpoint, and applied gradient clipping.
- Contrastive-HTC used seed 42, max length 128, a standard Adam/LambdaLR substitute, gradient clipping, a single checkpoint criterion and final refitting.
- Contrastive-HTC's label embedding representation and label-to-token attention head count differed from the upstream code.

These deviations have been corrected in the new package.

## 3. Shared dataset split: original procedure with test-count adaptation

Both original WOS split scripts use the same sequence:

1. Set NumPy seed to 7.
2. Shuffle row indices.
3. `train_test_split(shuffled_ids, test_size=0.20, random_state=0)`.
4. `train_test_split(remaining_train_ids, test_size=0.20, random_state=0)`.
5. No stratification.

Sources:
- HiAGM: `data/preprocess_wos.py`.
- Contrastive-HTC: `data/WebOfScience/data_wos.py` and `data/WebOfScience/preprocess_wos.py`.

The original 20% test fraction would create 2,228 test reviews from AmazonHVV. The existing KGRV-Former experiment has 1,671 test reviews. To satisfy the user's requirement that the comparison baselines have the same held-out **sample count**, the first split fraction is changed from 0.20 to 0.15. The shuffle seed, random state, unstratified split method, and 20% validation fraction of the remaining pool are unchanged.

Result:

- Train: 7,575.
- Validation: 1,894.
- Test: 1,671

The previous seed-42 manifest is retained as `shared/reference/kgrv_split_manifest_seed42.csv` for traceability only.

## 4. Original HiAGM-LA audit and corrections

Upstream files checked:

- `models/model.py`
- `models/text_encoder.py`
- `models/multi_label_attention.py`
- `models/structure_model/graphcnn.py`
- `models/structure_model/structure_encoder.py`
- `models/embedding_layer.py`
- `train.py`
- `train_modules/trainer.py`
- `train_modules/criterions.py`
- `data_modules/vocab.py`
- `data_modules/preprocess.py`
- `data/preprocess_wos.py`
- `config/gcnla-rcv1-v2.json`

The repository provides WOS preprocessing, but the released HiAGM-LA configuration file available in the repository is `config/gcnla-rcv1-v2.json` (RCV1-V2), not a WOS-specific GCNLA configuration. Therefore, the architecture/training settings below are taken from that released GCNLA configuration and the original training code, while the WOS preprocessing/split procedure is taken from `data/preprocess_wos.py`. Final settings reproduced from the released GCNLA configuration/training code:

- Model seed: 2019.
- GloVe 6B 300d.
- BiGRU: one layer, 64 hidden units per direction.
- CNN: kernels 2/3/4, 100 filters each.
- Top-K max pooling: 1.
- Hierarchy-GCN.
- Label-wise soft attention.
- Adam, learning rate 1e-4.
- Batch size 64; evaluation batch size 512.
- Maximum 200 epochs.
- BCEWithLogitsLoss and recursive regularization penalty 1e-6.
- LR patience 5, LR decay 1.00.
- Early stopping 200.
- Separate best validation Macro-F1 and Micro-F1 checkpoints.
- Training and validation are evaluated each epoch.
- Both selected checkpoints are evaluated on the test set after training.
- No final refit.

Vocabulary construction now follows upstream `Vocab`: minimum frequency 5, maximum size 50,000, pretrained GloVe vocabulary initialization, corpus counts from train/validation/test, and appended `<PADDING>`/`<OOV>` tokens.

The CNN branch concatenation/reshape now follows the upstream `TextEncoder` + `HiAGMLA` path. With Top-K=1, three branch outputs of 100 dimensions are concatenated and reshaped into one 300-dimensional position.

Important consequence: with one position, the label-wise softmax has a single element and is therefore 1.0. This is a consequence of preserving the released GCNLA Top-K=1 setting, not an implementation bug to be optimized away.

The strict upstream hierarchy builder assumes a tree. The AmazonHVV Schwartz taxonomy is a DAG because hedonism has two parents. The original GCN gated message-passing equations are retained, while the adjacency matrices are constructed directly for the DAG. One source-level initialization defect is handled explicitly: the inspected upstream `graphcnn.py` creates `out_bias_gate` as an uninitialized tensor but does not include it in `reset_parameters`; this adapter initializes that gate bias to zero for deterministic, finite initialization. The architecture and equations are unchanged, but this safety correction must be disclosed.

For the ten-class task, the original hierarchical BCE objective is retained over 14 parent/leaf nodes. The final evaluation uses argmax over ten leaf logits. The validation Macro-F1 and Micro-F1 used for checkpoint selection are adapted to this single-label leaf task; for single-label multiclass classification, Micro-F1 equals accuracy.

## 5. Original Contrastive-HTC / HGCLR audit and corrections

Upstream files checked:

- `model/contrast.py`
- `model/graph.py`
- `model/optim.py`
- `train.py`
- `test.py`
- `data/WebOfScience/data_wos.py`
- `data/WebOfScience/preprocess_wos.py`

Final settings reproduced from the repository's WOS defaults:

- Model seed: 3.
- BERT-base-uncased.
- Graphormer path, one graph layer.
- Graphormer self-attention uses BERT's 12 attention heads.
- Final label-to-token cross-attention uses 8 heads.
- Maximum token length: 512.
- Batch size: 12.
- Original repository custom Adam + ScheduledOptim.
- Learning rate 3e-5.
- Warmup 2,000 steps followed by constant learning rate.
- Maximum 1,000 epochs.
- Early stopping after 6 epochs without either validation Macro-F1 or Micro-F1 improvement.
- Contrastive coefficient 1.0.
- Gumbel temperature 1.0.
- Token selection threshold 0.02.
- NT-Xent temperature 1.0.
- Separate best validation Macro-F1 and Micro-F1 checkpoints.
- Test is evaluated separately after training.
- No final refit.
- No gradient clipping.

The original implementation uses a custom BERT implementation with an `embedding_weight` argument. The current project uses the Hugging Face BERT API and applies the mask to raw word embeddings before BERT adds token-type and position embeddings, LayerNorm, and dropout. The original label embedding path uses the full BERT embedding module (word + position + token-type embedding, normalization and dropout); this has been restored in the adapter.

The original final label-to-token cross-attention uses 8 heads; this has been restored. The Graphormer self-attention retains the BERT configuration's 12 heads. NT-Xent temperature remains 1.0 and is independent of the Gumbel temperature.

The upstream hierarchy preprocessing assumes a single-parent tree. The Schwartz hierarchy is a DAG. The adapter constructs deterministic shortest paths to the nearest common ancestor, excluding that ancestor from the path-node bias, and uses a virtual root to connect the four higher-order groups. The virtual root is not an output label.

The original hierarchical BCE objective is retained over 14 parent/leaf targets. Both parent targets for hedonism are 1.0 in the hierarchical target vector because both parent labels apply. The graph-edge priors for hedonism remain 0.5/0.5. Final evaluation and validation checkpoint selection use the ten leaf classes only.

## 6. Remaining compatibility qualification

The Contrastive-HTC implementation is a modern Hugging Face API port of the original GRAPHORMER branch, not a byte-for-byte checkout of the original legacy environment. The original custom optimizer is included. The Fairseq indexed dataset layer is replaced by an in-memory AmazonHVV data adapter. The architecture's core BERT/Graphormer/token-selection/two-view/NT-Xent sequence is retained.

Similarly, HiAGM is a dataset-adapted implementation of the original equations and configuration, not an unmodified upstream project directory. The necessary taxonomy and data interfaces are adapted to AmazonHVV.

Do not describe these projects as untouched upstream reproductions. Describe them as faithful dataset adaptations of the original methods, with the explicit split-fraction adjustment and DAG/single-label adapters disclosed.


