# Verification report

## Package and data

- Original uploaded archive extracted successfully.
- Original `AmazonHVV.csv` verified: 11,140 rows and ten labels.
- Dataset SHA256: `fecbf2578fc0754be424f4882aed8d7eeb73af1bcb3382676258c4f4da6e090e`.
- New baseline split manifest generated and reloaded successfully.
- Counts verified: 7,575 train / 1,894 validation / 1,671 test.
- No stratification and no deduplication.
- Test count matches the 1,671-row KGRV-Former reference manifest included in the uploaded archive.

## Source and configuration checks

- HiAGM Top-K=1 enforced.
- HiAGM seed 2019 enforced by default.
- Contrastive-HTC seed 3 enforced by default.
- Contrastive-HTC max sequence length 512 enforced.
- Original Contrastive-HTC custom Adam and ScheduledOptim included.
- Original train/validation checkpoint workflows restored.
- No final refitting in either baseline.
- Test is not used for checkpoint selection.
- Both baselines retain 14-node hierarchical BCE supervision and use argmax over ten leaf classes for final evaluation.

## Executed checks

- Python `compileall`: PASS.
- `prepare_split.py`: PASS.
- `smoke_test.py`: PASS.
- HiAGM training CLI `--help`: PASS.
- Contrastive-HTC training CLI `--help`: PASS.
- Contrastive-HTC test CLI `--help`: PASS.
- HiAGM dataset split / missing-GloVe dry check: PASS.
- Contrastive-HTC dataset/split dry check: PASS.
- HiAGM model Top-K=1 forward/backward smoke test: PASS.
- HiAGM GloVe vocabulary builder tested using a small synthetic GloVe file: PASS.
- HGCLR Graphormer and NT-Xent component smoke tests: PASS.
- Full two-view Contrastive-HTC forward/backward path tested with a lightweight mock BERT API: PASS.
- Archive SHA256 manifest and ZIP integrity: verified during packaging.

## Not executed

- Full training on the AutoDL RTX 4090.
- Actual download/load of GloVe 6B 300d.
- Actual download/load of `bert-base-uncased` using Hugging Face Transformers.

The build environment used for these checks did not have Transformers installed and did not expose a CUDA GPU. Therefore, the source and CPU-level shape/gradient checks passed, but the final server-side dependency and GPU smoke tests must still be run on AutoDL before launching long experiments.
