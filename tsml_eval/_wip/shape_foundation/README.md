# Pretrained shape foundation models

Wrappers so that UniShape and VQShape can be compared with STRIDE. The networks and
weights are the authors' own; the training and test protocol is ours.

| | UniShape (AAAI 2026) | VQShape (NeurIPS 2024) |
|---|---|---|
| Registered as | `UniShape` | `VQShape` (tokens), `VQShape-Hist` (code counts) |
| Collections | UCR only (univariate) | UCR and Multiverse |
| Use of the weights | fine-tunes everything, five models | frozen, linear classifier |
| Pretrained on | UCR and UEA train splits, eight others | UEA train splits |
| Licence | none stated: do not copy the code here | MIT |

## Only resample 0 is a clean test

Both models saw the original train splits in pretraining. Any other resample puts some
of those cases in the test set, so results on resamples 1 to 29 would be inflated. Report
resample 0 only, against other classifiers on resample 0. Even there, the models have
seen each problem's training series before (UniShape with 10% of the labels), so they
are not zero-shot results. VQShape has not seen most UCR problems, but the two archives
share some sources.

## Differences from the published protocol

Expect lower figures than the papers.

* VQShape's `benchmarks/mtsc.py` picks weight decay, dropout and the best epoch on the test
  set by default. We use five-fold cross-validation on the training data and the last epoch.
* `unishape_finetune.py` takes window and batch size for each UCR problem from a table with
  no stated selection rule. We use the script's defaults (window 4, batch 512) everywhere,
  with smaller batches for long series.
* The UniShape script passes test labels to `forward`, which moves the class prototypes
  used in later training epochs. We never pass test labels.

## Files

`SHAPE_FM_DIR` holds `unishape/` (commit `78d32659`), `vqshape/` (commit `24fc5074`) and
`vqshape/checkpoints/uea_dim512_codebook512/VQShape.ckpt` (release `v0.1.0-cls`), with their
checksums in `SHA256SUMS.txt`; `D:/STC-sync/shape-fm.zip` is a ready copy. Weights
are read with `weights_only=True`. Dependencies are torch and einops; the few names
UniShape takes from fastai and timm are replaced in `_external.py`.

## Run

    python <runner>/tsml_slurm.py check iridisx_shape_fms_ucr142.toml

Configs: `iridisx_shape_fms_ucr142.toml` (426 tasks) and `iridisx_shape_fms_mv66.toml`
(132 tasks). Status is in `../shapelet_transform/NEXT_EXPERIMENTS.md`.
