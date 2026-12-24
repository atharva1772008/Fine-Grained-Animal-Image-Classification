# Archive

This folder preserves files that are no longer part of the maintained
architecture layout. Nothing here was deleted.

## `legacy_scripts/`

Superseded or ad-hoc scripts kept for reference:

- `train_resnet.py`, `train_finetune.py`, `evaluate_model.py`,
  `resnet_data_loader.py` — the earlier ResNet18 experiment that used a
  random split over images discovered on disk instead of the official
  `trainval.txt` annotations. Its checkpoints and results are preserved in
  `results/resnet18/` (`resnet18_best.pth`, `resnet18_finetuned_best.pth`,
  `resnet18_history.csv`, `resnet18_finetuned_history.csv`, and
  `evaluation/`). The maintained pipeline is `models/resnet18/train.py`
  and `models/resnet18/evaluate.py`.
- `analyze_errors.py`, `visualize_top_errors.py` — error-analysis helpers
  whose functionality is now included in `models/resnet18/evaluate.py`.
- `audit_dataset.py`, `prepare_dataset.py` — early dataset diagnostics.
- `test_dataloader.py`, `test_model.py`, `test_prediction.py` — early
  sanity-check scripts; equivalent checks are available via the model
  `inference.py` entrypoints and `evaluate.py` scripts.
- `data_loader.py` — compatibility wrapper; the loader now lives in
  `src/dataset.py`.

All scripts have been updated to point at the reorganized imports and paths
where applicable. They are not required to run the maintained project.

## `artifacts/`

Root-level architecture diagrams and PDFs that were moved out of the project
root to keep it clean (`resnet18_architecture`, `resnet18_architecture.png`,
`resnet18_output.pdf`).
