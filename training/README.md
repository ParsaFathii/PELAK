# Training infrastructure

Reusable scaffolding for the documented upgrade path: a trained detector
and a trained OCR model. Nothing here is trained yet — no dataset with
clear redistribution rights was available at bootstrap, and no results are
claimed.

## Layout

```text
training/
├── configs/       # experiment configurations (documented format below)
├── scripts/       # train/export helpers (wrappers, not magic)
└── experiments/   # one directory per experiment (gitignored artifacts)
```

## Experiment naming

`YYYYMMDD-<model>-<dataset>-<seq>` — e.g. `20261004-yolov8n-pelak-syn-001`.

## Dataset format

YOLO detection format (images + txt boxes) + a `dataset.yaml`.
The synthetic generator's labels can be converted with
`training/scripts/prepare_yolo_dataset.py`.

## Reproducibility contract

Every experiment records: date, model, dataset (version + seed), config,
seed, metrics, notes — in `experiments/<name>/experiment.yaml`. Checkpoints
and artifacts stay out of git.
