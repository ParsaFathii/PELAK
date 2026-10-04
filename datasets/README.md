# Datasets

## Contents

- `sources.yaml` — documented provenance of every data source used.
- `dataset.yaml` — the synthetic benchmark set descriptor.
- `scripts/` — helper scripts (dataset build).

## Rules

1. Nothing enters this tree without documented provenance and usage rights.
2. Synthetic-first: the generator produces legally safe data with
   deterministic seeds.
3. No personal vehicle images without explicit redistribution rights.

Regenerate the benchmark set: `python scripts/build_benchmark_dataset.py`
(from the repo root; deterministic for a given seed).
