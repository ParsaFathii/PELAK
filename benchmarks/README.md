# Benchmarks

- `configs/` — benchmark settings (also `configs/benchmark.yaml` at root)
- `datasets/` — generated datasets (gitignored contents; deterministic)
- `results/` — recorded runs (immutable once published; add new runs, never edit)
- `reports/` — human summaries

## Run it yourself

```bash
python scripts/build_benchmark_dataset.py          # regenerate the set (deterministic)
pelak benchmark --config configs/benchmark.yaml --output benchmarks/results/my_run
```

Methodology: [../docs/benchmarking/methodology.md](../docs/benchmarking/methodology.md)

Recorded run: `results/synthetic_v1/` (160 samples, seed 2026,
2026-10-04, CPU).
