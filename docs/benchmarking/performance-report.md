# Performance report — synthetic_v1 (2026-10-04)

Only measured values. Environment: Linux 5.10 x86_64 VM, Python 3.12.14,
CPU-only, single thread. Dataset: 160 synthetic samples (seed 2026, four
condition blocks of 40). Config: `configs/benchmark.yaml` (classical
detector + template OCR, defaults).

| Metric | Value |
|---|---|
| Detection precision | 0.5909 |
| Detection recall | 0.65 |
| Detection AP@0.5 | 0.4555 |
| OCR exact match (top-1) | 0.075 |
| OCR char accuracy | 0.1958 |
| OCR normalised edit distance | 0.7694 |
| End-to-end exact match | 0.075 |
| Failure rate (no reading) | 0.64375 |
| Latency mean | 24.59 ms |
| Latency p50 / p95 | 21.79 / 53.29 ms |
| Throughput | 40.67 fps |
| Engine load+warmup | 138 ms |

Per-condition exact match: day 17.5% (7/40) · angled 7.5% (3/40) ·
night 2.5% (1/40) · blur 2.5% (1/40).

Interpretation and honest caveats: synthetic font overlap, single-stroke
confusions dominate OCR errors, detection misses concentrate on
heavily-degraded blocks. Full JSON: `benchmarks/results/synthetic_v1/`.
