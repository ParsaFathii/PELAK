# Benchmark methodology

Reproducibility contract — every published number follows it.

## Dataset

`benchmarks/datasets/synthetic_v1` — 160 deterministic samples
(seed 2026) built by `scripts/build_benchmark_dataset.py` in four
**honestly-labelled condition blocks** (40 each):

| Condition | Degradation profile |
|---|---|
| day | no perspective, ≤0.8px blur, mild noise, ≤3° rotation |
| angled | full perspective (0.34 max), ≤8° rotation |
| night | night rendering (0.42 brightness), σ=9 noise |
| blur | ≤2.6px blur, σ=6 noise |

**Synthetic ≠ real world.** The generator and the template OCR share the
Vazirmatn font, so absolute numbers are optimistic; condition ordering is
the meaningful signal. Real-world benchmarking needs a legally
redistributable dataset (ROADMAP).

## Protocol

```bash
pelak benchmark --config configs/benchmark.yaml --output benchmarks/results/<run>
```

- Detection: greedy IoU matching at 0.5, precision/recall/AP (all-points).
- OCR: exact match, per-char accuracy, normalised edit distance — top-1
  reading (results are ranked valid-first, then confidence).
- End-to-end: full canonical string equality.
- Runtime: wall-clock per `predict_array`, percentiles + fps; environment
  recorded (python/OS/CPU class).

## Publishing rules

1. Never update a recorded result in place — add a new run directory.
2. Environment + seed + config travel with every results.json.
3. "Not yet benchmarked" beats an invented number (spec §4).
