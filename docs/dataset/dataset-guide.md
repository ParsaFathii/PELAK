# Dataset guide

## What ships

- `samples/` — 12 deterministic synthetic images + labels (legal to
  redistribute: generated pixels + bundled OFL font).
- `benchmarks/datasets/synthetic_v1/` — the benchmark set (160 images,
  four honestly-labelled condition blocks). Regenerate with
  `scripts/build_benchmark_dataset.py` (deterministic seed).

## Provenance rules (spec §114)

Every redistributed image must have documented provenance and usage rights.
When in doubt — synthetic. No random internet images, ever.

## Generator

```bash
pelak dataset generate-synthetic OUTPUT --count N --seed S --night-prob P
```

16 documented degradation knobs (perspective, blur, noise, night, shadow,
dirt, JPEG…). Same (seed, index) ⇒ byte-identical output — the property
that makes regression testing reliable.

The generator is explicitly **not** a substitute for a real benchmark
dataset (it cannot model real font/rendering/lighting diversity).
