# Synthetic dataset generator

```bash
pelak dataset generate-synthetic mydata --count 200 --seed 7 --night-prob 0.2
```

Writes PNG images plus a `labels.json` with per-sample quads, plate strings,
types and condition tags. Same seed, same dataset — everywhere, on every
machine, which is what makes the benchmark reproducible.

## What it renders

Plate layout follows the national design — blue identity strip with the flag
and I.R.IRAN, a `NN L NNN` body, and the province code box — composited onto
varied backgrounds with condition blocks: day, angled (perspective warp),
night (brightness/contrast crush), blur (motion + gaussian).

## What it is not

- Not a pixel-exact replica of the official government design. Close enough
  to exercise the pipeline, not close enough to train a production model.
- Not a substitute for real photographs when you want to know how the system
  performs in the field. The glyph font is Vazirmatn, the official plate font
  is not, so OCR scores on synthetic data come out optimistic (the benchmark
  [notes](benchmarking.md) cover this in detail).
- Not licensed for anything beyond testing your code. It's generated data;
  use it for CI, demos and regressions.

## Real data

There is no open, redistributable Iranian plate dataset that I know of —
every public collection has unclear licensing or scraping provenance. That's
why none ships with the repo. If you have legally usable data, drop it in
the same `labels.json` format and the benchmark runner will pick it up.
