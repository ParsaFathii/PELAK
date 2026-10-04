# Benchmarking

## TL;DR

The zero-dependency baseline is what it is: detection is mediocre, OCR is
weak on degraded input, and the numbers below quantify exactly how much.
The upgrade path (a trained YOLO detector + a trained OCR model) exists
because of these numbers, not despite them.

Run it yourself:

```bash
python scripts/build_benchmark_dataset.py    # 160 samples, 4 condition blocks, seed 2026
pelak benchmark --config configs/benchmark.yaml
```

## Recorded results

Linux x86_64, CPU only, Python 3.12, OpenCV 5.0 — synthetic set v1 (160
samples, seed 2026, four condition blocks). Expect small drift on other
hardware and OpenCV builds; the relative ordering between conditions is
stable.

| Metric | Value |
|---|---|
| Detection precision / recall / AP@0.5 | 0.59 / 0.65 / 0.46 |
| OCR character accuracy | 0.20 |
| End-to-end exact match | 0.08 |
| Latency mean / p95 | 25 / 53 ms |
| Throughput | 41 fps |

Exact match per condition: day 17.5% · angled 7.5% · night 2.5% · blur 2.5%.

## Read the numbers honestly

The synthetic generator and the template OCR both use Vazirmatn. Matching
font against itself inflates absolute OCR scores relative to photographs —
on real plates character accuracy will be lower. What the benchmark *is* good
for:

- regression testing the pipeline (same seed, same numbers, or something
  changed);
- comparing conditions against each other (angle hurts, night hurts more);
- measuring the speed/quality trade-off of config changes.

What it is not good for: quoting accuracy numbers for a production system.

## Methodology

- **Detection**: precision/recall at IoU 0.5, plus AP computed over
  confidence-ranked detections.
- **OCR**: character accuracy = mean per-character correctness against the
  ground truth string; exact match = full plate (incl. province code) correct.
- **End-to-end**: the final canonical plate string equals the label.
- **Latency**: wall-clock per frame on the full pipeline (decode excluded),
  mean and p95 over all samples.

The generator writes a `labels.json` with per-sample quads, plate text and
condition tags; the runner reads nothing else, so any dataset in the same
format can be evaluated by pointing `dataset_dir` at it.
