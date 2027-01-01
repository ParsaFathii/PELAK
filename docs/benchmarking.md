# Benchmarking

## TL;DR

The zero-dependency baseline is what it is: detection is mediocre, OCR is
weak on degraded input, and the numbers below quantify exactly how much.
The upgrade path (a trained YOLO detector + a trained OCR model) exists
because of these numbers, not despite them.

Run it yourself:

```bash
python scripts/build_benchmark_dataset.py    # 240 samples, 6 condition blocks, seed 2026
pelak benchmark --config configs/benchmark.yaml
```

## Recorded results

Linux x86_64, CPU only, Python 3.12.16, OpenCV 5.1.0 — synthetic set v1 (240
samples, seed 2026, six condition blocks). Expect small drift on other
hardware and OpenCV builds; the relative ordering between conditions is
stable.

| Metric | Value |
|---|---|
| Detection precision / recall / AP@0.5 | 0.62 / 0.70 / 0.56 |
| OCR character accuracy | 0.22 |
| End-to-end exact match | 0.10 |
| Latency mean / p95 | 25 / 54 ms |
| Throughput | 39 fps |

Exact match per condition: day 17.5% · angled 7.5% · night 2.5% · blur 2.5% ·
motion-blur 32.5% · skew 0%.

The four original blocks are byte-identical to the earlier 160-sample build
(append-only conditions, same seeds) and their per-condition numbers are
unchanged; the aggregate moved only because the two new blocks join the
average. Two v2 findings recorded as-is: the controlled skew homography
(slant/tilt up to 0.30) takes exact match to 0/40 — rectification cannot
recover it yet, which is precisely the gap this benchmark exists to expose —
and plate-local motion blur scores above day (32.5% vs 17.5%). No mechanism is
claimed for the latter; it is deterministic under seed 2026 and worth a
dedicated investigation before anyone quotes it.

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
