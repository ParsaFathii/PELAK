# Tracking & temporal aggregation

## Design (ADR-006)

- Greedy **one-to-one IoU matching** per frame (a track is consumed once).
- Lifecycle: `tentative → confirmed` (≥ `min_observations` hits) → removed
  after `max_lost_frames` without a match.
- Every OCR reading is registered on its track with its confidence.

A ByteTrack-style motion model is deliberately absent: at the documented
sampling rates, plate motion is dominated by camera/vehicle geometry and
greedy IoU on consecutive processed frames is sufficient — while keeping the
tracker dependency-free.

## Temporal voting

```python
text, agreement = stabilised_reading(track)
# agreement = confidence-weighted share of the winning reading
```

`agreement` feeds the temporal component of the confidence aggregation:
consistently re-observed plates may recover up to +5% over their
single-frame score (capped at 1.0). A plate seen reading the same text in
many frames therefore *earns* confidence — nothing is given for free.
