"""Temporal voting strategies over a track's per-frame OCR reads.

Per-frame reads of the same physical plate disagree by one or two
characters; whole-string voting treats any such read as a completely
different candidate, so a single misread character wastes the whole
frame's vote. Position-wise voting recovers isolated errors and keeps
the agreement ratio honest.

Two modes, selected per run (``pelak video --vote {per-frame,track}``):

* ``per-frame`` — no temporal aggregation: the final read is the single
  highest-confidence frame read (ties broken by the earliest frame).
* ``track`` (default) — character-position-wise majority vote weighted
  by each frame's confidence, computed over the modal reading length so
  a dropped character does not shift every later position.

Both functions return ``(text, agreement)``: agreement is the
confidence-weighted share of the winning characters, averaged over
positions and rounded to 4 decimals — the same contract as the
whole-read vote it replaces.
"""

from __future__ import annotations

from collections.abc import Sequence


def char_position_vote(readings: Sequence[tuple[str, float]]) -> tuple[str, float]:
    """Confidence-weighted majority vote per character position.

    Reads shorter or longer than the modal length are pooled out before
    voting; with zero-weight reads the vote degrades to an unweighted
    one instead of crashing.
    """
    clean = [(text, max(conf, 0.0)) for text, conf in readings if text]
    if not clean:
        return "", 0.0
    total = sum(conf for _, conf in clean)
    if total <= 0:
        clean = [(text, 1.0) for text, _ in clean]
        total = float(len(clean))

    length_weights: dict[int, float] = {}
    for text, conf in clean:
        length_weights[len(text)] = length_weights.get(len(text), 0.0) + conf
    # sorted() makes the tie-break deterministic (shortest length wins).
    target_len = max(sorted(length_weights), key=lambda n: length_weights[n])
    pool = [(text, conf) for text, conf in clean if len(text) == target_len]
    pool_total = sum(conf for _, conf in pool)

    chars: list[str] = []
    shares: list[float] = []
    for position in range(target_len):
        weights: dict[str, float] = {}
        for text, conf in pool:
            weights[text[position]] = weights.get(text[position], 0.0) + conf
        # Highest weight wins; ties break to the lexicographically first
        # character so repeated runs produce identical output.
        char, weight = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        chars.append(char)
        shares.append(weight / pool_total)

    agreement = round(sum(shares) / len(shares), 4)
    return "".join(chars), agreement


def best_frame_vote(readings: Sequence[tuple[str, float]]) -> tuple[str, float]:
    """Final read = the single highest-confidence frame read.

    Agreement is the confidence-weighted share of frames whose read
    equals the winner — 1.0 means every frame agreed.
    """
    if not readings:
        return "", 0.0
    clean = [(text, max(conf, 0.0)) for text, conf in readings if text]
    if not clean:
        return "", 0.0
    total = sum(conf for _, conf in clean)
    # max() keeps the earliest of equal-confidence reads, so this is
    # deterministic without sorting the whole list.
    best_text = max(clean, key=lambda rc: rc[1])[0]
    if total <= 0:
        return best_text, round(1.0 / len(clean), 4)
    weight = sum(conf for text, conf in clean if text == best_text)
    return best_text, round(weight / total, 4)
