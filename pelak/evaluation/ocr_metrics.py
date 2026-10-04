"""OCR metrics: character accuracy, normalised edit distance, exact match."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class OCRMetrics:
    """Aggregated OCR quality over N readings."""

    exact_matches: int
    total: int
    char_accuracy: float
    normalized_edit_distance: float

    @property
    def exact_match_rate(self) -> float:
        return self.exact_matches / self.total if self.total else 0.0


def levenshtein(a: str, b: str) -> int:
    """Classic edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (ca != cb),  # substitution
                )
            )
        previous = current
    return previous[-1]


def normalized_edit_distance(a: str, b: str) -> float:
    """Edit distance normalised by the longer string length (1 = totally different)."""
    longer = max(len(a), len(b))
    if longer == 0:
        return 0.0
    return levenshtein(a, b) / longer


def character_accuracy(reference: str, hypothesis: str) -> float:
    """Per-position accuracy over the reference length."""
    if not reference:
        return 1.0 if not hypothesis else 0.0
    correct = sum(1 for a, b in zip(reference, hypothesis, strict=False) if a == b)
    return correct / len(reference)


def evaluate_ocr(references: list[str], hypotheses: list[str]) -> OCRMetrics:
    """Aggregate OCR metrics over paired sequences."""
    assert len(references) == len(hypotheses)
    total = len(references)
    exact = sum(1 for r, h in zip(references, hypotheses, strict=True) if r == h)
    char_acc = (
        sum(character_accuracy(r, h) for r, h in zip(references, hypotheses, strict=True)) / total
        if total
        else 0.0
    )
    ned = (
        sum(normalized_edit_distance(r, h) for r, h in zip(references, hypotheses, strict=True))
        / total
        if total
        else 0.0
    )
    return OCRMetrics(exact, total, round(char_acc, 4), round(ned, 4))
