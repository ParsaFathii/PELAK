"""End-to-end metrics: full plate exact match over a dataset."""

from __future__ import annotations

from dataclasses import dataclass, field

from pelak.evaluation.ocr_metrics import OCRMetrics, evaluate_ocr


@dataclass(slots=True)
class EndToEndMetrics:
    """Full-pipeline recognition quality."""

    exact_matches: int
    total: int
    ocr: OCRMetrics
    failures: int = 0
    """Samples where no plate was read at all."""
    per_condition: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def exact_match_rate(self) -> float:
        return self.exact_matches / self.total if self.total else 0.0

    @property
    def failure_rate(self) -> float:
        return self.failures / self.total if self.total else 0.0


def evaluate_end_to_end(
    references: list[str],
    hypotheses: list[str],
    conditions: list[str] | None = None,
) -> EndToEndMetrics:
    """Exact-match accuracy + OCR quality + failure rate, optionally per condition."""
    assert len(references) == len(hypotheses)
    conditions = conditions or ["all"] * len(references)

    total = len(references)
    exact = sum(1 for r, h in zip(references, hypotheses, strict=True) if r == h)
    failures = sum(1 for h in hypotheses if not h)
    ocr = evaluate_ocr(references, hypotheses)

    per_condition: dict[str, dict[str, float]] = {}
    for reference, hypothesis, condition in zip(references, hypotheses, conditions, strict=True):
        stats = per_condition.setdefault(condition, {"total": 0, "exact": 0})
        stats["total"] += 1
        if reference == hypothesis:
            stats["exact"] += 1
    for stats in per_condition.values():
        stats["rate"] = stats["exact"] / stats["total"] if stats["total"] else 0.0

    return EndToEndMetrics(exact, total, ocr, failures, per_condition)
