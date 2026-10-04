"""Detection/OCR metric tests — correctness of the measurement itself."""

from __future__ import annotations

from pelak.domain.models import BBox, Detection
from pelak.evaluation.detection_metrics import (
    average_precision,
    evaluate_detection,
    match_detections,
)
from pelak.evaluation.ocr_metrics import (
    character_accuracy,
    evaluate_ocr,
    levenshtein,
    normalized_edit_distance,
)


def _det(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> Detection:
    return Detection(bbox=BBox(x1, y1, x2, y2), confidence=conf)


class TestDetectionMetrics:
    def test_perfect_match(self) -> None:
        metrics = evaluate_detection([_det(0, 0, 100, 30)], [BBox(0, 0, 100, 30)])
        assert metrics.precision == 1.0
        assert metrics.recall == 1.0
        assert metrics.f1 == 1.0

    def test_miss_and_false_positive(self) -> None:
        metrics = evaluate_detection([_det(500, 500, 600, 530)], [BBox(0, 0, 100, 30)])
        assert metrics.true_positives == 0
        assert metrics.false_positives == 1
        assert metrics.false_negatives == 1

    def test_iou_boundary(self) -> None:
        # IoU = 40/100 = 0.4 < 0.5 → not a match
        metrics = evaluate_detection([_det(0, 0, 100, 30)], [BBox(0, 0, 40, 30)])
        assert metrics.true_positives == 0

    def test_iou_just_above_boundary(self) -> None:
        # IoU = 51/100 = 0.51 ≥ 0.5 → match
        metrics = evaluate_detection([_det(0, 0, 100, 30)], [BBox(0, 0, 51, 30)])
        assert metrics.true_positives == 1

    def test_greedy_prefers_higher_confidence(self) -> None:
        preds = [_det(0, 0, 100, 30, conf=0.6), _det(5, 0, 105, 30, conf=0.9)]
        tp, fp, _, ranked = match_detections(preds, [BBox(0, 0, 100, 30)])
        assert tp == 1
        assert fp == 1
        # the higher-confidence one must be the TP
        assert any(conf >= 0.9 and ok for conf, ok in ranked)

    def test_ap_perfect_ranking(self) -> None:
        assert average_precision([(0.9, True), (0.5, False)], 1) == 1.0

    def test_ap_zero_when_no_tp(self) -> None:
        assert average_precision([(0.9, False)], 1) == 0.0


class TestOCRMetrics:
    def test_levenshtein(self) -> None:
        assert levenshtein("abc", "abc") == 0
        assert levenshtein("abc", "abd") == 1
        assert levenshtein("", "abc") == 3

    def test_ned(self) -> None:
        assert normalized_edit_distance("22ب384-11", "22ب384-11") == 0.0
        assert normalized_edit_distance("abc", "") == 1.0

    def test_character_accuracy(self) -> None:
        assert character_accuracy("12345", "12399") == 0.6

    def test_evaluate_ocr_aggregates(self) -> None:
        m = evaluate_ocr(["22ب384-11", "55ن111-22"], ["22ب384-11", "55م111-99"])
        assert m.exact_matches == 1
        assert m.total == 2
        assert m.exact_match_rate == 0.5
        assert 0.5 < m.char_accuracy < 1.0
