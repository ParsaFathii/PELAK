"""Detection metrics: precision/recall/AP at an IoU threshold."""

from __future__ import annotations

from dataclasses import dataclass

from pelak.domain.models import BBox, Detection


@dataclass(slots=True)
class DetectionMetrics:
    """Standard detection metrics over a dataset."""

    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    average_precision: float
    iou_threshold: float

    @property
    def f1(self) -> float:
        denom = self.precision + self.recall
        return 2 * self.precision * self.recall / denom if denom > 0 else 0.0


def match_detections(
    predictions: list[Detection], ground_truths: list[BBox], iou_threshold: float = 0.5
) -> tuple[int, int, int, list[tuple[float, bool]]]:
    """Greedy IoU matching used for precision/recall/AP.

    Returns (TP, FP, FN, per-prediction (score, is_tp) for AP ranking).
    """
    matched_gt: set[int] = set()
    ranked: list[tuple[float, bool]] = []

    for pred in sorted(predictions, key=lambda d: d.confidence, reverse=True):
        best_iou, best_idx = 0.0, -1
        for index, gt in enumerate(ground_truths):
            if index in matched_gt:
                continue
            iou = pred.bbox.iou(gt)
            if iou > best_iou:
                best_iou, best_idx = iou, index
        is_tp = best_iou >= iou_threshold and best_idx >= 0
        if is_tp:
            matched_gt.add(best_idx)
        ranked.append((pred.confidence, is_tp))

    tp = sum(1 for _, ok in ranked if ok)
    fp = len(ranked) - tp
    fn = len(ground_truths) - len(matched_gt)
    return tp, fp, fn, ranked


def average_precision(ranked: list[tuple[float, bool]], total_gt: int) -> float:
    """Area-under-PR-curve AP (all-points interpolation)."""
    if not ranked or total_gt == 0:
        return 0.0
    ranked = sorted(ranked, key=lambda pair: pair[0], reverse=True)
    tp_run = 0
    precision_points: list[tuple[float, float]] = []  # (recall, precision)
    for index, (_, is_tp) in enumerate(ranked, start=1):
        if is_tp:
            tp_run += 1
            precision_points.append((tp_run / total_gt, tp_run / index))
    if not precision_points:
        return 0.0
    # all-points interpolation
    ap = 0.0
    prev_recall = 0.0
    for recall, precision in precision_points:
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap


def evaluate_detection(
    predictions: list[Detection], ground_truths: list[BBox], iou_threshold: float = 0.5
) -> DetectionMetrics:
    """Precision/recall/AP for one image's detections."""
    tp, fp, fn, ranked = match_detections(predictions, ground_truths, iou_threshold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    ap = average_precision(ranked, len(ground_truths))
    return DetectionMetrics(tp, fp, fn, precision, recall, ap, iou_threshold)
