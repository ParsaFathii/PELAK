"""Benchmark runner: the single entry point for reproducible measurement.

Everything reported by this module is MEASURED — no estimated or aspirational
numbers. The methodology is documented in `docs/benchmarking/methodology.md`.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from rich.console import Console
from rich.table import Table

from pelak.domain.models import BBox, Detection
from pelak.evaluation.detection_metrics import (
    DetectionMetrics,
    match_detections,
)
from pelak.evaluation.end_to_end import EndToEndMetrics, evaluate_end_to_end
from pelak.evaluation.ocr_metrics import evaluate_ocr
from pelak.exceptions import ConfigurationError
from pelak.inference.predictor import PelakEngine
from pelak.logging import get_logger
from pelak.utils.io import read_image
from pelak.version import get_version

logger = get_logger("benchmark")


@dataclass(slots=True)
class BenchmarkSettings:
    """Where to read data and how to evaluate it."""

    dataset_dir: str = "benchmarks/datasets/synthetic_v1"
    iou_threshold: float = 0.5
    max_samples: int = 0
    engine_config: str | None = None

    @classmethod
    def from_yaml(cls, path: Path) -> BenchmarkSettings:
        with Path(path).open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass(slots=True)
class RuntimeMetrics:
    """Measured runtime performance."""

    model_load_ms: float
    latency_ms: list[float] = field(default_factory=list)

    @property
    def mean_ms(self) -> float:
        return statistics.fmean(self.latency_ms) if self.latency_ms else 0.0

    @property
    def p50_ms(self) -> float:
        return self._percentile(50)

    @property
    def p95_ms(self) -> float:
        return self._percentile(95)

    def _percentile(self, pct: float) -> float:
        if not self.latency_ms:
            return 0.0
        return float(np.percentile(np.asarray(self.latency_ms), pct))

    @property
    def fps(self) -> float:
        return 1000.0 / self.mean_ms if self.mean_ms > 0 else 0.0


class BenchmarkRunner:
    """Runs the engine over a labelled dataset and produces a report."""

    def __init__(self, settings: BenchmarkSettings) -> None:
        self._settings = settings

    def run(self) -> BenchmarkReport:
        t0 = time.perf_counter()
        engine = PelakEngine.from_config(self._settings.engine_config)
        load_ms = (time.perf_counter() - t0) * 1000.0
        runtime = RuntimeMetrics(model_load_ms=round(load_ms, 2))

        dataset = self._load_dataset()
        if not dataset:
            msg = f"Benchmark dataset not found: {self._settings.dataset_dir}"
            raise ConfigurationError(
                msg,
                hint="Generate one: pelak dataset generate-synthetic benchmarks/datasets/synthetic_v1",  # noqa: E501
            )

        references: list[str] = []
        hypotheses: list[str] = []
        conditions: list[str] = []
        detection_tp = detection_fp = detection_fn = 0
        detection_scores: list[tuple[float, bool]] = []
        total_gt = 0

        for item in dataset:
            image_path = Path(self._settings.dataset_dir) / str(item["file"])
            image = read_image(image_path)
            t1 = time.perf_counter()
            result = engine.predict_array(image, source=str(item["file"]))
            runtime.latency_ms.append(round((time.perf_counter() - t1) * 1000.0, 2))

            gt_quad = np.asarray(item["quad"], dtype=np.float32)
            gt_box = BBox(
                float(gt_quad[:, 0].min()),
                float(gt_quad[:, 1].min()),
                float(gt_quad[:, 0].max()),
                float(gt_quad[:, 1].max()),
            )
            preds = [
                Detection(bbox=BBox(*p.geometry["bbox"]), confidence=p.confidence.detection)
                for p in result.results
            ]
            tp, fp, fn, ranked = match_detections(preds, [gt_box], self._settings.iou_threshold)
            detection_tp += tp
            detection_fp += fp
            detection_fn += fn
            detection_scores.extend(ranked)
            total_gt += 1

            reference = (
                f"{item['two_digit']}{item['letter']}{item['three_digit']}-{item['province_code']}"
            )
            references.append(reference)
            best = ""
            if result.results:
                best = result.results[0].plate.canonical()
            hypotheses.append(best)
            conditions.append(str(item.get("condition", "default")))

        precision = (
            detection_tp / (detection_tp + detection_fp) if detection_tp + detection_fp else 0.0
        )
        recall = (
            detection_tp / (detection_tp + detection_fn) if detection_tp + detection_fn else 0.0
        )
        from pelak.evaluation.detection_metrics import average_precision

        detection = DetectionMetrics(
            detection_tp,
            detection_fp,
            detection_fn,
            round(precision, 4),
            round(recall, 4),
            round(average_precision(detection_scores, total_gt), 4),
            self._settings.iou_threshold,
        )
        ocr = evaluate_ocr(references, hypotheses)
        e2e = evaluate_end_to_end(references, hypotheses, conditions)

        return BenchmarkReport(
            settings=self._settings,
            runtime=runtime,
            detection=detection,
            ocr=ocr,
            end_to_end=e2e,
            samples=len(dataset),
        )

    def _load_dataset(self) -> list[dict[str, Any]]:
        labels = Path(self._settings.dataset_dir) / "labels.json"
        if not labels.is_file():
            return []
        with labels.open(encoding="utf-8") as fh:
            doc = json.load(fh)
        items = doc.get("items", [])
        if self._settings.max_samples:
            items = items[: self._settings.max_samples]
        return items


class BenchmarkReport:
    """Aggregated, printable, serialisable benchmark results."""

    def __init__(
        self,
        *,
        settings: BenchmarkSettings,
        runtime: RuntimeMetrics,
        detection: DetectionMetrics,
        ocr: Any,
        end_to_end: EndToEndMetrics,
        samples: int,
    ) -> None:
        self.settings = settings
        self.runtime = runtime
        self.detection = detection
        self.ocr = ocr
        self.end_to_end = end_to_end
        self.samples = samples
        self.environment = _environment()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "pelak/benchmark@1",
            "pelak_version": get_version(),
            "environment": self.environment,
            "settings": {
                "dataset_dir": self.settings.dataset_dir,
                "iou_threshold": self.settings.iou_threshold,
                "engine_config": self.settings.engine_config,
            },
            "samples": self.samples,
            "detection": {
                "iou_threshold": self.detection.iou_threshold,
                "true_positives": self.detection.true_positives,
                "false_positives": self.detection.false_positives,
                "false_negatives": self.detection.false_negatives,
                "precision": self.detection.precision,
                "recall": self.detection.recall,
                "f1": round(self.detection.f1, 4),
                "average_precision": self.detection.average_precision,
            },
            "ocr": {
                "exact_match_rate": self.ocr.exact_match_rate,
                "char_accuracy": self.ocr.char_accuracy,
                "normalized_edit_distance": self.ocr.normalized_edit_distance,
            },
            "end_to_end": {
                "exact_match_rate": self.end_to_end.exact_match_rate,
                "failure_rate": self.end_to_end.failure_rate,
                "per_condition": self.end_to_end.per_condition,
            },
            "runtime": {
                "model_load_ms": self.runtime.model_load_ms,
                "latency_mean_ms": round(self.runtime.mean_ms, 2),
                "latency_p50_ms": round(self.runtime.p50_ms, 2),
                "latency_p95_ms": round(self.runtime.p95_ms, 2),
                "fps": round(self.runtime.fps, 2),
            },
        }

    def print(self, console: Console) -> None:
        table = Table(title=f"Pelak benchmark — {self.samples} samples")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right")

        table.add_row("Detection precision", f"{self.detection.precision:.4f}")
        table.add_row("Detection recall", f"{self.detection.recall:.4f}")
        table.add_row("Detection AP@0.5", f"{self.detection.average_precision:.4f}")
        table.add_row("OCR char accuracy", f"{self.ocr.char_accuracy:.4f}")
        table.add_row("OCR exact match", f"{self.ocr.exact_match_rate:.4f}")
        table.add_row("End-to-end exact match", f"{self.end_to_end.exact_match_rate:.4f}")
        table.add_row("Failure rate", f"{self.end_to_end.failure_rate:.4f}")
        table.add_row("Latency mean", f"{self.runtime.mean_ms:.1f} ms")
        table.add_row("Latency p95", f"{self.runtime.p95_ms:.1f} ms")
        table.add_row("Throughput", f"{self.runtime.fps:.2f} fps")
        console.print(table)

        env = self.environment
        console.print(
            f"[dim]cpu={env['processor'] or 'unknown'} · machine={env['machine']} · "
            f"python={env['python']} · os={env['system']}[/dim]"
        )

    def save(self, output: Path) -> None:
        output.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        (output / "results.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        lines = [
            "# Pelak benchmark report",
            "",
            f"- samples: {self.samples}",
            f"- detection P/R/AP@0.5: {self.detection.precision:.4f} / "
            f"{self.detection.recall:.4f} / {self.detection.average_precision:.4f}",
            f"- OCR char accuracy: {self.ocr.char_accuracy:.4f}",
            f"- end-to-end exact match: {self.end_to_end.exact_match_rate:.4f}",
            f"- latency mean/p95: {self.runtime.mean_ms:.1f} / {self.runtime.p95_ms:.1f} ms",
            "",
            "Full JSON: results.json",
        ]
        (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _environment() -> dict[str, str]:
    try:
        cpu = platform.processor() or "unknown"
    except Exception:
        cpu = "unknown"
    return {
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": cpu,
    }
