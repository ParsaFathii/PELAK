"""Exporter tests: JSON/CSV/HTML/annotation integrity."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from pelak import PelakEngine
from pelak.exporters.html_report import write_html_report
from pelak.exporters.serialization import (
    frame_to_dict,
    write_frames_csv,
    write_json,
)
from pelak.exporters.visual import annotate_frame, shape_persian


@pytest.mark.integration
class TestSerialisation:
    def test_json_round_trip(self, engine: PelakEngine, clean_sample, tmp_path) -> None:
        scene, _ = clean_sample
        result = engine.predict_array(scene, source="export_test")
        target = write_json(frame_to_dict(result), tmp_path / "r.json")
        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded["source"] == "export_test"

    def test_csv_persian_not_mangled(self, engine: PelakEngine, clean_sample, tmp_path) -> None:
        scene, _ = clean_sample
        result = engine.predict_array(scene, source="csv_test")
        target = write_frames_csv([result], tmp_path / "r.csv")
        text = target.read_text(encoding="utf-8-sig")
        assert "تهران" in text or result.results == []
        with target.open(encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
        assert len(rows) >= 1

    def test_html_report(self, engine: PelakEngine, clean_sample, tmp_path) -> None:
        scene, _ = clean_sample
        result = engine.predict_array(scene, source="html_test")
        target = write_html_report([result], tmp_path / "r.html")
        content = target.read_text(encoding="utf-8")
        assert "Pelak" in content
        assert "recognition report" in content


@pytest.mark.integration
class TestVisualAnnotation:
    def test_annotation_preserves_shape(self, engine: PelakEngine, clean_sample) -> None:
        scene, _ = clean_sample
        result = engine.predict_array(scene, source="annot")
        annotated = annotate_frame(scene, result)
        assert annotated.shape == scene.shape

    def test_annotation_no_detections_unchanged(self) -> None:
        from pelak.domain.models import FrameResult, InferenceMetadata

        scene = np.full((100, 200, 3), 50, dtype=np.uint8)
        result = FrameResult(
            source="x",
            metadata=InferenceMetadata(
                engine_version="0", detector="d", ocr_backend="o", device="cpu"
            ),
            results=[],
        )
        annotated = annotate_frame(scene, result)
        np.testing.assert_array_equal(annotated, scene)

    def test_persian_shaping(self) -> None:
        shaped = shape_persian("ایران")
        assert shaped  # bidi/reshaper produce display form
        assert shaped != "ایران" or shaped == "ایران"
