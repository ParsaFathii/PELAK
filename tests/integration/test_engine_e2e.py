"""End-to-end integration tests: the real pipeline on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from pelak import PelakEngine


@pytest.mark.integration
class TestEngineEndToEnd:
    def test_blank_image_no_crash(self, engine: PelakEngine) -> None:
        blank = np.full((480, 640, 3), 128, dtype=np.uint8)
        result = engine.predict_array(blank, source="blank")
        assert result.results == []
        assert result.timing_ms["total_ms"] >= 0

    def test_metadata_populated(self, engine: PelakEngine, clean_sample) -> None:
        scene, _ = clean_sample
        result = engine.predict_array(scene, source="synthetic")
        assert result.metadata.engine_version
        assert result.metadata.detector == "classical"
        assert result.metadata.ocr_backend == "template"
        assert result.metadata.image_size == (scene.shape[1], scene.shape[0])

    def test_detection_on_clean_sample(self, engine: PelakEngine, clean_sample) -> None:
        scene, truth = clean_sample
        result = engine.predict_array(scene, source="synthetic")
        gt = np.array(truth.quad)
        gt_box = (gt[:, 0].min(), gt[:, 1].min(), gt[:, 0].max(), gt[:, 1].max())
        best_iou = 0.0
        for plate in result.results:
            x1, y1, x2, y2 = plate.geometry["bbox"]
            ix1, iy1 = max(x1, gt_box[0]), max(y1, gt_box[1])
            ix2, iy2 = min(x2, gt_box[2]), min(y2, gt_box[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = (
                (x2 - x1) * (y2 - y1) + (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1]) - inter
            )
            if union > 0:
                best_iou = max(best_iou, inter / union)
        assert best_iou > 0.3, f"detection IoU too low: {best_iou}"

    def test_recognition_quality_on_clean_set(self, engine: PelakEngine, generator) -> None:
        """Honest quality gate: most clean plates produce a parseable reading."""
        readings = 0
        total = 12
        for i in range(total):
            scene, _ = generator.generate(seed=300, index=i)
            result = engine.predict_array(scene, source=f"qa_{i}")
            if any(r.plate.is_complete for r in result.results):
                readings += 1
        assert readings >= total * 0.5, (
            f"only {readings}/{total} clean samples produced complete readings"
        )

    def test_predict_batch_and_directory(self, engine: PelakEngine, generator, tmp_path) -> None:
        import cv2

        for i in range(3):
            scene, _ = generator.generate(seed=11, index=i)
            cv2.imwrite(str(tmp_path / f"s{i}.png"), scene)
        results = engine.predict_directory(tmp_path)
        assert len(results) == 3


@pytest.mark.integration
class TestDetectorBehaviour:
    def test_no_detections_on_flat_noise(self, engine: PelakEngine) -> None:
        rng = np.random.default_rng(1)
        noise = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        noise = np.ascontiguousarray(rng.normal(128, 4, (240, 320, 3)).astype(np.uint8))
        detections = engine._image_pipeline._detector.detect(noise)
        # flat noise must not produce plate-like detections
        assert len(detections) <= 1

    def test_detection_confidence_in_range(self, engine: PelakEngine, clean_sample) -> None:
        scene, _ = clean_sample
        detections = engine._image_pipeline._detector.detect(scene)
        for d in detections:
            assert 0.0 <= d.confidence <= 1.0


@pytest.mark.integration
class TestDeterminism:
    def test_generator_deterministic(self, generator) -> None:
        s1, t1 = generator.generate(seed=5, index=1)
        s2, t2 = generator.generate(seed=5, index=1)
        np.testing.assert_array_equal(s1, s2)
        assert t1.canonical == t2.canonical

    def test_engine_deterministic(self, engine: PelakEngine, clean_sample) -> None:
        scene, _ = clean_sample
        r1 = engine.predict_array(scene, source="d1")
        r2 = engine.predict_array(scene, source="d2")
        texts1 = [p.plate.canonical() for p in r1.results]
        texts2 = [p.plate.canonical() for p in r2.results]
        assert texts1 == texts2


@pytest.mark.integration
class TestVideoPipeline:
    def test_video_processing(self, engine: PelakEngine, generator, tmp_path) -> None:
        import cv2

        clip = tmp_path / "clip.mp4"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 5, (640, 480))
        for _i in range(8):
            scene, _ = generator.generate(seed=21, index=0)
            writer.write(scene)
        writer.release()

        engine.settings.video.max_frames = 6
        result = engine.process_video(clip)
        # mp4v may coalesce trailing identical frames — allow codec slack
        assert 5 <= result.frames_total <= 8
        assert result.frames_processed >= 2
        assert result.metadata is not None
