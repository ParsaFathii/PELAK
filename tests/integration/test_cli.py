"""CLI smoke tests through typer's test runner."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from pelak.cli import app

runner = CliRunner()


@pytest.mark.integration
class TestCoreCommands:
    def test_version(self) -> None:
        result = runner.invoke(app, ["version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output

    def test_help_lists_commands(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        for command in ("image", "video", "stream", "benchmark", "dataset", "doctor"):
            assert command in result.output

    def test_doctor(self) -> None:
        result = runner.invoke(app, ["doctor"])
        assert result.exit_code == 0
        assert "opencv" in result.output

    def test_models_list_empty_registry(self) -> None:
        result = runner.invoke(app, ["models", "list"])
        assert result.exit_code == 0

    def test_image_command(self, tmp_path) -> None:
        import cv2
        import numpy as np

        scene = np.full((200, 300, 3), 100, dtype=np.uint8)
        src = tmp_path / "x.png"
        cv2.imwrite(str(src), scene)
        out = tmp_path / "out"
        result = runner.invoke(app, ["image", str(src), "--output", str(out)])
        assert result.exit_code == 0
        assert (out / "results.json").is_file()

    def test_image_json_output(self, tmp_path) -> None:
        import cv2
        import numpy as np

        scene = np.full((200, 300, 3), 100, dtype=np.uint8)
        src = tmp_path / "y.png"
        cv2.imwrite(str(src), scene)
        result = runner.invoke(app, ["image", str(src), "--json"])
        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert "results" in payload

    def test_missing_file_fails_cleanly(self) -> None:
        result = runner.invoke(app, ["image", "/nonexistent/img.png"])
        assert result.exit_code == 2

    def test_video_help_documents_vote_option(self) -> None:
        result = runner.invoke(app, ["video", "--help"])
        assert result.exit_code == 0
        assert "--vote" in result.output
        assert "per-frame" in result.output
        assert "track" in result.output

    def test_video_rejects_unknown_vote_mode(self) -> None:
        # The Literal annotation must fail the option before the file is
        # ever opened (exit code 2 = usage error).
        result = runner.invoke(app, ["video", "/nonexistent/v.mp4", "--vote", "median"])
        assert result.exit_code == 2

    def test_dataset_generation(self, tmp_path) -> None:
        result = runner.invoke(
            app, ["dataset", "generate-synthetic", str(tmp_path), "--count", "2"]
        )
        assert result.exit_code == 0
        labels = json.loads((tmp_path / "labels.json").read_text(encoding="utf-8"))
        assert labels["count"] == 2
