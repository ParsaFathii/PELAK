"""Pelak CLI — image, video and stream recognition commands.

Commands mirror the documented developer experience:

    pelak image <path>      recognise plates in image(s)
    pelak video <path>      process a video with tracking
    pelak stream <source>   webcam index or RTSP URL
    pelak benchmark         run the evaluation suite
    pelak dataset           synthetic data generation
    pelak models            model registry management
    pelak doctor           environment diagnostics
    pelak version           print version
"""

from __future__ import annotations

import json as _json
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console
from rich.table import Table

from pelak import __version__
from pelak.exceptions import PelakError
from pelak.exporters.serialization import frame_to_dict, write_frames_csv, write_json
from pelak.exporters.visual import annotate_frame
from pelak.logging import configure_logging, get_logger
from pelak.utils.io import write_image

app = typer.Typer(
    name="pelak",
    help="Pelak — Iranian license plate recognition (detection, OCR, parsing, tracking).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

dataset_app = typer.Typer(help="Synthetic dataset generation.", no_args_is_help=True)
models_app = typer.Typer(help="Model registry management.", no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")
app.add_typer(models_app, name="models")

console = Console(stderr=True)
logger = get_logger("cli")

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="YAML config file (or bundled name: default/cpu/gpu)."),
]
VerboseOption = Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")]
QuietOption = Annotated[bool, typer.Option("--quiet", "-q", help="Warnings only.")]


def _apply_verbosity(verbose: bool, quiet: bool) -> None:
    if verbose:
        configure_logging(level="DEBUG")
    elif quiet:
        configure_logging(level="WARNING")


def _fail(exc: PelakError, verbose: bool) -> None:
    console.print(f"[red]error:[/red] {exc}")
    if exc.hint:
        console.print(f"[yellow]hint:[/yellow] {exc.hint}")
    if verbose:
        console.print_exception()
    raise typer.Exit(code=2) from exc


def _print_frame_result(result: Any, json_output: bool) -> None:
    if json_output:
        # machine output goes to stdout so it can be piped to jq; the rich
        # console (tables, hints) stays on stderr by design
        sys.stdout.write(_json.dumps(frame_to_dict(result), ensure_ascii=False) + "\n")
        return

    table = Table(title=f"Pelak — {result.source or 'result'}", show_lines=False)
    table.add_column("Plate", justify="right", style="cyan")
    table.add_column("Persian", justify="right")
    table.add_column("Type")
    table.add_column("Valid")
    table.add_column("Conf")
    table.add_column("Det")
    table.add_column("OCR")
    for plate in result.results:
        table.add_row(
            plate.plate.canonical(),
            plate.plate.to_persian(),
            plate.type.value,
            plate.validation.value,
            f"{plate.confidence.final:.2f}",
            f"{plate.confidence.detection:.2f}",
            f"{plate.confidence.ocr:.2f}",
        )
    console.print(table)
    timing = result.timing_ms
    console.print(
        f"[dim]detection {timing.get('detection_ms', 0):.1f} ms · "
        f"ocr {timing.get('ocr_ms', 0):.1f} ms · total {timing.get('total_ms', 0):.1f} ms · "
        f"device {result.metadata.device}[/dim]"
    )


@app.command()
def version() -> None:
    """Print the Pelak version."""
    console.print(f"pelak {__version__}")


@app.command()
def image(
    path: Annotated[Path, typer.Argument(help="Image file or directory.")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output directory.")] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON.")
    ] = False,
    save_csv: Annotated[bool, typer.Option("--csv", help="Write results.csv.")] = False,
    save_annotated: Annotated[
        bool, typer.Option("--annotated", help="Save annotated images.")
    ] = False,
    config: ConfigOption = None,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Recognise plates in one image or every image in a directory."""
    _apply_verbosity(verbose, quiet)
    from pelak.inference.predictor import PelakEngine

    try:
        engine = PelakEngine.from_config(config)
        if path.is_dir():
            from pelak.utils.io import image_files_in

            files = image_files_in(path)
            if not files:
                msg = f"No supported images found in {path}"
                raise PelakError(msg)
            results = engine.predict_batch([str(f) for f in files])
        else:
            results = [engine.predict(path)]
    except PelakError as exc:
        _fail(exc, verbose)
        return

    for result in results:
        _print_frame_result(result, json_output)

    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        payload = [frame_to_dict(r) for r in results]
        write_json(payload, output / "results.json")
        if save_csv:
            write_frames_csv(results, output / "results.csv")
        if save_annotated:
            annotated_dir = output / "annotated"
            annotated_dir.mkdir(parents=True, exist_ok=True)
            for result in results:
                if not result.source or result.source == "<ndarray>":
                    continue
                src = Path(result.source)
                if not src.is_file():
                    continue
                from pelak.utils.io import read_image

                frame = read_image(src)
                write_image(annotated_dir / f"{src.stem}.jpg", annotate_frame(frame, result))
        console.print(f"[green]outputs written to[/green] {output}")


@app.command()
def video(
    path: Annotated[Path, typer.Argument(help="Video file.")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output directory.")] = None,
    max_frames: Annotated[
        int, typer.Option("--max-frames", help="Stop after N frames (0 = all).")
    ] = 0,
    vote: Annotated[
        Literal["per-frame", "track"],
        typer.Option(
            "--vote",
            help="Temporal vote: track = position-wise weighted majority (default), "
            "per-frame = best single frame read.",
        ),
    ] = "track",
    config: ConfigOption = None,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Process a video file with tracking and temporal aggregation."""
    _apply_verbosity(verbose, quiet)
    from pelak.inference.predictor import PelakEngine

    try:
        engine = PelakEngine.from_config(config)
        if max_frames:
            engine.settings.video.max_frames = max_frames
        engine.settings.tracking.vote = vote
        result = engine.process_video(path)
    except PelakError as exc:
        _fail(exc, verbose)
        return

    from pelak.exporters.serialization import video_to_dict

    table = Table(title=f"Tracks — {path}")
    table.add_column("ID")
    table.add_column("Frames")
    table.add_column("Observations")
    table.add_column("Final text")
    table.add_column("Temporal conf")
    for track in result.tracks:
        table.add_row(
            str(track.track_id),
            f"{track.first_frame}-{track.last_frame}",
            str(track.observation_count),
            track.final_text,
            f"{track.temporal_confidence:.2f}",
        )
    console.print(table)
    console.print(
        f"[dim]{result.frames_processed}/{result.frames_total} frames processed · "
        f"{result.frames_with_detections} with detections · "
        f"{result.fps_achieved:.1f} fps[/dim]"
    )
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        write_json(video_to_dict(result), output / "video_results.json")
        console.print(f"[green]outputs written to[/green] {output}")


@app.command()
def stream(
    source: Annotated[str, typer.Argument(help="Camera index (e.g. 0) or RTSP URL.")],
    max_frames: Annotated[int, typer.Option("--max-frames", help="Stop after N frames.")] = 300,
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    config: ConfigOption = None,
    verbose: VerboseOption = False,
) -> None:
    """Process a live stream (webcam or RTSP) until interrupted."""
    _apply_verbosity(verbose, False)
    from pelak.inference.predictor import PelakEngine

    try:
        engine = PelakEngine.from_config(config)
        parsed = int(source) if source.isdigit() else source
        result = engine.process_stream(parsed, max_frames=max_frames)
    except PelakError as exc:
        _fail(exc, verbose)
        return

    console.print(f"[green]stream ended:[/green] {result.frames_processed} frames processed")
    for track in result.tracks:
        console.print(
            f"  track {track.track_id}: {track.final_text} ({track.temporal_confidence:.2f})"
        )
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        from pelak.exporters.serialization import video_to_dict

        write_json(video_to_dict(result), output / "stream_results.json")


@dataset_app.command("generate-synthetic")
def dataset_generate(
    output: Annotated[Path, typer.Argument(help="Output directory.")],
    count: Annotated[int, typer.Option("--count", "-n", help="Number of samples.")] = 50,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
    night: Annotated[float, typer.Option("--night-prob", help="Share of night samples.")] = 0.15,
    verbose: VerboseOption = False,
) -> None:
    """Generate a deterministic synthetic plate dataset (PNG + labels.json)."""
    _apply_verbosity(verbose, False)
    from pelak.datasets.synthetic import GenerationConfig, generate_dataset

    config = GenerationConfig(night_probability=night)
    truths = generate_dataset(output, count, seed=seed, config=config)
    console.print(f"[green]generated[/green] {len(truths)} samples in {output}")
    console.print("[dim]Synthetic data only — not a substitute for real-world benchmarks.[/dim]")


@models_app.command("list")
def models_list() -> None:
    """List registered model assets and their availability."""
    from pelak.models.manager import ModelManager

    manager = ModelManager()
    rows = manager.list()
    if not rows:
        console.print("[yellow]no models registered[/yellow] — see pelak/models/registry.yaml")
        return
    table = Table(title="Model registry")
    table.add_column("Name")
    table.add_column("Kind")
    table.add_column("Available")
    table.add_column("Checksum")
    table.add_column("Path")
    for row in rows:
        table.add_row(
            row["name"],
            row["kind"],
            "[green]yes[/green]" if row["available"] else "[red]no[/red]",
            "—"
            if row["checksum_ok"] is None
            else ("[green]ok[/green]" if row["checksum_ok"] else "[red]fail[/red]"),
            str(row["path"] or "—"),
        )
    console.print(table)


@models_app.command("verify")
def models_verify(name: Annotated[str, typer.Argument(help="Registered model name.")]) -> None:
    """Verify a registered model's availability and checksum."""
    from pelak.models.manager import ModelManager

    try:
        result = ModelManager().verify(name)
    except PelakError as exc:
        _fail(exc, False)
        return
    console.print(result)


@models_app.command("download")
def models_download(name: Annotated[str, typer.Argument(help="Registered model name.")]) -> None:
    """Download a registered model (pinned URL + checksum required)."""
    from pelak.models.manager import ModelManager

    try:
        path = ModelManager().download(name)
    except PelakError as exc:
        _fail(exc, False)
        return
    console.print(f"[green]downloaded and verified:[/green] {path}")


@app.command()
def benchmark(
    config: Annotated[Path | None, typer.Option("--config", "-c", help="Benchmark YAML.")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    verbose: VerboseOption = False,
) -> None:
    """Run the evaluation suite on a labelled dataset (see docs/benchmarking.md)."""
    _apply_verbosity(verbose, False)
    from pelak.evaluation.benchmark import BenchmarkRunner, BenchmarkSettings

    try:
        settings = BenchmarkSettings.from_yaml(config) if config else BenchmarkSettings()
        runner = BenchmarkRunner(settings)
        report = runner.run()
    except PelakError as exc:
        _fail(exc, verbose)
        return

    report.print(console)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        report.save(output)


@app.command()
def doctor() -> None:
    """Diagnose the runtime environment (deps, models, devices)."""
    from pelak.inference.device import runtime_summary
    from pelak.models.manager import ModelManager

    runtime = runtime_summary()
    table = Table(title="Pelak doctor")
    table.add_column("Check")
    table.add_column("Status")

    py = str(runtime["python"])
    ok = tuple(int(p) for p in py.split(".")) >= (3, 10)
    table.add_row("Python", f"[green]{py}[/green]" if ok else f"[red]{py} (need >= 3.10)[/red]")

    checks: list[tuple[str, bool, str]] = [
        ("numpy", _import_ok("numpy"), "core math"),
        ("opencv", _import_ok("cv2"), "vision engine"),
        ("pydantic", _import_ok("pydantic"), "schemas"),
        ("pillow", _import_ok("PIL"), "rendering"),
        ("arabic-reshaper", _import_ok("arabic_reshaper"), "Persian shaping"),
        ("tesseract backend", _import_ok("pytesseract"), "optional OCR"),
        ("ultralytics (YOLO)", _import_ok("ultralytics"), "optional detector"),
        ("fastapi", _import_ok("fastapi"), "optional REST API"),
        ("streamlit", _import_ok("streamlit"), "optional web UI"),
    ]
    for name, present, note in checks:
        status = "[green]ok[/green]" if present else f"[yellow]missing[/yellow] ({note})"
        table.add_row(name, status)

    from pelak.utils.paths import font_path

    font_ok = font_path().is_file()
    table.add_row("bundled font", "[green]ok[/green]" if font_ok else "[red]missing[/red]")

    gpu = str(runtime.get("gpu_name") or "")
    device = "cuda" if runtime["cuda"] else "cpu"
    table.add_row("device", f"{device}" + (f" ({gpu})" if gpu else ""))
    table.add_row("platform", str(runtime["platform"]))

    models = ModelManager().list()
    table.add_row("registered models", str(len(models)))

    console.print(table)
    console.print("[dim]Classical detector + template OCR need no downloads.[/dim]")


def _import_ok(module: str) -> bool:
    try:
        __import__(module)
    except ImportError:
        return False
    return True


def run() -> None:
    """Entry point for the `pelak` console script."""
    app()


if __name__ == "__main__":
    run()
