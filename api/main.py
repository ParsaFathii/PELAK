"""Pelak REST API — FastAPI service.

Security posture (see SECURITY.md):

* only multipart uploads — no arbitrary filesystem paths from clients;
* strict magic-byte sniffing and size limits;
* API responses never contain stack traces;
* optional bearer-token auth via `PELAK_API_KEY` env var;
* no telemetry, no external calls.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from pelak import __version__
from pelak.config.settings import load_settings
from pelak.exceptions import PelakError
from pelak.exporters.serialization import frame_to_dict, video_to_dict
from pelak.inference.device import runtime_summary
from pelak.inference.predictor import PelakEngine
from pelak.logging import get_logger
from pelak.utils.io import read_image_from_bytes, sniff_image_format

logger = get_logger("api")

MAX_UPLOAD_BYTES = int(os.environ.get("PELAK_MAX_UPLOAD_MB", "15")) * 1024 * 1024
MAX_VIDEO_FRAMES = int(os.environ.get("PELAK_MAX_VIDEO_FRAMES", "300"))

_engine: PelakEngine | None = None


def get_engine() -> PelakEngine:
    """Singleton engine shared across requests."""
    global _engine
    if _engine is None:
        config_path = os.environ.get("PELAK_CONFIG")
        _engine = PelakEngine.from_config(config_path)
        _engine.warmup()
    return _engine


def require_api_key(request: Request) -> None:
    """Optional bearer auth when PELAK_API_KEY is configured."""
    expected = os.environ.get("PELAK_API_KEY")
    if not expected:
        return
    header = request.headers.get("authorization", "")
    if header != f"Bearer {expected}":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid API key")


def create_app(*, engine: PelakEngine | None = None) -> FastAPI:
    """App factory (also used by tests to inject a prebuilt engine)."""
    global _engine
    if engine is not None:
        _engine = engine

    app = FastAPI(
        title="Pelak API",
        description="Iranian license plate recognition — detection, OCR, parsing, tracking.",
        version=__version__,
        docs_url="/docs",
    )

    cors = os.environ.get("PELAK_CORS_ORIGINS", "")
    if cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[origin.strip() for origin in cors.split(",") if origin.strip()],
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    _install_metrics(app)

    @app.exception_handler(PelakError)
    async def _pelak_error_handler(_: Request, exc: PelakError) -> JSONResponse:
        logger.warning("api error: %s", exc)
        detail = {"message": str(exc)}
        if exc.hint:
            detail["hint"] = exc.hint
        return JSONResponse(status_code=422, content={"error": detail})

    @app.get("/api/v1/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/v1/version")
    async def version() -> dict[str, str]:
        return {"version": __version__}

    @app.get("/api/v1/models")
    async def models() -> dict[str, object]:
        eng = get_engine()
        return {
            "detector": eng.detector_name,
            "ocr": eng.ocr_name,
            "device": eng.device,
            "runtime": runtime_summary(),
        }

    @app.post(
        "/api/v1/predict/image",
        dependencies=[Depends(require_api_key)],
    )
    async def predict_image(file: UploadFile = File(...)) -> dict[str, object]:
        data = await _read_upload(file)
        try:
            image = read_image_from_bytes(data)
        except PelakError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc

        eng = get_engine()
        started = time.perf_counter()
        result = eng.predict_array(image, source=file.filename or "upload")
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        payload = frame_to_dict(result)
        payload["api"] = {"elapsed_ms": round(elapsed_ms, 2)}
        return payload

    @app.post(
        "/api/v1/predict/video",
        dependencies=[Depends(require_api_key)],
    )
    async def predict_video(file: UploadFile = File(...)) -> dict[str, object]:
        data = await _read_upload(file)

        # Persist to a temp file (OpenCV needs a seekable file), then remove.
        suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
        if suffix not in {".mp4", ".avi", ".mkv", ".mov", ".webm"}:
            raise HTTPException(status_code=415, detail=f"unsupported video type: {suffix}")

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(data)
            tmp.flush()
            settings = load_settings()
            settings.video.max_frames = min(
                settings.video.max_frames or MAX_VIDEO_FRAMES, MAX_VIDEO_FRAMES
            )
            engine_override = PelakEngine(settings)
            try:
                result = engine_override.process_video(tmp.name)
            except PelakError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        return video_to_dict(result)

    @app.get("/api/v1/metrics", response_class=PlainTextResponse)
    async def metrics() -> str:
        return _render_metrics()

    return app


async def _read_upload(file: UploadFile) -> bytes:
    """Read an upload with a hard size cap."""
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(1024 * 1024):
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")
    if sniff_image_format(data) is None and not _looks_like_video(data, file.filename or ""):
        raise HTTPException(status_code=415, detail="unrecognised file type")
    return data


def _looks_like_video(data: bytes, name: str) -> bool:
    """Minimal container sniffing for the video endpoint."""
    if data[:4] == b"RIFF" or b"ftyp" in data[:64]:
        return True
    return Path(name).suffix.lower() in {".mp4", ".avi", ".mkv", ".mov", ".webm"}


# ---------------------------------------------------------------------------
# Minimal Prometheus exposition (no extra dependency)
# ---------------------------------------------------------------------------

_METRICS: dict[str, float] = {
    "pelak_requests_total": 0.0,
    "pelak_predictions_total": 0.0,
    "pelak_errors_total": 0.0,
    "pelak_latency_ms_sum": 0.0,
}


def _install_metrics(app: FastAPI) -> None:
    @app.middleware("http")
    async def _track(request: Request, call_next):  # type: ignore[no-untyped-def]
        started = time.perf_counter()
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            _METRICS["pelak_requests_total"] += 1
            if request.url.path.startswith("/api/v1/predict"):
                _METRICS["pelak_predictions_total"] += 1
                _METRICS["pelak_latency_ms_sum"] += (time.perf_counter() - started) * 1000
            if response.status_code >= 400:
                _METRICS["pelak_errors_total"] += 1
        return response


def _render_metrics() -> str:
    lines = [
        "# HELP pelak_requests_total Total API requests.",
        "# TYPE pelak_requests_total counter",
        f"pelak_requests_total {_METRICS['pelak_requests_total']:.0f}",
        "# HELP pelak_predictions_total Total predict calls.",
        "# TYPE pelak_predictions_total counter",
        f"pelak_predictions_total {_METRICS['pelak_predictions_total']:.0f}",
        "# HELP pelak_errors_total Total error responses.",
        "# TYPE pelak_errors_total counter",
        f"pelak_errors_total {_METRICS['pelak_errors_total']:.0f}",
        "# HELP pelak_latency_ms_sum Cumulative predict latency in ms.",
        "# TYPE pelak_latency_ms_sum counter",
        f"pelak_latency_ms_sum {_METRICS['pelak_latency_ms_sum']:.2f}",
    ]
    return "\n".join(lines) + "\n"


app = create_app()
