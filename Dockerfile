# Pelak API — CPU-friendly container (multi-stage, non-root).
FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY pelak ./pelak
RUN pip install --no-cache-dir --prefix /install ".[api]"

FROM python:3.12-slim

# non-root runtime user
RUN useradd --create-home --shell /usr/sbin/nologin pelak
USER pelak
WORKDIR /app

COPY --from=/install /install /usr/local
COPY api ./api
COPY pelak/configs ./pelak/configs

ENV PYTHONUNBUFFERED=1 \
    PELAK_MAX_UPLOAD_MB=15 \
    PELAK_MAX_VIDEO_FRAMES=300

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/v1/health')" || exit 1

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
