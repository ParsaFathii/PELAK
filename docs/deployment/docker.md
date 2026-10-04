# Docker

CPU-friendly multi-stage build, non-root user, health-checked.

```bash
docker compose up --build
# API  → http://localhost:8000  (docs at /docs)
# Web  → http://localhost:8501
```

Configuration via environment (see `.env.example`):
`PELAK_MAX_UPLOAD_MB`, `PELAK_MAX_VIDEO_FRAMES`, `PELAK_API_KEY`,
`PELAK_CORS_ORIGINS`.

For a public deployment put the API behind a reverse proxy with TLS and
rate limiting, and set `PELAK_API_KEY`.
