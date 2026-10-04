# Deployment

## Docker

```bash
docker compose up            # API on :8000, Streamlit demo on :8501
```

The image is a multi-stage build; only runtime deps land in the final layer.
Tune upload limits with `PELAK_MAX_UPLOAD_MB` (see `.env.example`).

## CPU

The default config is tuned for CPU: classical detector, template OCR,
single-thread-friendly. If you're throughput-bound, raise
`detector.image_size` and check `pelak doctor` to see what you're actually
running on.

## GPU

Two ways to use a GPU, both optional:

1. **YOLO detector** — `pip install "pelak[yolo]"`, put your weights in
   `models/registry.yaml` (checksums required), set `detector.backend: yolo`
   and `detector.device: cuda`. The ultralytics package handles the GPU part.
2. **Inference server** — run the REST API anywhere and point your GPU-hungry
   clients at it; the API is stateless.

The classical stack has no CUDA path — it's pure OpenCV CPU code, and that's
fine at the frame rates it hits.

## REST API

```bash
pip install "pelak[api]"
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

`POST /api/v1/predict/image` (multipart) and `POST /api/v1/predict/video`,
plus the read-only `/api/v1/health|version|models|metrics` endpoints. Uploads
are validated by magic bytes, capped, and never written to disk. Optional
`PELAK_API_KEY` header check for exposing it beyond localhost.
