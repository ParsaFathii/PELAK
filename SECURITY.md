# Security Policy

## Supported versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | yes       |

## Reporting a vulnerability

**Please do not open a public issue for security problems.**

Use GitHub's private vulnerability reporting on this repository
(Report a vulnerability → Security tab), which notifies the maintainer
directly. Please include reproduction steps and impact assessment.
Reports are acknowledged within 7 days where possible.

## Security posture

- Inference runs **locally**; no telemetry, no external uploads, no cloud
  processing. The only network calls the CLI ever makes are explicit
  `pelak models download` operations from the pinned registry.
- The REST API accepts **multipart uploads only** — no filesystem paths,
  no URL fetching, magic-byte sniffing and size caps on every upload,
  and optional bearer-token auth via `PELAK_API_KEY`.
- No `eval`/`exec`, no shell-outs on user input, YAML parsed with
  `safe_load`, image decoding guarded against decompression bombs.
- Model assets are verified against pinned SHA-256 checksums; arbitrary
  download URLs are refused by design.

## Known limitations

The classical detector and template OCR are heuristic components; they are
not adversarially hardened. Do not expose the service publicly without the
API key, a reverse proxy with rate limiting, and upload quotas.
