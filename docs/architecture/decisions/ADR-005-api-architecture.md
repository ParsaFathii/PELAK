# ADR-005 — API architecture

**Status:** accepted (2026-10-04)

## Context
The REST service must never expose arbitrary filesystem paths or fetch URLs,
and must degrade safely on hostile inputs.

## Decision
FastAPI with multipart-only predict endpoints, magic-byte sniffing,
chunked size caps, temp-file isolation for videos, optional bearer auth
(`PELAK_API_KEY`), configurable CORS (off by default), versioned paths
(`/api/v1/...`) and a dependency-free Prometheus text exposition.

## Consequences
+ Safe defaults; clear 4xx semantics; metrics without prometheus_client.
− No async ML inference (CPU-bound work runs in FastAPI's threadpool —
  adequate for the documented single-node deployment).
