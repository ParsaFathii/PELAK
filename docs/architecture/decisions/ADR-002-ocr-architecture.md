# ADR-002 — OCR architecture

**Status:** accepted (2026-10-04)

## Context
Generic OCR (tesseract) handles Persian plates poorly; a trained custom
model is not available yet; the closed alphabet (10 digits + ~25 letters)
is a genuine constraint we can exploit.

## Decision
Pluggable `OCRBackend` protocol with (1) a template engine — segmentation +
distance-transform matching against bundled Vazirmatn templates with
grammar-constrained re-ranking — and (2) a tesseract adapter for
coverage/debugging. A trained model can slot in later behind the same
protocol.

## Consequences
+ Zero-dependency default; per-character confidences; grammar improves
  accuracy measurably.
− Single-stroke confusions (۳/۴) persist — documented as the dominant
  error mode.
