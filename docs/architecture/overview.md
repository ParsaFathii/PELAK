# Architecture overview

Pelak is organised as a layered library with dependency inversion at every
replaceable seam.

```mermaid
flowchart TB
    subgraph Interfaces
        CLI[CLI - typer]
        API[REST API - FastAPI]
        WEB[Web demo - Streamlit]
    end
    subgraph Core
        E[PelakEngine facade]
        IP[ImagePipeline]
        VP[VideoPipeline]
        TR[IoUTracker]
    end
    subgraph Components
        DET[PlateDetector protocol<br/>classical | yolo]
        OCR[OCRBackend protocol<br/>template | tesseract]
        PARSER[IranianPlateParser]
        CONF[Confidence aggregator]
        QUAL[Quality assessor]
    end
    subgraph Foundation
        DOM[Domain models]
        CFG[Config system]
        LOG[Logging]
        UTILS[IO / paths / hashing]
    end
    Interfaces --> E
    E --> IP & VP
    VP --> TR
    IP --> DET & OCR & PARSER & CONF & QUAL
    Components --> Foundation
```

## Design rules

1. **Protocols over classes** — pipelines depend on `PlateDetector` /
   `OCRBackend` protocols, never on concrete backends (ADR-001/002).
2. **Typed domain objects** — no dictionaries cross module boundaries; the
   serialisation schema is versioned (`schema_version`).
3. **Honesty mechanisms are structural** — confidence is a decomposed,
   documented aggregation; benchmarks are reproducible commands.
4. **Optional heavy deps stay optional** — the core never imports
   ultralytics/fastapi/streamlit.

## Module map

| Module | Responsibility |
|---|---|
| `pelak.config` | pydantic v2 settings + YAML profiles |
| `pelak.domain` | enums + typed models + geometry |
| `pelak.normalization` | Persian text normalisation |
| `pelak.detection` | detector protocol, classical backend, YOLO adapter, NMS |
| `pelak.preprocessing` | crop ops, perspective rectification |
| `pelak.ocr` | OCR protocols, template engine, tesseract adapter |
| `pelak.parsing` | Iranian plate grammar, validators, verified domain data |
| `pelak.recognition` | quality assessment, confidence aggregation, alphabet |
| `pelak.tracking` | IoU tracker + temporal voting |
| `pelak.pipeline` | image / video orchestrators |
| `pelak.inference` | PelakEngine facade, device resolution, timing |
| `pelak.evaluation` | detection/OCR/e2e metrics, benchmark runner |
| `pelak.exporters` | JSON/CSV/HTML serialisation + visual annotation |
| `pelak.datasets` | deterministic synthetic generator |
| `pelak.models` | model registry + checksum verification |
| `pelak.cli` | typer application |

Deep dives: [detection](detection.md) · [OCR](ocr.md) · [tracking](tracking.md) ·
[inference pipeline](inference-pipeline.md) · [quality](quality.md) ·
[decisions](decisions/)
