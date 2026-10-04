# Inference pipeline

One image flows through these stages (`pelak/pipeline/image.py`):

```mermaid
sequenceDiagram
    participant U as User
    participant E as PelakEngine
    participant D as Detector
    participant R as Rectifier
    participant O as OCR
    participant P as Parser
    U->>E: predict(image)
    E->>D: detect(image)
    D-->>E: list[Detection] (bbox + quad + score)
    loop each detection
        E->>R: rectify(quad)
        R-->>E: canonical 600x128 crop
        E->>E: quality assessment
        E->>O: read(crop)
        O-->>E: OCRResult (chars + scores + zones)
        E->>P: parse_characters(chars)
        P-->>E: ParseOutcome (components + validation + type)
        E->>E: confidence aggregation
    end
    E-->>U: FrameResult
```

## Stage contracts

- **Detection** returns `Detection` objects with an axis-aligned box, an
  optional rectification quad, and a bounded confidence.
- **Rectification** warps the quad to a canonical aspect (~4.7:1). Implausible
  geometry falls back to a safe crop — never an exception.
- **OCR** returns per-character confidences and zone tags (`main` /
  `province`) — zone tags are what let the parser avoid flat-string
  ambiguity.
- **Parsing** grades every outcome `valid / uncertain / invalid` and never
  discards uncertain results (spec: don't reject aggressively).
- **Confidence** is the documented weighted aggregate (see
  [quality.md](quality.md)).

## Video

`VideoPipeline` samples every `sample_stride` frames, tracks between
detections with the IoU tracker, registers every OCR reading on its track,
and re-aggregates confidence with the track's temporal agreement. Track
summaries carry the best observation and the confidence-weighted majority
vote of all readings.
