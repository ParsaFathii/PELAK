# Quickstart

## 30 seconds with the CLI

```bash
pelak dataset generate-synthetic demo --count 4
pelak image demo/images/demo_0000.png --output out --annotated --csv --json
```

## Python

```python
from pelak import PelakEngine

engine = PelakEngine.from_config("configs/default.yaml")
result = engine.predict("demo/images/demo_0000.png")

for plate in result.results:
    print(plate.plate.canonical())      # 22ب384-11  (ASCII digits)
    print(plate.plate.to_persian())     # ۲۲ب۳۸۴-۱۱
    print(plate.plate.province_names)    # ['تهران']
    print(plate.type, plate.validation) # private / valid
    print(plate.confidence.model_dump())# full explainable breakdown
```

## Video with tracking

```python
result = engine.process_video("traffic.mp4")
for track in result.tracks:
    print(track.track_id, track.final_text, track.temporal_confidence)
```

## Where to go next

- [REST API](../deployment/docker.md) · [Web demo](../architecture/overview.md)
- [Configuration](../development/development-guide.md)
- [Benchmark it yourself](../benchmarking/methodology.md)
