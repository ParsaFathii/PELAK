"""Minimal Pelak usage — the Python API in 10 lines."""

from pelak import PelakEngine

engine = PelakEngine.from_config("configs/default.yaml")
result = engine.predict("samples/images/sample_0000.png")
for plate in result.results:
    print(
        plate.plate.canonical(),
        plate.plate.to_persian(),
        plate.type.value,
        plate.validation.value,
        round(plate.confidence.final, 3),
    )
