"""Batch a directory and export JSON/CSV/annotated images."""

from pathlib import Path

from pelak import PelakEngine
from pelak.exporters.serialization import frame_to_dict, write_frames_csv, write_json
from pelak.exporters.visual import annotate_frame
from pelak.utils.io import read_image, write_image

engine = PelakEngine.default()
results = engine.predict_directory("samples/images")

out = Path("examples/results")
out.mkdir(parents=True, exist_ok=True)
write_json([frame_to_dict(r) for r in results], out / "results.json")
write_frames_csv(results, out / "results.csv")

for result in results:
    if not result.source or not Path(result.source).is_file():
        continue
    frame = read_image(result.source)
    write_image(out / f"{Path(result.source).stem}_annotated.jpg", annotate_frame(frame, result))
print(f"exported {len(results)} results to {out}")
