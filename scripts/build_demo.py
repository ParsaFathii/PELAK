"""Generate the README demo GIF from REAL inference runs.

Builds a short synthetic traffic clip (deterministic): a plate moving
across a static scene, then runs the actual PelakEngine over it and
annotates every frame with detections + readings. The GIF shows genuine
pipeline output — detection, OCR, tracking and temporal aggregation.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image

from pelak import PelakEngine
from pelak.datasets.synthetic import SyntheticPlateGenerator
from pelak.exporters.visual import annotate_frame

OUT_DIR = Path("docs/assets")
WIDTH, HEIGHT, FRAMES = 640, 360, 30
SEED = 777


def build_frames() -> tuple[list[np.ndarray], str]:
    """Static background + a plate travelling across it (no artificial borders)."""
    gen = SyntheticPlateGenerator()
    rng = random.Random(SEED)

    # deterministic background through the generator's own background maker
    background = gen._make_background(rng, WIDTH, HEIGHT).copy()

    plate_h = 92
    plate_w = int(plate_h * 4.7)
    components = {
        "two_digit": f"{rng.randint(22, 88):02d}",
        "letter": rng.choice("بجسطقلمنوهید"),
        "three_digit": f"{rng.randint(100, 899):03d}",
        "province_code": "11",
    }
    rendered = gen.render_plate(
        components["two_digit"],
        components["letter"],
        components["three_digit"],
        components["province_code"],
        "private",
    )
    rendered = rendered.resize((plate_w, plate_h), Image.LANCZOS)
    plate_bgr = cv2.cvtColor(np.asarray(rendered), cv2.COLOR_RGB2BGR)
    truth = (
        f"{components['two_digit']}{components['letter']}"
        f"{components['three_digit']}-{components['province_code']}"
    )

    frames: list[np.ndarray] = []
    for i in range(FRAMES):
        t = i / (FRAMES - 1)
        x = int(-plate_w + t * (WIDTH + plate_w * 0.4))
        y = 140 + int(10 * np.sin(i / 4.5))
        frame = background.copy()
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(WIDTH, x + plate_w), min(HEIGHT, y + plate_h)
        if x1 > x0 and y1 > y0:
            frame[y0:y1, x0:x1] = plate_bgr[y0 - y : y1 - y, x0 - x : x1 - x]
        # mild realism: slight blur + jpeg round-trip (fixed, deterministic)
        frame = cv2.GaussianBlur(frame, (3, 3), 0.6)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            frame = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        frames.append(frame)
    return frames, truth


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames, truth = build_frames()
    print("ground truth plate:", truth)

    engine = PelakEngine.default()

    annotated: list[Image.Image] = []
    # annotation loop below records per-frame readings

    clip_path = Path("/tmp/pelak_demo_clip.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(clip_path), fourcc, 5, (WIDTH, HEIGHT))
    for frame in frames:
        writer.write(frame)
    writer.release()

    result = engine.process_video(clip_path)
    print(
        f"video: {result.frames_processed}/{result.frames_total} frames processed, "
        f"{len(result.tracks)} confirmed track(s)"
    )
    for track in result.tracks:
        print(
            f"  track {track.track_id}: {track.final_text!r} "
            f"(observations={track.observation_count}, "
            f"temporal={track.temporal_confidence:.2f})"
        )

    per_frame: dict[int, str] = {}
    for index, frame in enumerate(frames, start=1):
        frame_result = engine.predict_array(frame, source=f"demo_{index}")
        for plate in frame_result.results:
            per_frame[index] = plate.plate.canonical()
        vis = annotate_frame(frame, frame_result)
        annotated.append(Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))

    print("per-frame readings:", dict(sorted(per_frame.items())))

    annotated[0].save(
        OUT_DIR / "demo.gif",
        save_all=True,
        append_images=annotated[1:],
        duration=280,
        loop=0,
        optimize=True,
    )
    size_kb = (OUT_DIR / "demo.gif").stat().st_size // 1024
    print(f"demo GIF written: {OUT_DIR / 'demo.gif'} ({size_kb} KB, {len(annotated)} frames)")


if __name__ == "__main__":
    main()
