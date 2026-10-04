"""Video processing with tracking and temporal aggregation."""

from pelak import PelakEngine

engine = PelakEngine.default()
result = engine.process_video("traffic.mp4")

print(f"{result.frames_processed}/{result.frames_total} frames processed")
for track in result.tracks:
    print(
        f"track {track.track_id}: {track.final_text} "
        f"(observations={track.observation_count}, "
        f"temporal={track.temporal_confidence:.2f})"
    )
