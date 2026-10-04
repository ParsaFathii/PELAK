# CPU deployment

The default stack is CPU-first by design.

```bash
pelak image photo.jpg                       # single image
uvicorn api.main:app --workers 2            # API service
```

Tuning knobs (`configs/cpu.yaml`): smaller `image_size`, `sample_stride: 3`,
`resize_height_px: 96`, performance mode `speed`.

Measured on the reference VM (see performance-report): ~25 ms/image mean,
~40 fps throughput single-threaded. Scale API throughput with uvicorn
workers; inference is thread-safe for `predict` (stateless per call).
