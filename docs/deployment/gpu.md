# GPU deployment

GPU support is **optional** and currently only meaningful with the YOLO
backend (the classical detector/template OCR are CPU-bound by design).

1. Install the optional extra: `pip install "pelak[yolo]"` with a
   CUDA-enabled ultralytics installation.
2. Register your trained weights in `models/registry.yaml`
   (path + SHA-256).
3. Configure `configs/gpu.yaml` → `detector.backend: yolo`,
   `device: auto` (auto-selects CUDA when available).

```bash
pelak image photo.jpg --config gpu
```

No TensorRT claims are made anywhere in this project — nothing has been
tested there yet (see ROADMAP).
