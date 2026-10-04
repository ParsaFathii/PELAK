# Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: pelak` | not installed in the active env | `pip install -e .` |
| `Missing model` warnings | you selected the YOLO backend without weights | use the classical default, or register weights in `models/registry.yaml` |
| `CUDA unavailable` | torch/GPU not installed | default stack is CPU-first; GPU is optional |
| `tesseract backend missing` | optional extra not installed | `pip install "pelak[ocr-tesseract]"` + system tesseract with `fas` |
| Video `could not open` | codec/build of OpenCV | install `opencv-python-headless` from PyPI; verify with `pelak doctor` |
| RTSP stream fails | network/auth/codec | check URL with ffplay first; Pelak needs OpenCV FFMPEG support |
| Persian text shows as boxes | terminal/browser font | install a Persian font (Vazirmatn); the API/JSON output is always correct Unicode |
| Windows path errors | spaces/RTL in paths | use raw strings; all internal IO is `pathlib`-based — report a bug if it breaks |
| Upload returns 415 | file failed magic-byte sniffing | send real JPEG/PNG (or supported video containers) |
| Upload returns 413 | over the size cap | raise `PELAK_MAX_UPLOAD_MB` |
| Slow first prediction | template cache warmup | call `engine.warmup()` once at startup |

Diagnostics first: `pelak doctor`.
