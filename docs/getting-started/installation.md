# Installation

## Requirements

- Python **3.10 – 3.13**
- Any OS with OpenCV wheels (Linux / Windows / macOS)
- No GPU required for the default stack; no model downloads

## Setup

```bash
git clone https://github.com/ParsaFathii/pelak.git
cd pelak
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
pelak doctor
```

## Optional extras

```bash
pip install "pelak[api]"              # REST API
pip install "pelak[ui]"              # Streamlit web demo
pip install "pelak[yolo]"           # YOLO adapter (AGPL considerations!)
pip install "pelak[ocr-tesseract]"  # tesseract OCR backend
pip install "pelak[dev]"             # pytest, ruff, mypy, build, pre-commit
```

## Verify everything

```bash
python scripts/verify_release.py
```

Runs import checks, lint, type checks, tests, package build and CLI startup.

## Common problems

See [troubleshooting.md](troubleshooting.md).
