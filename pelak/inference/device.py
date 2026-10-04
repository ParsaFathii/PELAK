"""Device resolution: auto -> cpu/cuda with honest probing."""

from __future__ import annotations

import shutil
import subprocess
import sys


def resolve_device(requested: str = "auto") -> str:
    """Resolve `auto` to a concrete device name.

    `auto` prefers CUDA when a GPU backend is importable (torch/ultralytics
    optional deps); otherwise CPU. Explicit `cpu`/`cuda` requests are
    honoured literally so users can force behaviour and see honest failures.
    """
    if requested in {"cpu", "cuda"}:
        return requested

    if _cuda_available():
        return "cuda"
    return "cpu"


def _cuda_available() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def runtime_summary() -> dict[str, object]:
    """Environment facts for `pelak doctor`."""
    try:
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            gpu = subprocess.run(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            gpu_name = gpu.stdout.strip()
        else:
            gpu_name = ""
    except (OSError, subprocess.SubprocessError):
        gpu_name = ""

    return {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "gpu_name": gpu_name,
        "cuda": _cuda_available(),
    }
