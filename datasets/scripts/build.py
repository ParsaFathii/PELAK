"""Convenience wrapper — delegates to scripts/build_benchmark_dataset.py."""
import runpy
import sys
from pathlib import Path

target = Path(__file__).resolve().parents[2] / "scripts" / "build_benchmark_dataset.py"
sys.argv = [str(target), *sys.argv[1:]]
runpy.run_path(str(target), run_name="__main__")
