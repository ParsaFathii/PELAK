#!/usr/bin/env python3
"""One-command release verification (spec §106).

Runs, in order: syntax compile, import checks, ruff, ruff-format (check),
mypy, pytest, package build, CLI startup, config validation. Any failure
exits non-zero with a readable summary.

Usage:
    python scripts/verify_release.py [--skip-build] [--skip-mypy]
"""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_IMPORTS = [
    "numpy",
    "cv2",
    "pydantic",
    "yaml",
    "PIL",
    "typer",
    "rich",
    "arabic_reshaper",
    "bidi",
    "pelak",
]

PACKAGED_MODULES = [
    "pelak",
    "pelak.config",
    "pelak.detection",
    "pelak.ocr",
    "pelak.parsing",
    "pelak.pipeline",
    "pelak.tracking",
    "pelak.evaluation",
    "pelak.exporters",
    "pelak.datasets",
    "pelak.cli",
]


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""
    seconds: float = 0.0


def run_command(name: str, cmd: list[str], timeout: int = 600) -> CheckResult:
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CheckResult(name, False, str(exc), time.perf_counter() - started)
    elapsed = time.perf_counter() - started
    detail = (proc.stdout or "").strip().splitlines()
    tail = detail[-1] if detail else ""
    if proc.returncode == 0:
        return CheckResult(name, True, tail, elapsed)
    return CheckResult(
        name, False, (proc.stderr or proc.stdout or "failed").strip()[-400:], elapsed
    )


def check_imports() -> list[CheckResult]:
    results = []
    for module in REQUIRED_IMPORTS:
        started = time.perf_counter()
        try:
            importlib.import_module(module)
            results.append(CheckResult(f"import {module}", True, "", time.perf_counter() - started))
        except ImportError as exc:
            results.append(CheckResult(f"import {module}", False, str(exc)))
    return results


def check_packaged_modules() -> list[CheckResult]:
    results = []
    for module in PACKAGED_MODULES:
        try:
            importlib.import_module(module)
            results.append(CheckResult(f"package {module}", True))
        except Exception as exc:  # noqa: BLE001 - any import failure is a failure
            results.append(CheckResult(f"package {module}", False, str(exc)))
    return results


def check_configs() -> CheckResult:
    try:
        from pelak.config.settings import bundled_configs, load_settings

        profiles = [path.stem for path in bundled_configs()]
        for profile in profiles:
            load_settings(profile)
        return CheckResult("config profiles", True, f"{len(profiles)} bundled profiles valid")
    except Exception as exc:  # noqa: BLE001
        return CheckResult("config profiles", False, str(exc))


def check_assets() -> CheckResult:
    from pelak.utils.paths import font_path, fonts_dir

    files = list(fonts_dir().glob("*.ttf"))
    if font_path().is_file() and (fonts_dir() / "OFL.txt").is_file():
        return CheckResult("bundled assets", True, f"{len(files)} fonts + OFL license")
    return CheckResult("bundled assets", False, "Vazirmatn font/OFL missing")


def check_cli() -> CheckResult:
    return run_command("cli startup", [sys.executable, "-m", "pelak", "version"], timeout=60)


def check_doctor() -> CheckResult:
    return run_command("cli doctor", [sys.executable, "-m", "pelak", "doctor"], timeout=120)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-mypy", action="store_true")
    parser.add_argument("--fast", action="store_true", help="skip pytest and build")
    args = parser.parse_args()

    python = sys.executable
    checks: list[CheckResult] = []

    checks.append(run_command("syntax compile", [python, "-m", "compileall", "-q", "pelak", "api", "web"]))
    checks.extend(check_imports())
    checks.extend(check_packaged_modules())
    checks.append(check_configs())
    checks.append(check_assets())
    checks.append(run_command("ruff", [python, "-m", "ruff", "check", "pelak", "api", "web", "scripts", "tests"]))
    checks.append(
        run_command("ruff format", [python, "-m", "ruff", "format", "--check", "pelak", "api", "web", "scripts", "tests"])
    )
    if not args.skip_mypy:
        checks.append(run_command("mypy", [python, "-m", "mypy"], timeout=600))
    checks.append(check_cli())
    checks.append(check_doctor())
    if not args.fast:
        checks.append(run_command("pytest", [python, "-m", "pytest", "tests", "-q"], timeout=1200))
    if not args.skip_build:
        checks.append(run_command("package build", [python, "-m", "build", "--wheel", "--outdir", "dist"], timeout=900))

    print()
    width = max(len(c.name) for c in checks) + 2
    failed = 0
    for check in checks:
        mark = "PASS" if check.ok else "FAIL"
        line = f"{check.name:<{width}} [{mark}] {check.detail[:90]}".rstrip()
        print(line)
        if not check.ok:
            failed += 1
    print()
    total = len(checks)
    print(f"{total - failed}/{total} checks passed.")
    if failed:
        print("verification FAILED")
        return 1
    print("verification PASSED — the repository is healthy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
