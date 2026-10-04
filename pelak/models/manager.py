"""Model asset registry and manager.

Pelak deliberately ships **no** pretrained detector weights:

* redistribution rights for third-party ANPR weights are usually unclear, and
* we refuse to point users at arbitrary internet downloads without
  integrity guarantees.

The registry instead documents *where* assets live, verifies checksums of
locally provided files, and offers a `download` hook restricted to entries
with an explicit, pinned URL + SHA-256. The built-in classical backend needs
no weights at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from pelak.exceptions import ModelNotAvailableError
from pelak.logging import get_logger
from pelak.utils.hashing import sha256_file, verify_sha256
from pelak.utils.paths import asset_path, default_cache_dir

logger = get_logger("models")


@dataclass(frozen=True)
class ModelEntry:
    """One registered model asset."""

    name: str
    kind: str
    description: str
    license: str
    url: str | None
    sha256: str | None
    local_path: str | None
    filename: str

    def status(self) -> dict[str, Any]:
        present, verified = self.check()
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "license": self.license,
            "available": present,
            "checksum_ok": verified,
            "path": self.resolved_path(),
        }

    def resolved_path(self) -> Path | None:
        if self.local_path and Path(self.local_path).expanduser().is_file():
            return Path(self.local_path).expanduser()
        cache = default_cache_dir() / self.filename
        if cache.is_file():
            return cache
        return None

    def check(self) -> tuple[bool, bool | None]:
        """Return (present, checksum_ok) for the asset."""
        path = self.resolved_path()
        if path is None:
            return False, None
        if not self.sha256:
            return True, None
        return True, verify_sha256(path, self.sha256)


@lru_cache(maxsize=1)
def load_registry() -> dict[str, ModelEntry]:
    """Load the model registry shipped in `pelak/models/registry.yaml`."""
    registry_file = asset_path("models", "registry.yaml")
    with registry_file.open(encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}

    entries: dict[str, ModelEntry] = {}
    for name, raw in doc.get("models", {}).items():
        entries[str(name)] = ModelEntry(
            name=str(name),
            kind=str(raw.get("kind", "unknown")),
            description=str(raw.get("description", "")),
            license=str(raw.get("license", "unknown")),
            url=raw.get("url"),
            sha256=raw.get("sha256"),
            local_path=raw.get("local_path"),
            filename=str(raw.get("filename", f"{name}.pt")),
        )
    return entries


class ModelManager:
    """Query/verify/download registered model assets."""

    def __init__(self) -> None:
        self._registry = load_registry()

    def list(self) -> list[dict[str, Any]]:
        return [entry.status() for entry in self._registry.values()]

    def get(self, name: str) -> ModelEntry:
        try:
            return self._registry[name]
        except KeyError as exc:
            msg = f"Unknown model: {name}"
            raise ModelNotAvailableError(
                msg, hint=f"Known models: {sorted(self._registry)}"
            ) from exc

    def verify(self, name: str) -> dict[str, Any]:
        entry = self.get(name)
        present, ok = entry.check()
        return {"name": name, "available": present, "checksum_ok": ok}

    def checksum(self, path: str | Path) -> str:
        """Convenience: SHA-256 of a local file (for users filling the registry)."""
        target = Path(path).expanduser()
        if not target.is_file():
            msg = f"File not found: {target}"
            raise ModelNotAvailableError(msg)
        return sha256_file(target)

    def download(self, name: str) -> Path:
        """Download a registered asset with checksum verification.

        Only entries that carry BOTH a pinned URL and SHA-256 can be fetched —
        never arbitrary URLs, never unverified binaries.
        """
        entry = self.get(name)
        if not entry.url or not entry.sha256:
            msg = f"Model '{name}' has no verified download source registered."
            raise ModelNotAvailableError(
                msg, hint="Place the file manually and set `local_path` in the registry."
            )

        import urllib.request

        target = default_cache_dir() / entry.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        logger.info("downloading %s -> %s", name, target)
        with urllib.request.urlopen(entry.url, timeout=120) as response:
            target.write_bytes(response.read())

        if not verify_sha256(target, entry.sha256):
            target.unlink(missing_ok=True)
            from pelak.exceptions import ModelChecksumError

            msg = f"Checksum mismatch after downloading '{name}'."
            raise ModelChecksumError(msg)
        return target
