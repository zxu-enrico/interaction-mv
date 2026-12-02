"""Manifest IO helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .schema import DatasetManifest


def read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {source}")
    return value


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, destination)


def read_manifest(path: str | Path) -> DatasetManifest:
    return DatasetManifest.from_dict(read_json(path))


def write_manifest(path: str | Path, manifest: DatasetManifest) -> None:
    write_json(path, manifest.to_dict())
