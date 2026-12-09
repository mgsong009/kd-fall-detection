"""Static artifact hashes exclude process-owned logs and mutable status files."""

import hashlib
from pathlib import Path

MUTABLE_NAMES = {
    "progress.json",
    "finalization.json",
    "local_manifest.json",
    "local_manifest_v2.json",
    "manifest_policy.json",
    "manifest_repair.json",
}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def static_manifest(directory):
    root = Path(directory).resolve()
    return {
        str(path.relative_to(root)): file_hash(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in MUTABLE_NAMES and not path.name.endswith(".log")
    }


def verify_manifest(directory, manifest):
    root = Path(directory).resolve()
    for name, expected in manifest.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_hash(path) != expected:
            raise ValueError("Static artifact changed: " + name)
    return len(manifest)
