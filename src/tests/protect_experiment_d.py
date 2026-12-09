"""Capture and check pre-D artifacts without touching source runs."""

import argparse
import json
import sys
from pathlib import Path

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from preprocessing.kfall import file_hash

GROUPS = ["experiment_0", "experiment_a", "experiment_b", "experiment_c", "preprocessing"]


def capture(path):
    if path.exists():
        raise FileExistsError(path)
    files = [p for name in GROUPS for p in (R2 / "results" / name).rglob("*") if p.is_file()]
    files += [
        p for p in (R2 / "configs").glob("experiment_*.json") if p.name != "experiment_d.json"
    ]
    records = {p.relative_to(R2).as_posix(): file_hash(p) for p in sorted(set(files))}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"status": "captured", "protected_files": len(records)}


def check(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    changed = [
        name
        for name, sha in records.items()
        if not (R2 / name).is_file() or file_hash(R2 / name) != sha
    ]
    if changed:
        raise ValueError("Pre-D artifacts changed: " + repr(changed[:20]))
    return {"status": "passed", "protected_files": len(records), "changed": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["capture", "check"])
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps((capture if args.mode == "capture" else check)(args.manifest)))
