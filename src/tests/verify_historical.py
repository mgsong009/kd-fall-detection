"""Read-only verification of completed R2 runs using preserved, hash-checked sources."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

R2 = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def checkout_source_differences(source_hashes):
    """Missing current files indicate layout drift, not damaged historical results."""
    differences = []
    for name, expected in source_hashes.items():
        path = R2 / name
        if not path.is_file():
            differences.append({"source": name, "status": "missing_from_historical_location"})
        elif digest(path) != expected:
            differences.append({"source": name, "status": "content_changed"})
    return differences


def verify(directory):
    out = Path(directory).resolve()
    if not out.is_relative_to((R2 / "results").resolve()):
        raise ValueError("Run must be within src/results")
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    run = read(out / "run.json")
    if run["status"] != "passed":
        raise ValueError("Historical verification requires a completed run")
    experiment = run["experiment"]
    if experiment in ["A", "B"]:
        snapshot = out / "reproducibility/src"
        identity = read(out / "identity.json")
        original_manifest = read(out / "local_manifest.json")
        for name, sha in identity["source_code_hashes"].items():
            path = (snapshot / name).resolve()
            if not path.is_relative_to(snapshot.resolve()) or digest(path) != sha:
                raise ValueError("Preserved execution source differs: " + name)
        # Verifiers are not in execution identity; check their preserved manifest too.
        for path in (snapshot / "tests").glob("*.py"):
            name = str(path.relative_to(out))
            if original_manifest.get(name) != digest(path):
                raise ValueError("Preserved verifier differs: " + name)
        command = [
            sys.executable,
            "-B",
            str(snapshot / f"tests/verify_experiment_{experiment.lower()}.py"),
            str(out),
        ]
        child = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", check=False
        )
        if child.returncode:
            raise ValueError(child.stderr.strip() or child.stdout.strip())
        result = json.loads(child.stdout)
        differences = checkout_source_differences(identity["source_code_hashes"])
        result.update(
            verification_method="preserved_run_sources",
            source_root=str(snapshot),
            verification_sources_match_run=result["current_sources_match_run"],
            current_checkout_sources_match_run=not differences,
            current_checkout_source_differences=differences,
        )
    elif experiment == "0":
        sys.path.insert(0, str(R2))
        from tests.verify_experiment_0 import verify as verify_zero

        config = read(R2 / "configs/experiment_0.json")
        prepared = (R2 / "configs" / config["prepared_dir"]).resolve()
        expected = read(prepared / "summary.json")["preparation_code_sha256"]
        candidates = [R2 / "preprocessing/kfall.py"]
        candidates += sorted(
            (R2 / "results/experiment_a").glob("*/reproducibility/src/preprocessing/kfall.py")
        )
        candidates += sorted(
            (R2 / "results/verification").glob("*/before_sources/preprocessing/kfall.py")
        )
        reader = next((p for p in candidates if digest(p) == expected), None)
        if reader is None:
            raise ValueError("No preserved reader matches the six-axis preparation identity")
        # Explicitly compare regenerated scientific inputs and all prediction annotations.
        result = verify_zero(out, prepared, reader)
        result.update(
            verification_method="stored_outputs_and_verified_r2_preparation",
            historical_learning_source_snapshot_available=False,
            current_checkout_sources_match_run=result["current_sources_match_run"],
        )
    else:
        raise ValueError("Unsupported historical experiment")
    result["verification_started_training"] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report and args.report.exists():
        raise FileExistsError("Existing verification evidence is preserved")
    result = verify(args.directory)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
