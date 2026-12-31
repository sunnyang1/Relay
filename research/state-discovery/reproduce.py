"""Rebuild the observation files in a fresh directory and compare to the published run."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
BATCHES = {
    "study": ("pilot", "primary", "replica"),
    "change": ("switch1", "switch2"),
    "pairing": ("choice1", "choice2"),
    "streams": ("online1", "online2"),
    "schedule": ("schedule1", "schedule2"),
}


def rebuild(folder, jobs):
    def run(*args):
        subprocess.run(
            [sys.executable, "-B", *args], cwd=folder, check=True,
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONUTF8="1"),
        )

    evidence = folder / "evidence"
    evidence.mkdir()
    for pattern in ("*.py", "*.md", "*.tsv", "verification.log"):
        for path in SOURCE.glob(pattern):
            shutil.copyfile(path, folder / path.name)
    expected = SOURCE / "evidence"
    hashes = json.loads((expected / "observations.json").read_bytes())
    if set(hashes) != {s for stages in BATCHES.values() for s in stages}:
        raise ValueError("Unexpected observation manifest")
    for path in expected.glob("*.json"):
        if path.stem not in hashes:
            shutil.copyfile(path, evidence / path.name)
    for script, stages in BATCHES.items():
        for stage in stages:
            run(script + ".py", stage, "--jobs", str(jobs))
            raw = gzip.decompress((evidence / (stage + ".jsonl.gz")).read_bytes())
            if hashlib.sha256(raw).hexdigest() != hashes[stage]:
                raise ValueError(f"{stage} observations differ")
            if stage == "pilot":
                continue
            if script == "study":
                run("analysis.py", stage)
            name = stage + ".json"
            if json.loads((evidence / name).read_bytes()) != json.loads((expected / name).read_bytes()):
                raise ValueError(f"{stage} summary differs")
    run("verify.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Keep the replay in a new directory")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.output is not None:
        args.output.mkdir()
        rebuild(args.output.resolve(), args.jobs)
    else:
        with tempfile.TemporaryDirectory() as folder:
            rebuild(Path(folder), args.jobs)


if __name__ == "__main__":
    main()
