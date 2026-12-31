"""Read the unused three M4 test frequencies and two new executor submissions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import shutil
import subprocess
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.rsi.archive import require
from experiments.rsi.m4 import SUPPORT, TEST, Episode, extract, losses, read_rows, split
from experiments.rsi.source import REVISION, checked

ROLES = {"D": "ARIMA", "E": "MLP"}
RANGES = {"Daily": (14, 173), "Weekly": (13, 12), "Hourly": (48, 17)}
FILES = {
    "Daily-test.csv": (576459, "141594f92a932b99000c0566d94f0130ee3ec635"),
    "Weekly-test.csv": (44247, "36cdf6284b397ecef9a054838630f51ffdf5cc1f"),
    "Hourly-test.csv": (132820, "34fa4fbedbba8263e12d52f321a01235c23404d3"),
    "submission-ARIMA.rar": (9152541, "dd80162b429453b8b5dc1651d72de7e2f9605b40"),
    "submission-MLP.rar": (10872914, "a03b896f98e309e0a27f931bb7cb0e397cffb1a7"),
}


def verify(file: str, raw: bytes) -> bytes:
    size, oid = FILES[file]
    git = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    require(len(raw) == size and git == oid, f"Invalid M4 input {file}")
    return raw


def read_archive(path: Path) -> bytes:
    verify(path.name, path.read_bytes())
    for tool in ("bsdtar", "tar", "7zz", "7z"):
        command = shutil.which(tool)
        if command:
            flags = ["-xOf"] if "tar" in tool else ["x", "-so"]
            run = subprocess.run(
                [command, *flags, str(path.resolve())], capture_output=True, timeout=90, check=False
            )
            if not run.returncode and run.stdout:
                return run.stdout
    raise RuntimeError("A RAR-capable bsdtar or 7-Zip is required")


def batches(root: Path, freq: str) -> tuple[tuple[Episode, ...], dict[str, int]]:
    metadata = checked("M4-info.csv", (root / "M4-info.csv").read_bytes())
    by_category: dict[str, list[str]] = defaultdict(list)
    period, n = RANGES[freq]
    for row in csv.DictReader(io.StringIO(metadata.decode("utf-8-sig"))):
        if row["SP"] == freq:
            require(
                int(row["Horizon"]) == period and row["M4id"].startswith(freq[0]), "Wrong horizon"
            )
            by_category[row["category"]].append(row["M4id"])
    result, tail = split(by_category)
    require(len(result) == n, "Unexpected coverage")
    return result, tail


def values(
    root: Path, freq: str, batch: tuple[Episode, ...], *, feedback: bool
) -> dict[str, np.ndarray]:
    ids = tuple(uid for e in batch for uid in e.ids(feedback))
    width = SUPPORT if feedback else TEST
    period = RANGES[freq][0]

    def parse(raw: bytes) -> np.ndarray:
        return read_rows(raw, ids, period).reshape(len(batch), width, period)

    name = f"{freq}-test.csv"
    truth = parse(verify(name, (root / name).read_bytes()))
    com = parse(extract(root / "submission-Com.rar"))
    naive = parse(extract(root / "submission-Naive2.rar"))
    return {
        actor: losses(truth, parse(read_archive(root / f"submission-{model}.rar")), com, naive)
        for actor, model in ROLES.items()
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    for file in FILES:
        target = args.destination / file
        if target.exists():
            verify(file, target.read_bytes())
        else:
            folder = "Dataset/Test" if file.endswith(".csv") else "Point Forecasts"
            suffix = urllib.parse.quote(f"{folder}/{file}")
            url = f"https://raw.githubusercontent.com/Mcompetitions/M4-methods/{REVISION}/{suffix}"
            with urllib.request.urlopen(url, timeout=60) as reply:
                data = verify(file, reply.read(FILES[file][0] + 1))
            with target.open("xb") as dest:
                dest.write(data)
        print("Verified", file, flush=True)
