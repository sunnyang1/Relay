"""Optional read-only M4 inputs. No fetch occurs on import or during scoring."""

from __future__ import annotations

import argparse
import hashlib
import urllib.parse
import urllib.request
from pathlib import Path

REVISION = "6c1067e5a57161249b17289a565178dc7a3fb3ca"
# Size and Git object ID from the pinned competition tree, before any scoring.
MANIFEST = {
    "M4-info.csv": (4335598, "d0986ff35cf03e736efdd6bf1ed46b74d9e52280"),
    "Monthly-test.csv": (7942698, "c27ca44ca20b15a40da9e96ca1867f1fff7aeecb"),
    "submission-Com.rar": (7533799, "887d4794967f705b03890fb365161927c571c621"),
    "submission-ETS.rar": (8021424, "5dc4989dad1243ba0ee242fb0c33bd8e32cba792"),
    "submission-Naive2.rar": (3374505, "959c91094c71f1991651fa34ebd5ade2f1c1063e"),
    "submission-RNN.rar": (7110050, "cedb4fd639a03e247ff604cd0294eddee23eb44c"),
    "submission-Theta.rar": (7531682, "250476282fd604cf12ab37c8ad20579100d79e31"),
    "Quarterly-test.csv": (1971754, "841cd91e32a95756e1d8a639997eafa448de9150"),
    "Yearly-test.csv": (1486434, "b569724085746120559790ebe26ce05b83b698a1"),
}
RESERVED = {"submission-Theta.rar", "Quarterly-test.csv", "Yearly-test.csv"}


def checked(name: str, data: bytes) -> bytes:
    size, oid = MANIFEST[name]
    actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
    if len(data) != size or actual != oid:
        raise ValueError(f"Unrecognized M4 input {name}")
    return data


def obtain(root: Path, name: str) -> None:
    path = root / name
    if path.exists():
        checked(name, path.read_bytes())
        return
    folder = "Point Forecasts" if name.endswith(".rar") else "Dataset/Test"
    if name == "M4-info.csv":
        folder = "Dataset"
    suffix = urllib.parse.quote(f"{folder}/{name}")
    url = f"https://raw.githubusercontent.com/Mcompetitions/M4-methods/{REVISION}/{suffix}"
    with urllib.request.urlopen(url, timeout=60) as reply:
        data = checked(name, reply.read(MANIFEST[name][0] + 1))
    with path.open("xb") as new:
        new.write(data)


def fetch() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "reserved"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for name in MANIFEST:
        if (args.stage == "reserved") == (name in RESERVED):
            obtain(args.destination, name)
            print("Verified", name, flush=True)


if __name__ == "__main__":
    fetch()
