"""Verify the research files recorded in the snapshot, without changing the checkout."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify():
    manifest = json.loads((HERE / "snapshot.json").read_bytes())
    entries = manifest["files_sha256"]
    if not entries:
        raise ValueError("Empty evidence list")
    errors = []
    for name, expected in entries.items():
        file = (HERE.parent / name).resolve()
        if not file.is_relative_to(HERE) or not file.is_file():
            errors.append(f"Unavailable: {name}")
        elif hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            errors.append(f"Changed: {name}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"{manifest['snapshot']} | {len(entries)} research files verified")


if __name__ == "__main__":
    verify()
