"""Rebuild from pinned CLINC data and first answers without invoking models or the network."""

from __future__ import annotations

import argparse
import gzip
import json
import tempfile
from pathlib import Path

from .audit import audit
from .cases import digest
from .check_switch import evaluate_switch
from .freeze import prepare
from .panel import evaluate_panel, prepare_panel
from .receipts import Training
from .score import evaluate
from .transfer import crosscheck, export

DIRECTORY = Path(__file__).resolve().parent
TABLES = (
    "delivery.json",
    "predictions.csv.gz",
    "rates.csv",
    "comparisons.csv",
    "desks.csv",
    "decision.json",
)


def logical(path: Path) -> bytes:
    if path.suffix == ".gz":
        return gzip.decompress(path.read_bytes())
    return path.read_bytes().replace(b"\r\n", b"\n")


def compare(reference: Path, current: Path, files: tuple[str, ...]) -> None:
    for name in files:
        if logical(reference / name) != logical(current / name):
            raise ValueError(f"Replay differs at {reference.name}/{name}")


def verify(
    source: Path,
    records: Path,
    expected: Path,
    work: Path,
    *,
    rust: bool = False,
    node: Path | None = None,
) -> None:
    first, second = work / "history", work / "recalibrated"
    seal = prepare(Training.read(source, records), first, rust=rust)
    other = prepare_panel(source, records, first, seal, second, rust=rust)
    for label, root, key in (("primary", first, seal), ("panel", second, other)):
        reference = expected / label
        doc = json.loads((reference / "delivery.json").read_bytes())
        if key != doc["freeze"]:
            raise ValueError(f"{label}: revision differs from the published method")
        if logical(root / "events.jsonl") != logical(reference / "events.jsonl.gz"):
            raise ValueError(f"{label}: event history changed")
        compare(reference, root, ("manifest.json",))
    portable = work / "portable"
    export(source, first, seal, second, other, portable)
    compare(expected / "portable", portable, ("method.json.gz", "method.sha256"))
    primary, panel = work / "primary", work / "panel"
    evaluate(source, records, first, seal, primary)
    evaluate_panel(source, records, second, other, panel)
    compare(expected / "primary", primary, TABLES)
    compare(expected / "panel", panel, TABLES)
    audit(source, records, first, second, primary, panel, work / "audit", seal, other)
    compare(expected / "audit", work / "audit", ("opportunity.csv", "changes.csv"))
    plan = expected / "switch.json"
    gate = work / "switch"
    evaluate_switch(source, records, second, plan, digest(plan.read_text(encoding="utf-8")), gate)
    compare(
        expected / "switch", gate, tuple(n if n != "desks.csv" else "domains.csv" for n in TABLES)
    )
    if node:
        result = crosscheck(source, records, portable, primary, panel, node)
        compare(expected / "portable", portable, ("parity.json",))
        if result["disagreements"]:
            raise ValueError("Independent method reader disagrees")
        checked = crosscheck(source, records, portable, gate, None, node, gate=plan)
        compare(expected / "switch", gate, ("parity.json",))
        if checked["disagreements"]:
            raise ValueError("Independent switch reader disagrees")
    print(f"Verified primary {seal} and panel {other}. Rust={rust} Node={bool(node)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--records", type=Path, default=DIRECTORY / "replay")
    p.add_argument("--expected", type=Path, default=DIRECTORY / "results")
    p.add_argument("--rust", action="store_true")
    p.add_argument("--node", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        verify(args.source, args.records, args.expected, Path(temp), rust=args.rust, node=args.node)


if __name__ == "__main__":
    main()
