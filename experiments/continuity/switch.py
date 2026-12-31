"""A follow-up, cost-aware gate. Its sole training input is pre-exam panel evidence."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

from .cases import REPLICAS, digest
from .deliver import RECEIVERS, read_manifest
from .method import N_OPTIONS, Evidence, Trial
from .receipts import PANEL, encoding


def decide(trials: list[Trial]) -> dict[str, Any]:
    table = Evidence.reduce(trials)
    if len(trials) != 300 or table.n != 10:
        raise ValueError("Expected two complete diagnostic rounds")
    correct = [sum(row[j] for row in table.hits) for j in range(N_OPTIONS)]
    winner = correct.index(max(correct))
    return {
        "n": len(trials),
        "correct": correct,
        "option": winner if correct[winner] - correct[0] > 3 else 0,
    }


def derive(panel: Path, parent: str) -> str:
    manifest = read_manifest(panel, parent, PANEL)
    raw = panel / "events.jsonl"
    payload = (
        raw.read_bytes()
        if raw.is_file()
        else gzip.decompress((panel / "events.jsonl.gz").read_bytes())
    )
    if digest(payload.decode()) != manifest["events"]:
        raise ValueError("Wrong replay ledger")
    events = [json.loads(line)["payload"] for line in payload.splitlines()]
    fits = {row["fit"]: row for row in events if "fit" in row}
    rules = {}
    for r in REPLICAS:
        for actor in RECEIVERS:
            key = f"{r}/{actor}"
            h = manifest["cards"][f"{key}/0"]
            refs = {}
            paired = []
            for name in ("Replay", "Prior"):
                trace = fits[f"{key}/{name}"]
                if trace["from"] != trace["to"] or h["Facts"]["book"] != trace["from"]:
                    raise ValueError("T must remain fixed")
                rows = [Trial(*v) for v in trace["trials"]]
                paired.append([(t.uid, t.desk, t.wave) for t in rows])
                refs[name] = decide(rows)
            if paired[0] != paired[1]:
                raise ValueError("Nonpaired diagnostic cases")
            rules[key] = {
                "book": h["Facts"]["book"],
                "gate": refs["Replay"],
                "previous": refs["Prior"],
                "frozen": h["Frozen"]["w"],
                "by_desk": h["Replay"]["w"],
            }
    return encoding({"study": "continuity-01/switch", "panel": parent, "rules": rules})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seal", required=True)
    a = p.parse_args()
    data = derive(a.panel, a.seal)
    with a.output.open("x", encoding="utf-8") as stream:
        stream.write(data)
    print(digest(data))


if __name__ == "__main__":
    main()
