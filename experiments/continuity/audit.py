"""Ex-post opportunity bounds and cross-study checks. Never used to choose a method."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from .cases import EXAM, REPLICAS, make_cases, read_source
from .deliver import ACTORS, RECEIVERS, Predictions, read_book, read_manifest
from .method import N_OPTIONS
from .receipts import PANEL, load, replica
from .score import write_csv
from .transfer import read_delivery

GROUPS = {
    "A/0": ("F", "T0"),
    "B/0": ("F", "T0"),
    "B/2": ("D", "E", "S", "T", "G", "K"),
    "B/4": ("D", "E", "T"),
    "A/2": ("D", "E", "T"),
    "C/0": ("E", "facts", "D", "T"),
    "restore/0": ("E", "facts", "D", "T"),
}
TRIAGE = ("Frozen", "Replay", "Prior", "Fresh", "InSample", "Facts")
PAIRS = (
    ("B/2/E", "B/2/D"),
    ("B/2/E", "B/2/T"),
    ("B/4/E", "B/4/T"),
    ("A/2/E", "A/2/D"),
    ("C/0/E", "C/0/facts"),
    ("restore/0/E", "restore/0/facts"),
)


def int_predictions(rows: dict[str, dict[str, str]]) -> Predictions:
    return {uid: {k: int(v) for k, v in row.items() if k != "id"} for uid, row in rows.items()}


def verify_alignment(first: Predictions, second: Predictions) -> None:
    if not first or set(first) != set(second):
        raise ValueError("Different examination sets")
    mappings = {
        "B/0": ("B/0/F", "B/0/T", "B/0/M"),
        "C/0": ("C/0/E", "C/0/T", "C/0/M"),
        "restore/0": ("restore/0/E", "restore/0/T", "restore/0/M"),
    }
    for uid, p in first.items():
        q = second[uid]
        for k, targets in mappings.items():
            for name, target in zip(("Frozen", "Facts", "Raw"), targets, strict=True):
                if q[f"{k}/{name}"] != p[target]:
                    raise ValueError("Initial handoff changed")
        if q["B/0/Fresh+"] != p["B/2/D"] or q["C/0/Fresh+"] != p["C/2/D_B"]:
            raise ValueError("Fresh-feedback calibration changed")
        if any(p[f"B/0/{name}"] != p["B/0/F"] for name in ("S", "E", "D", "P", "G")):
            raise ValueError("Not the same starting line")


def opportunity(
    source: Path,
    records: Path,
    root: Path,
    manifest: dict[str, Any],
    answers: Predictions,
    *,
    panel: bool,
) -> list[dict[str, Any]]:
    cases = make_cases(source, EXAM)
    signals = {
        m: load(records, EXAM, m, cases).signals
        for m in set(ACTORS.values())
        if panel or m != ACTORS["J"]
    }
    groups = {f"{k}/0": TRIAGE for k in RECEIVERS} if panel else GROUPS
    results = []
    for stage, arms in groups.items():
        actor = ACTORS[stage.split("/")[0]]
        for r in REPLICAS:
            card = manifest["cards"][f"{r}/{stage}"]
            keys = {card[k]["book"] for k in arms}
            if len(keys) != 1:
                raise ValueError("Incomparable books")
            books = read_book(root, keys.pop())
            choices: dict[int, list[list[int]]] = defaultdict(list)
            for case, x in zip(cases, signals[actor], strict=True):
                if replica(EXAM, x.wave) != r:
                    continue
                candidates = books[x.desk].options(x)
                choices[x.desk].append([int(y == case.truth) for y in candidates])
                for name in arms:
                    if candidates[card[name]["w"][x.desk]] != answers[x.uid][f"{stage}/{name}"]:
                        raise ValueError("Saved answer disagrees with frozen method")
            for d, rows in sorted(choices.items()):
                best = max(sum(row[j] for row in rows) for j in range(N_OPTIONS))
                for name in arms:
                    w = card[name]["w"][d]
                    results.append(
                        {
                            "study": "panel" if panel else "main",
                            "replica": r,
                            "desk": d,
                            "condition": f"{stage}/{name}",
                            "option": w,
                            "n": len(rows),
                            "correct": sum(row[w] for row in rows),
                            "facts": sum(row[0] for row in rows),
                            "raw": sum(row[-1] for row in rows),
                            "saved_vs_facts": sum(row[w] and not row[0] for row in rows),
                            "lost_vs_facts": sum(row[0] and not row[w] for row in rows),
                            "best_fixed_in_hindsight": best,
                            "best_per_item_in_hindsight": sum(max(row) for row in rows),
                        }
                    )
    return results


def changes(source: Path, answers: Predictions, *, panel: bool) -> list[dict[str, Any]]:
    cases = make_cases(source, EXAM)
    names = list(read_source(source)[0])
    pairs = (
        tuple(
            (f"{s}/0/Replay", f"{s}/0/{k}") for s in RECEIVERS for k in ("Frozen", "Facts", "Fresh")
        )
        if panel
        else PAIRS
    )
    grouped: dict[tuple[int, int], list[tuple[str, int]]] = defaultdict(list)
    for row in cases:
        x = row.query
        grouped[replica(EXAM, x.wave), x.desk].append((x.uid, row.truth))
    results = []
    for a, b in pairs:
        for (r, d), rows in sorted(grouped.items()):
            diff = [
                (answers[uid][a], answers[uid][b], y)
                for uid, y in rows
                if answers[uid][a] != answers[uid][b]
            ]
            results.append(
                {
                    "study": "panel" if panel else "main",
                    "left": a,
                    "right": b,
                    "replica": r,
                    "domain": names[d // 3],
                    "desk": d,
                    "n": len(rows),
                    "changed": len(diff),
                    "wins": sum(p == y for p, _, y in diff),
                    "losses": sum(q == y for _, q, y in diff),
                    "both_wrong": sum(y not in (p, q) for p, q, y in diff),
                }
            )
    return results


def audit(
    source: Path,
    records: Path,
    main: Path,
    panel: Path,
    primary: Path,
    secondary: Path,
    target: Path,
    seal: str,
    other: str,
) -> None:
    first = int_predictions(read_delivery(primary, seal))
    second = int_predictions(read_delivery(secondary, other))
    verify_alignment(first, second)
    rows = opportunity(source, records, main, read_manifest(main, seal), first, panel=False)
    rows += opportunity(
        source, records, panel, read_manifest(panel, other, PANEL), second, panel=True
    )
    target.mkdir(parents=True, exist_ok=False)
    write_csv(target / "opportunity.csv", rows)
    write_csv(
        target / "changes.csv",
        changes(source, first, panel=False) + changes(source, second, panel=True),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "records", "main", "panel", "primary", "secondary", "target"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--other", required=True)
    a = parser.parse_args()
    audit(a.source, a.records, a.main, a.panel, a.primary, a.secondary, a.target, a.seal, a.other)


if __name__ == "__main__":
    main()
