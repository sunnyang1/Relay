"""Read only a sealed method index, count books and unlabeled executor signals."""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .cases import EXAM, REPLICAS, SOURCES, Query, digest
from .method import Books, Method, Signal, restored
from .receipts import PANEL, STUDY, TEST, A, B, C, J, decode, encoding, record_bytes, replica

ACTORS = {"B": B, "A": A, "C": C, "restore": A, "J": J}
RECEIVERS = ("B", "C", "restore", "J")
STAGES = {"B": (0, 1, 2, 4), "A": (0, 1, 2, 4), "C": (0, 1, 2), "restore": (0,)}
Predictions = dict[str, dict[str, int]]


def read_manifest(root: Path, seal: str, study: str = STUDY) -> dict[str, Any]:
    data = (root / "manifest.json").read_bytes()
    if digest(data.decode()) != seal:
        raise ValueError("Wrong handoff seal")
    manifest: dict[str, Any] = json.loads(data)
    if study not in (PANEL, STUDY) or manifest["study"] != study or manifest["sources"] != SOURCES:
        raise ValueError("Unexpected study")
    expected = {f"{r}/{stage}/{n}" for r in REPLICAS for stage, ns in STAGES.items() for n in ns}
    if study == PANEL:
        expected = {f"{r}/{stage}/0" for r in REPLICAS for stage in RECEIVERS}
    if set(manifest["cards"]) != expected:
        raise ValueError("Incomplete revision index")
    return manifest


def read_book(root: Path, key: str) -> Books:
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("Invalid book identifier")
    data = gzip.decompress((root / "books" / f"{key}.json.gz").read_bytes())
    if digest(data.decode()) != key:
        raise ValueError("Book does not match the frozen revision")
    return restored(json.loads(data))


def deliver(
    root: Path, manifest: dict[str, Any], signals: dict[str, tuple[Signal, ...]]
) -> Predictions:
    """Share only the computation of the same option on the same input and book."""
    groups: dict[str, dict[tuple[int, str], list[tuple[str, tuple[int, ...]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for card, arms in manifest["cards"].items():
        r, stage, n = card.split("/")
        for name, ref in arms.items():
            groups[ref["book"]][int(r), ACTORS[stage]].append(
                (f"{stage}/{n}/{name}", tuple(ref["w"]))
            )
    if set(signals) != {ACTORS[card.split("/")[1]] for card in manifest["cards"]}:
        raise ValueError("Wrong set of executors")
    reference = [(x.uid, x.desk, x.wave, x.keys) for x in signals[A]]
    if len({row[0] for row in reference}) != len(reference) or any(
        [(x.uid, x.desk, x.wave, x.keys) for x in rows] != reference for rows in signals.values()
    ):
        raise ValueError("Inconsistent or repeated requests")
    answers: Predictions = {uid: {} for uid, _, _, _ in reference}
    for key, uses in groups.items():
        books = read_book(root, key)
        for (r, model), options in uses.items():
            for _, weights in options:
                Method(books, weights)
            for x in signals[model]:
                if replica(EXAM, x.wave) != r:
                    continue
                results = books[x.desk].options(x)
                replies = answers[x.uid]
                for name, weights in options:
                    replies[name] = results[weights[x.desk]]
    if not answers or any(
        set(row) != set(next(iter(answers.values()))) for row in answers.values()
    ):
        raise ValueError("Incomplete delivery")
    return answers


def save_predictions(answers: Predictions, path: Path) -> str:
    columns = sorted(next(iter(answers.values())))
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["id", *columns])
    for uid, row in sorted(answers.items()):
        writer.writerow([uid, *(row[k] for k in columns)])
    data = text.getvalue()
    path.write_bytes(gzip.compress(data.encode(), mtime=0))
    return digest(data)


def issue(
    frozen: Path,
    seal: str,
    records: Path,
    queries: list[Query],
    target: Path,
    *,
    study: str = STUDY,
) -> Predictions:
    manifest = read_manifest(frozen, seal, study)
    target.mkdir(parents=True, exist_ok=False)
    stats = {}
    signals = {}
    tasks = (*TEST, (EXAM, J)) if study == PANEL else TEST
    for phase, actor in tasks:
        batch = decode(record_bytes(records, phase, actor), queries, phase, actor)
        if batch.summary["server"] != manifest["stats"][f"calibration-{actor}"]["server"]:
            raise ValueError("Unexpected server version")
        stats[f"{phase}-{actor}"] = batch.summary
        signals[actor] = batch.signals
    answers = deliver(frozen, manifest, signals)
    report = {
        "freeze": seal,
        "deliveries": save_predictions(answers, target / "predictions.csv.gz"),
        "stats": stats,
        "cases": len(queries),
        "policies": len(next(iter(answers.values()))),
    }
    (target / "delivery.json").write_bytes((encoding(report) + "\n").encode())
    return answers
