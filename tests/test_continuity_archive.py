"""Offline checks on the actual, sealed handoffs. No corpus or inference required."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from experiments.continuity.cases import digest
from experiments.continuity.ksi_relay import ROUTES
from experiments.continuity.method import Method, restored
from experiments.continuity.receipts import encoding, record_bytes
from experiments.continuity.switch import derive

SCOPE = Path(__file__).resolve().parents[1] / "experiments" / "continuity"
RESULTS = SCOPE / "results"


def release(label: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    folder = RESULTS / label
    doc = json.loads((folder / "manifest.json").read_bytes())
    events = gzip.decompress((folder / "events.jsonl.gz").read_bytes())
    assert doc["events"] == hashlib.sha256(events).hexdigest()
    rows = [json.loads(line) for line in events.splitlines()]
    assert doc["head"] == rows[-1]["hash"]
    assert all(a["hash"] == b["prev_hash"] for a, b in zip(rows, rows[1:], strict=False))
    assert rows[0]["payload"]["receipts"] == doc["stats"]
    assert doc["cards"] == {
        v["payload"]["snapshot"]: v["payload"]["methods"]
        for v in rows
        if "snapshot" in v["payload"]
    }
    return doc, rows


def test_verified_training_feedback_is_separated_and_evidence_is_balanced() -> None:
    original, ledger = release("primary")
    panel, extra = release("panel")
    assert digest(encoding(original)) == extra[0]["payload"]["parent"]
    assert len(original["cards"]) == 24 and len(panel["cards"]) == 8
    unique: dict[str, set[str]] = {}
    for name, stats in panel["stats"].items():
        part, model = name.split("-")
        assert part != "exam"
        receipt = record_bytes(SCOPE / "replay", part, model)
        assert hashlib.sha256(receipt).hexdigest() == stats["sha256"]
        items = [json.loads(row) for row in receipt.splitlines()[1:]]
        assert len(items) == stats["calls"] == stats["output"]
        assert all(
            set(r) == {"id", "choice", "request", "scores", "input", "cached", "missing", "ms"}
            for r in items
        )
        ids = {r["id"] for r in items}
        assert len(ids) == len(items)
        assert unique.setdefault(part, ids) == ids
    assert unique["old"] < unique["source"]
    assert unique["middle"] < unique["feedback"]
    main = [unique[k] for k in ("source", "calibration", "feedback", "next")]
    assert len(set.union(*main)) == sum(map(len, main))
    trials = {p["fit"]: {t[0] for t in p["trials"]} for e in ledger if "fit" in (p := e["payload"])}
    assert trials["0/A-origin"].isdisjoint(trials["1/A-origin"])
    assert trials["0/A-origin"] | trials["1/A-origin"] == unique["source"]
    for r in (0, 1):
        for n in (1, 2, 4):
            seen = trials[f"{r}/B/{n}/revise"]
            assert len(seen) == n * 150
            assert seen == trials[f"{r}/A/{n}/revise"] == trials[f"{r}/B/{n}/new"]
            assert seen <= unique["feedback"]
            assert seen.isdisjoint(trials[f"{1 - r}/B/{n}/revise"])
            arms = original["cards"][f"{r}/B/{n}"]
            assert arms["D"]["book"] == arms["E"]["book"] == arms["T"]["book"]
            assert arms["F"] == original["cards"][f"{r}/B/0"]["D"]
        assert original["cards"][f"{r}/C/0"] == original["cards"][f"{r}/restore/0"]


def test_portable_artifact_has_only_counts_and_scoped_methods() -> None:
    folder = RESULTS / "portable"
    body = gzip.decompress((folder / "method.json.gz").read_bytes()).decode()
    relay = json.loads((folder / "relay.json").read_bytes())
    assert relay["digest"] == digest(body) == (folder / "method.sha256").read_text().strip()
    assert not relay["deploy"] and relay["read_only"] and relay["model_calls"] == 0
    packet = json.loads(body)
    assert set(packet) == {
        "schema",
        "studies",
        "groups",
        "books",
        "cards",
        "sources",
        "attribution",
    }
    assert set(packet["cards"]) == set(ROUTES)
    books = {}
    for key, rows in packet["books"].items():
        assert key == digest(encoding(rows))
        books[key] = restored(rows)
    for group in books.values():
        for book in group:
            assert all(
                len(k) == 16 and int(k, 16) >= 0 and n > 0 for row in book.counts for k, n in row
            )
    for key, spec in packet["cards"].items():
        assert set(spec) == {"book", "w"}
        method = Method(books[spec["book"]], tuple(spec["w"]))
        if key.endswith("/T"):
            assert not any(method.weights)


def test_reserved_decisions_are_derived_before_having_the_new_labels() -> None:
    rule = (RESULTS / "switch.json").read_bytes().decode()
    spec = json.loads(rule)
    assert derive(RESULTS / "panel", spec["panel"]) == rule
    assert len(spec["rules"]) == 8
    assert all(r["gate"]["n"] == r["previous"]["n"] == 300 for r in spec["rules"].values())
