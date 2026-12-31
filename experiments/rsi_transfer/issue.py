"""Pass frozen aggregate evidence through a pinned local KSI store, then close it."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from adl_lite.experience import ExperienceLedger, Handover, project
from adl_lite.experience.records import canonical, fingerprint
from experiments.rsi.archive import SPEC, Record, load, recover, require, save

KSI = "ac709263bc3d316fdf9682fcf7b5475a9f86c16f"
RULE = "a0.9-z0"


def stamp() -> str:
    folder = Path(__file__).parent
    entries = [*sorted(folder.glob("*.py")), folder / "PROTOCOL.zh-CN.md"]
    return fingerprint({p.name: p.read_text(encoding="utf-8") for p in entries})


def issue(root: Path, expected: str, checkout: Path) -> Record:
    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    require(
        git("rev-parse", "HEAD") == KSI
        and not git("status", "--porcelain", "--untracked-files=all", "--", "src/ksi"),
        "Unexpected KSI",
    )
    sys.path.insert(0, str(checkout / "src"))
    from ksi.memory import knowledge_store

    require(
        Path(knowledge_store.__file__).resolve()
        == (checkout / "src/ksi/memory/knowledge_store.py").resolve(),
        "Wrong KSI package",
    )
    lock, books = recover(root, expected)
    require(lock["names"]["G1"] == lock["names"]["G2"] == RULE, "Expected common rule")
    ledger = ExperienceLedger.read(
        root / "journal.json", expected_spec=SPEC, expected_head=lock["head"]
    )
    evidence = load(root / "development.json.gz")["trials"]
    archive = [ledger.at(through=ledger.document().event_chain[30].hash), ledger]
    require([len(e.outcomes) for e in archive] == [15, 30], "Unexpected review coverage")
    pins = []
    receipts: list[Record] = []
    with TemporaryDirectory() as scratch:
        path = str(Path(scratch) / "research.sqlite")
        writer = knowledge_store.KnowledgeStore(path)
        try:
            for gen, copy in enumerate(archive, 1):
                view = project(copy, resolve=lambda key: canonical(evidence[key])).knowledge
                pin = Handover.pin(view, gen)
                require(pin.send(writer, view) and not pin.send(writer, view), "Repeated revision")
                # The ADL aggregate alone has counts, not the magnitudes of loss.
                # Use a separate, pinned aggregate with the same source revision.
                record = {
                    "generation": gen,
                    "source": pin.model_dump(mode="json"),
                    "rule": RULE,
                    "deploy": False,
                    "sums": books[:2] if gen == 1 else [books[2]],
                }
                digest = fingerprint(record)
                writer.record_insight(
                    task_id=pin.address + "/losses",
                    agent_id="rsi-review",
                    generation=gen,
                    text=canonical(record).decode(),
                    scope="task",
                    confidence="low",
                    external_id="cost/" + digest,
                )
                pins.append((pin, digest))
        finally:
            writer.close()
        reader = knowledge_store.KnowledgeStore(path, read_only=True)
        try:
            for pin, digest in pins:
                view = pin.receive(reader)
                require(view.purpose == "simulation" and not view.missing, "Invalid summary")
                rows = reader.query_task(
                    pin.address + "/losses", generation=pin.generation, entry_types=["insight"]
                )["insights"]
                require(
                    len(rows) == 1
                    and rows[0]["scope"] == "task"
                    and rows[0]["agent_id"] == "rsi-review",
                    "Wrong sender",
                )
                received = json.loads(rows[0]["text"])
                require(
                    fingerprint(received) == digest
                    and received["source"] == pin.model_dump(mode="json"),
                    "Substituted profile",
                )
                receipts.append(received)
        finally:
            reader.close()
    require([b for row in receipts for b in row["sums"]] == books, "Lossy delivery")
    return {
        "format": "relay-rsi-profiles/1",
        "code": stamp(),
        "base": expected,
        "ksi": KSI,
        "read_only_retrieval": True,
        "records": receipts,
        "activation": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("ksi", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--expect", required=True)
    args = parser.parse_args()
    package = issue(args.original, args.expect, args.ksi)
    save(args.destination, package)
    print(fingerprint(package))
