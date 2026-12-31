"""Optional transport through pinned KSI. No task runner, proposal calls or active grants."""

from __future__ import annotations

import argparse
import gzip
import json
from importlib import import_module
from pathlib import Path
from typing import Any

from experiments.ksi_bridge.offers import KSI_COMMIT
from experiments.ksi_bridge.upstream import require_checkout

from .cases import REPLICAS, digest
from .receipts import encoding
from .transfer import VERSIONS

ROUTES = tuple(f"{r}/{plan}" for r in REPLICAS for plan in VERSIONS)
AUTHOR = "local.continuity.provisional"


def address(plan: str) -> tuple[str, int]:
    if plan not in ROUTES:
        raise ValueError("Unknown handoff")
    rep, stage, n, name = plan.split("/")
    return f"continuity-01/{rep}/{stage}/{name}", 1 + int(n)


def store(packet: Path, expected: str, destination: Path) -> None:
    data = gzip.decompress((packet / "method.json.gz").read_bytes()).decode()
    if digest(data) != expected:
        raise ValueError("Unexpected packet")
    value = json.loads(data)
    cards = value.pop("cards")
    if set(cards) != set(ROUTES):
        raise ValueError("Unexpected route set")
    destination.mkdir(parents=True)
    (destination / "sidecar.gz").write_bytes(gzip.compress(encoding(value).encode(), mtime=0))
    library = import_module("ksi.memory.knowledge_store").KnowledgeStore(
        str(destination / "routes.sqlite")
    )
    try:
        for key in ROUTES:
            task, generation = address(key)
            payload = {
                "plan": key,
                "method": cards[key],
                "studies": value["studies"],
                "deploy": False,
            }
            library.record_insight(
                task_id=task,
                agent_id=AUTHOR,
                generation=generation,
                text=encoding(payload),
                scope="task",
                confidence="low",
                external_id=f"{expected}/{key}",
            )
    finally:
        library.close()


def recover(value: dict[str, Any], plan: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
    _, generation = address(plan)
    if len(entries) != 1:
        raise ValueError("Expected exactly one scoped method")
    row = entries[0]
    if row["agent_id"] != AUTHOR or row["generation"] != generation or row["scope"] != "task":
        raise ValueError("Unexpected source or learning round")
    proposal: dict[str, Any] = json.loads(row["text"])
    if (
        proposal["plan"] != plan
        or proposal["studies"] != value["studies"]
        or proposal["deploy"] is not False
        or proposal["method"]["book"] not in value["books"]
    ):
        raise ValueError("Outside the requested study or unavailable counts")
    method: dict[str, Any] = proposal["method"]
    return method


def receive(folder: Path, expected: str, destination: Path) -> dict[str, Any]:
    data = json.loads(gzip.decompress((folder / "sidecar.gz").read_bytes()))
    if "cards" in data:
        raise ValueError("Receiver sidecar must not supply the decision rules")
    db = import_module("ksi.memory.knowledge_store").KnowledgeStore(
        str(folder / "routes.sqlite"), read_only=True
    )
    try:
        cards = {}
        for route in ROUTES:
            task, generation = address(route)
            rows = db.query_task(task, generation=generation, entry_types=["insight"])["insights"]
            cards[route] = recover(data, route, rows)
        if db.query_task("continuity-01/missing", entry_types=["insight"])["insights"]:
            raise ValueError("An unrelated scope returned data")
    finally:
        db.close()
    restored = encoding({**data, "cards": cards})
    if digest(restored) != expected:
        raise ValueError("KSI readback did not reproduce the authorized research packet")
    destination.mkdir(parents=True)
    (destination / "method.json.gz").write_bytes(gzip.compress(restored.encode(), mtime=0))
    (destination / "method.sha256").write_bytes((expected + "\n").encode())
    report = {
        "ksi": KSI_COMMIT,
        "routes": len(cards),
        "generations": sorted({address(k)[1] for k in cards}),
        "digest": expected,
        "weights_in_sidecar": False,
        "missing_task_rows": 0,
        "read_only": True,
        "deploy": False,
        "model_calls": 0,
    }
    (destination / "relay.json").write_bytes((encoding(report) + "\n").encode())
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("store", "receive"))
    for field in ("ksi", "source", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--digest", required=True)
    a = p.parse_args()
    require_checkout(a.ksi)
    if a.action == "store":
        store(a.source, a.digest, a.output)
    else:
        print(encoding(receive(a.source, a.digest, a.output)))


if __name__ == "__main__":
    main()
