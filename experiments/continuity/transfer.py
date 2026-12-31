"""Export a replay-free package. Compare an independent consumer with saved deliveries."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .cases import EXAM, REPLICAS, RESERVE, SIZE, SOURCES, digest, make_cases, read_source
from .deliver import ACTORS, RECEIVERS, read_book, read_manifest
from .receipts import PANEL, encoding, load, replica

VERSIONS = (
    "A/0/F",
    "B/0/F",
    "B/2/D",
    "B/2/E",
    "B/4/E",
    "B/4/T",
    "C/0/H",
    "C/0/facts",
    "C/0/E",
    "restore/0/H",
    "restore/0/E",
    "B/0/Replay",
    "C/0/Replay",
    "restore/0/Replay",
    "J/0/Replay",
    "J/0/Frozen",
)
HERE = Path(__file__).resolve().parent


def supplemental(plan: str) -> bool:
    return plan.endswith(("/Replay", "/Frozen"))


def export(root: Path, main: Path, seal: str, panel: Path, other: str, target: Path) -> str:
    primary = read_manifest(main, seal)
    secondary = read_manifest(panel, other, PANEL)
    domains, _ = read_source(root)
    groups = [row[i : i + SIZE] for row in domains.values() for i in range(0, len(row), SIZE)]
    books = {}
    refs = {}
    for name in VERSIONS:
        source, base = (secondary, panel) if supplemental(name) else (primary, main)
        stage, _, arm = name.rpartition("/")
        for r in REPLICAS:
            ref = source["cards"][f"{r}/{stage}"][arm]
            refs[f"{r}/{name}"] = ref
            key = ref["book"]
            if key not in books:
                books[key] = [b.counts for b in read_book(base, key)]
    packet = encoding(
        {
            "schema": "continuity-01/receiver-1",
            "studies": [seal, other],
            "groups": groups,
            "books": books,
            "cards": refs,
            "sources": SOURCES,
            "attribution": "Larson et al. (2019) CLINC150, CC BY 3.0, https://github.com/clinc/oos-eval. Derived feature counts and decision rules.",
        }
    )
    target.mkdir(parents=True, exist_ok=False)
    (target / "method.json.gz").write_bytes(gzip.compress(packet.encode(), mtime=0))
    (target / "method.sha256").write_bytes((digest(packet) + "\n").encode())
    return digest(packet)


def read_delivery(folder: Path, seal: str) -> dict[str, dict[str, str]]:
    info = json.loads((folder / "delivery.json").read_bytes())
    data = gzip.decompress((folder / "predictions.csv.gz").read_bytes()).decode()
    if info["freeze"] != seal or digest(data) != info["deliveries"]:
        raise ValueError("Unexpected prediction release")
    return {row["id"]: row for row in csv.DictReader(io.StringIO(data))}


def crosscheck(
    root: Path,
    records: Path,
    target: Path,
    primary: Path,
    secondary: Path | None,
    node: Path,
    *,
    gate: Path | None = None,
) -> dict[str, Any]:
    file = target / "method.json.gz"
    packet = json.loads(gzip.decompress(file.read_bytes()))
    main, panel = packet["studies"]
    seal = (target / "method.sha256").read_text().strip()
    phase = RESERVE if gate else EXAM
    cases = make_cases(root, phase)
    scores = {a: load(records, phase, a, cases).signals for a in set(ACTORS.values())}
    if gate:
        key = digest(gate.read_text(encoding="utf-8"))
        versions = tuple(f"{actor}/gate" for actor in RECEIVERS)
        deliveries = {False: read_delivery(primary, key)}
        for name, record in json.loads(gate.read_bytes())["rules"].items():
            packet["cards"][name + "/gate"] = {
                "w": [record["gate"]["option"]] * len(packet["groups"])
            }
    else:
        if secondary is None:
            raise ValueError("Missing panel predictions")
        versions = VERSIONS
        deliveries = {False: read_delivery(primary, main), True: read_delivery(secondary, panel)}
    counts = dict.fromkeys(versions, 0)
    failures = []
    expected = []
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        (temp / "receiver.cjs").write_bytes((HERE / "receiver.cjs").read_bytes())
        (temp / "method.json.gz").write_bytes(file.read_bytes())
        args = [str(node.resolve()), "receiver.cjs", "method.json.gz", seal]
        if gate:
            (temp / "switch.json").write_bytes(gate.read_bytes())
            args.extend(["switch.json", key])
        with tempfile.TemporaryFile() as stream:
            for i, case in enumerate(cases):
                q = case.query
                batch = replica(phase, q.wave)
                for k in versions:
                    plan = f"{batch}/{k}"
                    proposal = scores[ACTORS[k.split("/")[0]]][i]
                    ref = packet["cards"][plan]
                    msg: dict[str, Any] = {"plan": plan, "desk": q.desk, "text": q.text}
                    if ref["w"][q.desk]:
                        msg.update(choice=proposal.choice, scores=proposal.scores)
                    stream.write((encoding(msg) + "\n").encode())
                    choice = int(deliveries[supplemental(k)][q.uid][k])
                    expected.append((k, q.uid, choice, q.options[choice], ref["w"][q.desk]))
            stream.seek(0)
            env = {
                k: v
                for k, v in os.environ.items()
                if k.upper() in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP")
            }
            result = subprocess.run(
                args,
                check=True,
                stdin=stream,
                cwd=temp,
                env=env,
                stdout=subprocess.PIPE,
                timeout=300,
            )
    for (name, uid, choice, label, w), line in zip(
        expected, result.stdout.splitlines(), strict=True
    ):
        counts[name] += 1
        if json.loads(line) != {"choice": choice, "label": label, "option": w}:
            failures.append([name, uid])
    report = {
        "digest": seal,
        "delivered": len(expected),
        "counts": counts,
        "disagreements": failures,
    }
    where = primary if gate else target
    (where / "parity.json").write_bytes((encoding(report) + "\n").encode())
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    build = commands.add_parser("export")
    check = commands.add_parser("check")
    for name in ("source", "main", "panel", "target"):
        build.add_argument(name, type=Path)
    build.add_argument("--seal", required=True)
    build.add_argument("--other", required=True)
    for name in ("source", "records", "target", "primary", "secondary", "node"):
        check.add_argument(name, type=Path)
    a = p.parse_args()
    if a.action == "export":
        print(export(a.source, a.main, a.seal, a.panel, a.other, a.target))
    else:
        result = crosscheck(a.source, a.records, a.target, a.primary, a.secondary, a.node)
        print(encoding(result))
        if result["disagreements"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
