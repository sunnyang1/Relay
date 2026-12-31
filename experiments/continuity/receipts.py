"""Validate first-answer receipts and join verified labels only on the learning side."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cases import (
    CALIBRATION,
    EXAM,
    FEEDBACK,
    NEXT,
    PHASES,
    REPLICAS,
    SIZE,
    SOURCE,
    Case,
    Query,
    digest,
    make_cases,
)
from .local import MODELS, SETTINGS
from .method import Feedback, Signal, features

A, B, C = "coder", "q3", "smol"
J = "general"
STUDY = "continuity-01"
PANEL = STUDY + "-panel"
CAL = tuple((CALIBRATION, k) for k in (B, C, A))
TRAIN = ((SOURCE, A), (FEEDBACK, B), (FEEDBACK, A), (NEXT, C))
TEST = tuple((EXAM, k) for k in (A, B, C))


def encoding(row: Any) -> str:
    return json.dumps(
        row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def filename(phase: str, model: str) -> str:
    return f"{phase}-{model}.jsonl"


def record_bytes(records: Path, phase: str, model: str) -> bytes:
    raw = records / filename(phase, model)
    packed = raw.with_suffix(".jsonl.gz")
    if raw.exists() and packed.exists():
        raise ValueError("Ambiguous receipt")
    return gzip.decompress(packed.read_bytes()) if packed.exists() else raw.read_bytes()


def pack(records: Path, output: Path, files: tuple[tuple[str, str], ...]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for phase, model in files:
        raw = record_bytes(records, phase, model)
        with (output / (filename(phase, model) + ".gz")).open("xb") as stream:
            with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as f:
                f.write(raw)


def signal(q: Query, r: dict[str, Any]) -> Signal:
    if set(r) != {"id", "request", "choice", "scores", "missing", "input", "cached", "ms"}:
        raise ValueError("Unrecognized answer fields")
    if q.uid != r["id"] or digest(q.prompt()) != r["request"]:
        raise ValueError("Wrong case or prompt")
    choice, scores = r["choice"], r["scores"]
    if (
        type(choice) is not int
        or choice not in range(SIZE)
        or len(scores) != SIZE
        or any(type(t) not in (float, int) or not math.isfinite(t) or t > 0.001 for t in scores)
        or scores[choice] != 0
    ):
        raise ValueError("Inconsistent proposal")
    if (
        not all(type(r[k]) is int for k in ("input", "cached", "missing"))
        or not 0 <= r["missing"] < SIZE
        or not 0 <= r["cached"] < r["input"]
        or not math.isfinite(r["ms"])
        or r["ms"] < 0
    ):
        raise ValueError("Invalid measurement")
    return Signal(q.uid, q.desk, q.wave, features(q.text), choice, tuple(scores))


@dataclass(frozen=True)
class Batch:
    signals: tuple[Signal, ...]
    summary: dict[str, Any]


def decode(raw: bytes, queries: list[Query], phase: str, model: str) -> Batch:
    lines = raw.splitlines()
    header = json.loads(lines[0])
    if (
        header.get("model") != model
        or header.get("phase") != phase
        or header.get("weights") != MODELS[model][1]
        or header.get("settings") != SETTINGS
        or len(header.get("server", "")) != 64
        or set(header) != {"model", "phase", "weights", "settings", "server"}
    ):
        raise ValueError("Unexpected model, phase or settings")
    if len(lines) != 1 + len(queries) or len({q.uid for q in queries}) != len(queries):
        raise ValueError("Missing, repeated or extra answers")
    rows = [json.loads(line) for line in lines[1:]]
    xs = tuple(signal(q, r) for q, r in zip(queries, rows, strict=True))
    totals = {k: sum(r[k] for r in rows) for k in ("missing", "cached", "input")}
    return Batch(
        xs,
        {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "calls": len(rows),
            "output": len(rows),
            "server": header["server"],
            "weights": header["weights"],
            **totals,
            "seconds": round(math.fsum(r["ms"] for r in rows) / 1000, 3),
        },
    )


def load(records: Path, phase: str, model: str, cases: list[Case]) -> Batch:
    raw = record_bytes(records, phase, model)
    return decode(raw, [row.query for row in cases], phase, model)


def replica(phase: str, wave: int) -> int:
    return wave // (PHASES[phase][2] // len(REPLICAS))


def calibration(root: Path, records: Path) -> dict[str, dict[str, Any]]:
    cases = make_cases(root, CALIBRATION)
    result = {}
    for phase, model in CAL:
        data = load(records, phase, model, cases)
        hits = sum(x.choice == case.truth for x, case in zip(data.signals, cases, strict=True))
        result[model] = dict(data.summary, hits=hits)
    order = sorted(result, key=lambda k: (-result[k]["hits"], k))
    if order != [A, C, B] or result[A]["hits"] - result[B]["hits"] < 0.08 * len(cases):
        raise ValueError("The declared model switch is not supported by calibration")
    return result


@dataclass(frozen=True)
class Training:
    stats: dict[str, dict[str, Any]]
    events: dict[tuple[str, str], tuple[Feedback, ...]]

    @classmethod
    def read(cls, root: Path, records: Path) -> Training:
        stats = {f"calibration-{k}": v for k, v in calibration(root, records).items()}
        events = {}
        seen: dict[str, str] = {}
        for phase, model in TRAIN:
            cases = make_cases(root, phase)
            data = load(records, phase, model, cases)
            stats[f"{phase}-{model}"] = data.summary
            live = []
            for x, c in zip(data.signals, cases, strict=True):
                if seen.setdefault(x.uid, phase) != phase:
                    raise ValueError("Cross-phase duplicate")
                live.append(Feedback(x, c.truth))
            events[phase, model] = tuple(live)
        if len({row["server"] for row in stats.values()}) != 1:
            raise ValueError("Inconsistent server binaries")
        return cls(stats, events)

    def subset(self, phase: str, model: str, batch: int, n: int) -> list[Feedback]:
        if (phase, model) not in TRAIN or batch not in REPLICAS:
            raise ValueError("Outside training boundary")
        width = PHASES[phase][2] // len(REPLICAS)
        if not 0 < n <= width:
            raise ValueError("Invalid feedback budget")
        return [
            e
            for e in self.events[phase, model]
            if batch * width <= e.signal.wave < batch * width + n
        ]
