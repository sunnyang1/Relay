"""Pinned cases. Neither the model-facing request nor its ID contains a gold index."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

SOURCES = {
    "data_full.json": "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
    "domains.json": "b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a",
}
LETTERS = "ABCDE"
SIZE = len(LETTERS)
DESKS = tuple(range(30))
CALIBRATION = "calibration"
SOURCE, FEEDBACK, NEXT, EXAM = "source", "feedback", "next", "exam"
RESERVE = "reserve"
REPLICAS = (0, 1)
PHASES = {
    CALIBRATION: ("val", 0, 3),
    SOURCE: ("train", 0, 16),
    FEEDBACK: ("train", 16, 8),
    NEXT: ("train", 24, 4),
    EXAM: ("test", 0, 16),
    RESERVE: ("test", 16, 8),
}
SEED = "handoff-01"
PANELS = {"old": SOURCE, "middle": FEEDBACK}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def fingerprint(file: Path) -> str:
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text: str) -> str:
    return re.sub("[^a-z0-9]", "", text.lower())


@dataclass(frozen=True)
class Query:
    uid: str
    desk: int
    wave: int
    options: tuple[str, ...]
    order: tuple[int, ...]
    text: str = field(repr=False)

    def prompt(self) -> str:
        choices = "\n".join(
            f"{c}: {self.options[i].replace('_', ' ')}"
            for c, i in zip(LETTERS, self.order, strict=True)
        )
        return (
            "Classify this support request. Answer with only one letter.\n"
            f"{choices}\nRequest: {self.text}\nAnswer:"
        )


@dataclass(frozen=True)
class Case:
    query: Query
    truth: int


def read_source(root: Path) -> tuple[dict[str, list[str]], dict[str, list[list[str]]]]:
    for name, sha in SOURCES.items():
        if fingerprint(root / name) != sha:
            raise ValueError(f"Unexpected source: {name}")
    return json.loads((root / "domains.json").read_bytes()), json.loads(
        (root / "data_full.json").read_bytes()
    )


def make_cases(root: Path, phase: str) -> list[Case]:
    if phase in PANELS:
        parent = PANELS[phase]
        width = PHASES[parent][2] // len(REPLICAS)
        return [c for c in make_cases(root, parent) if c.query.wave % width < 2]
    domains, full = read_source(root)
    split, start, count = PHASES[phase]
    counts = Counter(normalize(s) for part in ("train", "val", "test") for s, _ in full[part])
    by_label: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pos, (s, label) in enumerate(full[split]):
        if counts[normalize(s)] == 1:
            uid = digest(f"{SEED}/{split}/{pos}")[:16]
            by_label[label].append((uid, s))
    for items in by_label.values():
        items.sort()
    cases: list[Case] = []
    groups = [v[i : i + SIZE] for v in domains.values() for i in range(0, len(v), SIZE)]
    for desk, group in zip(DESKS, groups, strict=True):
        for wave in range(count):
            key = f"{SEED}/{phase}/{desk}/{wave}"
            order = tuple(sorted(range(SIZE), key=lambda i: digest(f"{key}/{i}")))
            batch: list[Case] = []
            for gold, label in enumerate(group):
                uid, words = by_label[label][start + wave]
                batch.append(Case(Query(uid, desk, wave, tuple(group), order, words), gold))
            cases.extend(sorted(batch, key=lambda r: r.query.uid))
    if len(cases) != len({row.query.uid for row in cases}):
        raise ValueError("Repeated case identifier")
    return cases
