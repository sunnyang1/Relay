"""Construct every revision before reading a single examination response."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

from experiments.ksi_bridge.history import Journal

from .cases import DESKS, FEEDBACK, NEXT, REPLICAS, SOURCE, SOURCES, digest
from .method import EMPTY, MODEL, Books, Evidence, Fit, Method, Trial, fit
from .receipts import PANEL, STUDY, A, B, C, Training, encoding

POINTS = (0, 1, 2, 4)


def constant(books: Books, option: int) -> Method:
    return Method(books, (option,) * len(DESKS))


def raw() -> Method:
    return constant(EMPTY, MODEL)


def update(
    origin: Method, evidence: Evidence, revised: Fit | None, fresh: Fit | None
) -> dict[str, Method]:
    arms = {"F": origin, "M": raw(), "T0": constant(origin.books, 0)}
    if revised is None or fresh is None:
        if revised is not fresh:
            raise ValueError("Inconsistent zero-feedback state")
        arms.update(dict.fromkeys(("D", "E", "S", "P", "G"), origin))
        arms["N"] = raw()
        active = origin.books
    else:
        arms["N"] = fresh.release()
        arms["D"] = revised.release(origin)
        arms["G"] = revised.release(origin, rule="G")
        for name in ("E", "S", "P"):
            arms[name] = revised.release(origin, rule=name, history=evidence)
        active = revised.books
    arms.update(T=constant(active, 0), K=constant(active, 2))
    return arms


def handoff(h: Method, b: dict[str, Method], a: dict[str, Method]) -> dict[str, Method]:
    if b["E"].books != a["E"].books or b["E"].books != b["D"].books:
        raise ValueError("The facts-only control must have exactly the same information")
    return {
        "H": h,
        "facts": Method(b["E"].books, h.weights),
        "trust": Method(h.books, b["E"].weights),
        "D": b["D"],
        "E": b["E"],
        "N": b["N"],
        "AA": a["E"],
        "M": raw(),
        "T": b["T"],
        "T0": b["T0"],
        "K": b["K"],
    }


class Archive:
    def __init__(self, root: Path, training: Training, *, parent: str | None = None) -> None:
        self.root = root
        self.study = PANEL if parent else STUDY
        (root / "books").mkdir(parents=True, exist_ok=False)
        self.ids: dict[int, tuple[Books, str]] = {}
        self.stats = training.stats
        self.journal = Journal(
            f"local-{self.study}",
            self.study,
            {"dataset": SOURCES, "receipts": self.stats, **({"parent": parent} if parent else {})},
            scope=f"private/{self.study}",
            reviewer="local.intent.scorer",
        )
        self.cards: dict[str, dict[str, Any]] = {}

    def book(self, books: Books) -> str:
        if id(books) in self.ids:
            return self.ids[id(books)][1]
        value = encoding([b.counts for b in books])
        key = digest(value)
        file = self.root / "books" / f"{key}.json.gz"
        if not file.exists():
            file.write_bytes(gzip.compress(value.encode(), mtime=0))
        self.ids[id(books)] = (books, key)
        return key

    def learn(self, label: str, base: Books, study: Fit) -> Evidence:
        self.journal.record(
            {
                "fit": label,
                "from": self.book(base),
                "to": self.book(study.books),
                "trials": [[t.uid, t.desk, t.wave, t.mask] for t in study.trials],
            }
        )
        saved = self.journal.chain[-1].payload["trials"]
        table = Evidence.reduce([Trial(*t) for t in saved])
        if table != study.table:
            raise ValueError("Historical reduction disagrees with saved evidence")
        return table

    def publish(self, rep: int, stage: str, n: int, methods: dict[str, Method]) -> None:
        name = f"{rep}/{stage}/{n}"
        if name in self.cards:
            raise ValueError("Duplicate release")
        card = {k: {"book": self.book(m.books), "w": list(m.weights)} for k, m in methods.items()}
        self.journal.record({"snapshot": name, "methods": card})
        self.cards[name] = card

    def finish(self, rust: bool) -> str:
        events = self.journal.export(rust=rust)
        if self.cards != {
            row.payload["snapshot"]: row.payload["methods"]
            for row in self.journal.chain.events
            if "snapshot" in row.payload
        }:
            raise ValueError("Method index diverged from journal")
        (self.root / "events.jsonl").write_bytes(events.encode())
        manifest = encoding(
            {
                "study": self.study,
                "events": digest(events),
                "head": self.journal.head,
                "cards": self.cards,
                "stats": self.stats,
                "sources": SOURCES,
            }
        )
        (self.root / "manifest.json").write_bytes(manifest.encode())
        return digest(manifest)


def prepare(training: Training, output: Path, *, rust: bool = False) -> str:
    store = Archive(output, training)
    for rep in REPLICAS:
        original = fit(EMPTY, training.subset(SOURCE, A, rep, 8))
        old = store.learn(f"{rep}/A-origin", EMPTY, original)
        h = original.release()
        terminal: dict[str, dict[str, Method]] = {}
        evidence: dict[str, Evidence] = {}
        for stage, actor in (("B", B), ("A", A)):
            store.publish(rep, stage, 0, update(h, old, None, None))
            for n in POINTS[1:]:
                events = training.subset(FEEDBACK, actor, rep, n)
                revised, fresh = fit(h.books, events), fit(EMPTY, events)
                evidence[stage] = store.learn(f"{rep}/{stage}/{n}/revise", h.books, revised)
                store.learn(f"{rep}/{stage}/{n}/new", EMPTY, fresh)
                terminal[stage] = update(h, old, revised, fresh)
                store.publish(rep, stage, n, terminal[stage])
        relay = handoff(h, terminal["B"], terminal["A"])
        store.publish(rep, "restore", 0, relay)
        store.publish(rep, "C", 0, relay)
        for n in (1, 2):
            current = training.subset(NEXT, C, rep, n)
            only = fit(EMPTY, current)
            store.learn(f"{rep}/C/{n}/new", EMPTY, only)
            choices = {"M": raw(), "N": only.release(), "H": h, "B": relay["E"]}
            for label, prev, table in (("A", h, old), ("B", relay["E"], evidence["B"])):
                run = fit(prev.books, current)
                store.learn(f"{rep}/C/{n}/via-{label}", prev.books, run)
                choices[f"D_{label}"] = run.release(prev)
                choices[f"E_{label}"] = run.release(prev, rule="E", history=table)
                choices[f"T_{label}"] = constant(run.books, 0)
            store.publish(rep, "C", n, choices)
    return store.finish(rust)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rust", action="store_true")
    a = p.parse_args()
    seal = prepare(Training.read(a.source, a.records), a.output, rust=a.rust)
    print(json.dumps({"manifest": seal}))


if __name__ == "__main__":
    main()
