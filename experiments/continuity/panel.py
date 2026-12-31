"""Recalibrate each receiver on a small panel of previously verified cases."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .cases import (
    CALIBRATION,
    DESKS,
    EXAM,
    FEEDBACK,
    NEXT,
    REPLICAS,
    SOURCE,
    make_cases,
    read_source,
)
from .deliver import ACTORS, RECEIVERS, issue, read_book, read_manifest
from .freeze import Archive, constant, raw
from .method import Book, Feedback, Fit, Method, Trial, fit
from .receipts import (
    PANEL,
    A,
    B,
    C,
    J,
    Training,
    encoding,
    load,
    replica,
)
from .score import Judge, pct, write_csv

EXTRA = ((CALIBRATION, J), ("old", B), ("middle", C), ("middle", J), (NEXT, A), (NEXT, J))


def remove_round(book: Book, rows: list[Feedback]) -> Book:
    counts = [Counter(dict(row)) for row in book.counts]
    for event in rows:
        counts[event.truth].subtract(event.signal.keys)
    if any(n < 0 for row in counts for n in row.values()):
        raise ValueError("The panel is not contained in this book")
    rest = Book(tuple(tuple(sorted((+row).items())) for row in counts))
    if rest.learn(rows) != book:
        raise ValueError("The held-out round cannot be recovered")
    return rest


def reevaluate(origin: Method, rows: list[Feedback], *, subtract: bool) -> Fit:
    groups: dict[tuple[int, int], list[Feedback]] = defaultdict(list)
    for event in rows:
        groups[event.signal.desk, event.signal.wave].append(event)
    waves = {w for _, w in groups}
    if (
        len(waves) != 2
        or set(groups) != {(d, w) for d in DESKS for w in waves}
        or any(sorted(e.truth for e in g) != list(range(5)) for g in groups.values())
    ):
        raise ValueError("Unbalanced diagnostic panel")
    results: list[Trial] = []
    for (desk, _), events in sorted(groups.items()):
        book = origin.books[desk]
        if subtract:
            book = remove_round(book, events)
        results.extend(Trial.review(book, e) for e in events)
    return Fit(origin.books, tuple(results))


def variants(
    origin: Method, prior: list[Feedback], replay: list[Feedback], fresh: list[Feedback]
) -> dict[str, Fit]:
    def identity(e: Feedback) -> tuple[Any, ...]:
        x = e.signal
        return x.uid, x.desk, x.wave, x.keys, e.truth

    if [identity(e) for e in prior] != [identity(e) for e in replay]:
        raise ValueError("Different panel or answer key")
    if {e.signal.uid for e in fresh} & {e.signal.uid for e in prior}:
        raise ValueError("Current and replayed cases overlap")
    return {
        "Prior": reevaluate(origin, prior, subtract=True),
        "Replay": reevaluate(origin, replay, subtract=True),
        "InSample": reevaluate(origin, replay, subtract=False),
        "Fresh": reevaluate(origin, fresh, subtract=False),
        "Fresh+": fit(origin.books, fresh),
    }


def prepare_panel(
    root: Path, records: Path, main: Path, parent: str, output: Path, *, rust: bool = False
) -> str:
    initial = read_manifest(main, parent)
    train = Training.read(root, records)
    if train.stats != initial["stats"]:
        raise ValueError("Main receipts changed")
    stats = dict(train.stats)
    extras = {}
    for phase, model in EXTRA:
        cases = make_cases(root, phase)
        batch = load(records, phase, model, cases)
        if batch.summary["server"] != stats[f"calibration-{A}"]["server"]:
            raise ValueError("Cannot mix executables")
        rows = [Feedback(x, c.truth) for x, c in zip(batch.signals, cases, strict=True)]
        if phase == CALIBRATION:
            hits = sum(e.signal.choice == e.truth for e in rows)
            batch.summary.update(
                hits=hits, stronger=hits - stats[f"calibration-{B}"]["hits"] >= 0.1 * len(rows)
            )
        stats[f"{phase}-{model}"] = batch.summary
        extras[phase, model] = rows
    store = Archive(output, Training(stats, {}), parent=parent)

    def panel_rows(label: str, source: str, model: str, rep: int) -> list[Feedback]:
        return [e for e in extras[label, model] if replica(source, e.signal.wave) == rep]

    for r in REPLICAS:
        for stage in RECEIVERS:
            actor = ACTORS[stage]
            if actor == B:
                ref = initial["cards"][f"{r}/B/0"]["F"]
                old = train.subset(SOURCE, A, r, 2)
                replay = panel_rows("old", SOURCE, B, r)
                fresh = train.subset(FEEDBACK, B, r, 2)
            else:
                ref = initial["cards"][f"{r}/C/0"]["E"]
                old = train.subset(FEEDBACK, B, r, 2)
                replay = (
                    train.subset(FEEDBACK, A, r, 2)
                    if actor == A
                    else panel_rows("middle", FEEDBACK, actor, r)
                )
                fresh = (
                    train.subset(NEXT, C, r, 2) if actor == C else panel_rows(NEXT, NEXT, actor, r)
                )
            origin = Method(read_book(main, ref["book"]), tuple(ref["w"]))
            arms = {"Frozen": origin, "Facts": constant(origin.books, 0), "Raw": raw()}
            for name, review in variants(origin, old, replay, fresh).items():
                store.learn(f"{r}/{stage}/{name}", origin.books, review)
                arms[name] = review.release(origin)
            store.publish(r, stage, 0, arms)
    return store.finish(rust)


def evaluate_panel(
    root: Path, records: Path, frozen: Path, seal: str, target: Path
) -> dict[str, Any]:
    cases = make_cases(root, EXAM)
    answers = issue(frozen, seal, records, [c.query for c in cases], target, study=PANEL)
    judge = Judge(cases, answers)
    counts = [
        {
            "method": name,
            "correct": sum(right),
            "total": judge.total,
            "accuracy": pct(sum(right), judge.total),
        }
        for name, right in judge.right.items()
    ]
    gaps = []
    decision = {}
    for stage in RECEIVERS:
        by_name = {}
        for other in ("Frozen", "Prior", "Facts", "Fresh", "Fresh+", "Raw", "InSample"):
            d = judge.gap(f"{stage}/0/Replay", f"{stage}/0/{other}")
            outcome = judge.compare(f"{stage}/Replay-{other}", d)
            gaps.append(outcome)
            by_name[other] = outcome
        decision[stage] = {
            "candidate": by_name["Frozen"]["low"] > 1 and by_name["Fresh"]["low"] > -1,
            "vs_frozen": by_name["Frozen"],
            "vs_fresh": by_name["Fresh"],
        }
    write_csv(target / "comparisons.csv", gaps)
    write_csv(target / "rates.csv", counts)
    write_csv(target / "desks.csv", judge.breakdown(list(read_source(root)[0])))
    (target / "decision.json").write_bytes((encoding(decision) + "\n").encode())
    return decision


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "score"))
    for label in ("source", "records", "frozen", "output"):
        p.add_argument(label, type=Path)
    p.add_argument("--seal", required=True)
    p.add_argument("--rust", action="store_true")
    a = p.parse_args()
    if a.action == "freeze":
        print(prepare_panel(a.source, a.records, a.frozen, a.seal, a.output, rust=a.rust))
    else:
        print(encoding(evaluate_panel(a.source, a.records, a.frozen, a.seal, a.output)))


if __name__ == "__main__":
    main()
