"""Independent, sequential and cross-desk corrections against the frozen continuity study.

Add the trusted research checkout's experiments directory to PYTHONPATH for the
optional continuity package. The current ADL package remains the owning source.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from continuity import method
from continuity.cases import DESKS, EXAM, FEEDBACK, REPLICAS, SOURCE, make_cases
from continuity.local import MODELS
from continuity.method import CLASSES, EMPTY, Feedback, Fit, Trial, fit
from continuity.receipts import A, B, C, Training, decode, record_bytes, replica

from adl_lite.experience import (
    Decision,
    DependencyIndex,
    ExperienceLedger,
    JournalSpec,
    Outcome,
    Reference,
    Version,
    project,
)
from adl_lite.experience.records import canonical
from adl_lite.storage.atomic import staged_path

ROOT = Path(method.__file__).resolve().parent
RECORDS = ROOT / "replay"
# Sequence coordinates for this replay only; original event times were not measured.
EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
TARGET = ("release",)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def journal(rows, rep, parent, folder):
    ledger = ExperienceLedger(
        JournalSpec(
            stream=f"continuity-{rep}",
            scope="private/continuity",
            task=Version(name="clinc", revision="handoff-01"),
            unit="record",
            opened_at=EPOCH,
            owner="replay",
            reviewers=("labeler",),
            purpose="simulation",
        )
    )
    artifacts = {}
    for i, row in enumerate(rows):
        x = row.signal
        at = EPOCH + timedelta(seconds=i)
        artifacts[x.uid] = canonical(asdict(x))
        ledger.append(
            Decision(
                key="choice/" + x.uid,
                case_id=x.uid,
                source="runner",
                occurred_at=at,
                known_at=at,
                stage="executed",
                context=str(x.desk),
                visible=(("wave", str(x.wave)),),
                executor=Version(name=B, revision=MODELS[B][1]),
                method=Version(name="first-choice", revision=parent),
                choice=str(x.choice),
                artifact=Reference.of(x.uid, artifacts[x.uid]),
            )
        )
    for i, row in enumerate(rows):
        uid = row.signal.uid
        at = EPOCH + timedelta(seconds=len(rows) + i)
        ledger.append(
            Outcome(
                key="label/" + uid,
                case_id=uid,
                source="labeler",
                occurred_at=at,
                known_at=at,
                decision="choice/" + uid,
                evidence="CLINC/" + uid,
                label=str(row.truth),
                cost=1,
            )
        )
    path = folder / "ledger.json"
    ledger.write(path)
    return ExperienceLedger.read(
        path, expected_head=ledger.head, expected_spec=ledger.spec
    ), artifacts


def revise(ledger, pairs, step):
    changes = []
    now = ledger.known_at + timedelta(seconds=1)
    for a, b in pairs:
        for uid, other in ((a, b), (b, a)):
            prior = ledger.outcomes[uid]
            changes.append(
                Outcome(
                    key=f"revision/{step}/{uid}",
                    case_id=uid,
                    source="labeler",
                    decision=prior.decision,
                    supersedes=prior.key,
                    occurred_at=now,
                    known_at=now,
                    label=ledger.outcomes[other].label,
                    reason="Controlled pair exchange",
                    evidence=f"simulation/{step}/{uid}",
                    cost=1,
                )
            )
    return ledger.revised(changes)


class Handover:
    """Method-specific dependence on the inherited book and all other waves of a desk."""

    def __init__(self, origin, rows, ledger, artifacts):
        self.inherited = origin.release()
        self.history = origin.table
        self.by_uid = {r.signal.uid: r.signal for r in rows}
        self.refs = {uid: d.artifact for uid, d in ledger.choices.items()}
        self.original = ledger
        self.artifacts = artifacts
        deps = {("row", x): [] for x in self.by_uid}
        for desk in DESKS:
            deps["desk", str(desk)] = [
                ("row", x.uid) for x in self.by_uid.values() if x.desk == desk
            ]
        for i in range(0, len(DESKS), 3):
            deps["domain", str(i // 3)] = [("desk", str(d)) for d in range(i, i + 3)]
        deps[TARGET] = [("domain", str(i // 3)) for i in range(0, len(DESKS), 3)]
        self.deps = DependencyIndex("continuity/E/1/" + ledger.head, deps)
        self.initial = self.build(ledger)

    def compute(self, node, parents):
        if node[0] == "desk":
            d = int(node[1])
            waves = defaultdict(list)
            for item in parents.values():
                waves[item.signal.wave].append(item)
            require(len(waves) == 4, "Incomplete feedback waves")
            trials = []
            start = self.inherited.books[d]
            for wave in sorted(waves):
                require(tuple(sorted(x.truth for x in waves[wave])) == CLASSES, "Unbalanced labels")
                book = start.learn(item for k in sorted(waves) if k != wave for item in waves[k])
                trials.extend(Trial.review(book, item) for item in waves[wave])
            combined = start.learn(item for k in sorted(waves) for item in waves[k])
            return combined, tuple(trials)
        if node[0] == "domain":
            return tuple(parents.values())
        require(node == TARGET, "Unknown computation")
        ordered = [entry for domain in parents.values() for entry in domain]
        state = Fit(
            tuple(book for book, _ in ordered), tuple(t for _, trials in ordered for t in trials)
        )
        # select() uses domain-wide statistics. Re-select all weights from the
        # cached and re-scored trials, never just the two corrected masks.
        return state, state.release(self.inherited, rule="E", history=self.history)

    def build(self, ledger, prior=None, *, exclude=None):
        require(
            ledger.spec == self.original.spec and ledger.choices == self.original.choices,
            "Choice inputs changed. Rebuild the dependency graph.",
        )
        data = {}
        for uid, o in ledger.outcomes.items():
            if uid == exclude:
                continue
            x = self.by_uid[uid]
            if self.refs[uid] != Reference.of(uid, self.artifacts[uid]):
                continue
            data["row", uid] = Feedback(x, int(o.label))
        return self.deps.rebuild(data, self.compute, previous=prior)


def compare(model, ledger, prior, rows, pairs, step):
    revised = revise(ledger, pairs, step)
    rebuilt = model.build(revised, prior)
    changed = {uid: other for pair in pairs for uid, other in (pair, pair[::-1])}
    original = {row.signal.uid: row.truth for row in rows}
    edited = [
        replace(row, truth=original[changed[row.signal.uid]]) if row.signal.uid in changed else row
        for row in rows
    ]
    oracle = fit(model.inherited.books, edited)
    full = oracle.release(model.inherited, rule="E", history=model.history)
    require(rebuilt.require(TARGET) == (oracle, full), "Incremental and full method disagree")
    desks = {model.by_uid[uid].desk for uid in changed}
    require({int(n[1]) for n in rebuilt.changed if n[0] == "desk"} == desks, "Wrong desk subset")
    require(
        {int(n[1]) for n in rebuilt.changed if n[0] == "domain"} == {d // 3 for d in desks},
        "Wrong domain subset",
    )
    return revised, rebuilt, edited


def run(source: Path, folder: Path, limit: int | None = None):
    training = Training.read(source, RECORDS)
    signal = decode(
        record_bytes(RECORDS, EXAM, C), [c.query for c in make_cases(source, EXAM)], EXAM, C
    )
    with gzip.open(ROOT / "results/primary/predictions.csv.gz", "rt", encoding="utf8") as f:
        frozen = {row["id"]: int(row["C/0/E"]) for row in csv.DictReader(f)}
    parent = json.loads((ROOT / "results/primary/delivery.json").read_bytes())["freeze"]
    result = {}
    for rep in REPLICAS:
        stats = Counter()
        origin = fit(EMPTY, training.subset(SOURCE, A, rep, 8))
        rows = training.subset(FEEDBACK, B, rep, 4)
        ledger, artifacts = journal(rows, rep, parent, folder)
        base = project(ledger, resolve=artifacts.get)
        require(base.knowledge.observations == len(rows) == 600, "Incomplete verified feedback")
        model = Handover(origin, rows, ledger, artifacts)
        initial, published = model.initial.require(TARGET)
        require(initial == fit(model.inherited.books, rows), "Checkpoint mismatch")
        for x in signal.signals:
            if replica(EXAM, x.wave) == rep:
                require(published.predict(x) == frozen[x.uid], "Mismatch on C before editing")
                stats["matched_frozen_predictions"] += 1
        require(stats["matched_frozen_predictions"] == 1200, "Missing frozen decisions")
        groups = defaultdict(list)
        for row in rows:
            x = row.signal
            groups[x.desk, x.wave].append(x.uid)
        require(len(groups) == 120 and all(len(g) == 5 for g in groups.values()), "Missing group")
        for group in sorted(groups):
            for pair in combinations(groups[group], 2):
                if limit and stats["independent"] >= limit:
                    break
                compare(model, ledger, model.initial, rows, [pair], 1)
                stats["independent"] += 1
                stats["selective_rows"] += len(model.deps.parents["desk", str(group[0])])
                stats["full_rows"] += len(rows)
                if stats["independent"] % 200 == 0:
                    print("replica", rep, stats["independent"], flush=True)
        current, checkpoint, corrected = ledger, model.initial, rows
        waves = sorted({w for _, w in groups})
        for i in range(60):
            # Simultaneous corrections in two desks. Alternate shared and separate
            # domains; consecutive steps use the preceding corrected state.
            d = i % 30
            other = d // 3 * 3 + (d + 1) % 3 if i % 2 == 0 else (d + 7) % 30
            pairs = [
                tuple(groups[k, waves[(i + j) % 4]][j : j + 2]) for j, k in enumerate((d, other))
            ]
            current, checkpoint, corrected = compare(
                model, current, checkpoint, corrected, pairs, i + 1
            )
            stats["sequential_two_desk"] += 1
            stats["sequential_selective_rows"] += sum(
                len(model.deps.parents[n]) for n in checkpoint.changed if n[0] == "desk"
            )
        current.write(folder / "revised.json")
        final = ExperienceLedger.read(folder / "revised.json", expected_head=current.head)
        require(
            model.build(final).require(TARGET) == checkpoint.require(TARGET),
            "Final replay mismatch",
        )
        require(final.at(through=ledger.head).outcomes == ledger.outcomes, "Lost initial state")
        require(
            project(final, previous=base, resolve=artifacts.get).knowledge
            == project(final, resolve=artifacts.get).knowledge,
            "Profile mismatch",
        )
        stats["prior_and_final_replayed"] += 1
        for desk in DESKS:
            absent = groups[desk, waves[0]][0]
            partial = model.build(final, checkpoint, exclude=absent)
            require(
                TARGET in partial.blocked and TARGET not in partial.values, "Stale method exposed"
            )
            require(
                model.build(final, partial).require(TARGET) == checkpoint.require(TARGET),
                "Source recovery mismatch",
            )
            stats["missing_blocked_and_restored"] += 1
        result[str(rep)] = dict(stats)
    return {
        "study": "continuity-01",
        "parent": parent,
        "complete": limit is None,
        "replicas": result,
        "totals": dict(sum((Counter(s) for s in result.values()), Counter())),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    with TemporaryDirectory() as d:
        report = run(args.source, Path(d), args.limit)
    with staged_path(args.output) as path:
        path.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf8")
    print(report["totals"])
