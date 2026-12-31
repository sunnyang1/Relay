"""Retrospective stress test using frozen, common first choices. No new model calls.

The existing continuity predictions were already evaluated. K at positive C budgets
is a supplementary fixed 0.25 mixture on exactly the same updated books.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from datetime import timedelta
from pathlib import Path

from continuity.cases import DESKS, EXAM, FEEDBACK, NEXT, REPLICAS, SOURCE, digest, make_cases
from continuity.method import EMPTY, MIX, Method, fit
from continuity.receipts import A, B, C, Training, decode, record_bytes, replica
from continuity.score import interval

from adl_lite.experience import (
    Decision,
    ExperienceLedger,
    JournalSpec,
    Outcome,
    Panel,
    Proposal,
    Terms,
    Version,
)
from adl_lite.storage.atomic import staged_path

from .corrections import EPOCH, RECORDS, ROOT, require

# Only C/1 and C/2 need a new fixed-mixture reference. All other predictions
# are original sealed answers; the same C proposal is reused for every method.
PANELS = {
    "B/2": (
        B,
        {
            "revised": "E",
            "no_prior_scores": "D",
            "A_only": "F",
            "local": "N",
            "simple": "K",
            "facts": "T",
            "raw": "M",
        },
    ),
    "C/0": (
        C,
        {
            "revised": "E",
            "no_prior_scores": "D",
            "A_only": "H",
            "B_only": "N",
            "facts_with_A_weights": "facts",
            "simple": "K",
            "facts": "T",
            "raw": "M",
        },
    ),
    "C/1": (
        C,
        {
            "revised": "E_B",
            "no_prior_scores": "D_B",
            "A_only": "E_A",
            "local": "N",
            "simple": "K",
            "facts": "T_B",
            "raw": "M",
        },
    ),
    "C/2": (
        C,
        {
            "revised": "E_B",
            "no_prior_scores": "D_B",
            "A_only": "E_A",
            "local": "N",
            "simple": "K",
            "facts": "T_B",
            "raw": "M",
        },
    ),
    "restore/0": (
        A,
        {
            "revised": "E",
            "no_prior_scores": "D",
            "A_only": "H",
            "B_only": "N",
            "facts_with_A_weights": "facts",
            "simple": "K",
            "facts": "T",
            "raw": "M",
        },
    ),
}


def supplementary(training, signals):
    extra = {}
    for rep in REPLICAS:
        origin = fit(EMPTY, training.subset(SOURCE, A, rep, 8)).release()
        parent = fit(origin.books, training.subset(FEEDBACK, B, rep, 4)).books
        subset = [x for x in signals if replica(EXAM, x.wave) == rep]
        for n in (0, 1, 2):
            books = fit(parent, training.subset(NEXT, C, rep, n)).books if n else parent
            rule = Method(books, (MIX.index(0.25),) * len(DESKS))
            for x in subset:
                extra[x.uid, n] = str(rule.predict(x))
    return extra


def decisions(stage, batch):
    model = PANELS[stage][0]
    journal = ExperienceLedger(
        JournalSpec(
            stream="clinc-" + stage.replace("/", "-"),
            scope="private/continuity",
            owner="archive",
            reviewers=("dataset",),
            opened_at=EPOCH,
            task=Version(name="clinc", revision="handoff-01"),
            unit="equivalent_fix",
        )
    )
    for i, x in enumerate(batch.signals):
        when = EPOCH + timedelta(seconds=i)
        journal.append(
            Decision(
                key="choice/" + x.uid,
                case_id=x.uid,
                source="runner",
                occurred_at=when,
                known_at=when,
                stage="executed",
                context=str(x.desk),
                visible=(("wave", str(x.wave)),),
                executor=Version(name=model, revision=batch.summary["weights"]),
                method=Version(name="first-choice", revision=batch.summary["sha256"]),
                choice=str(x.choice),
            )
        )
    return journal


def freeze(stage, batch, rows, extra, seal):
    journal = decisions(stage, batch)
    actor, level = stage.split("/")
    n = int(level)
    offers = []
    for name, key in PANELS[stage][1].items():
        if name == "simple" and actor == "C" and n:
            answers = tuple((uid, extra[uid, n]) for uid in journal.choices)
            rev = f"fixed-mix-0.25/{stage}/{seal}"
        else:
            column = f"{stage}/{key}"
            answers = tuple((uid, rows[uid][column]) for uid in journal.choices)
            rev = f"{column}/{seal}"
        if name == "raw":
            require(
                all(journal.choices[u].choice == label for u, label in answers),
                "Controls use different first choices",
            )
        initial = 0 if name in ("raw", "local", "B_only") else 2400
        after = 1200 if actor != "B" and name not in ("A_only", "local", "raw") else 0
        used = 0 if name == "raw" or (actor == "B" and name == "A_only") else 300 * n
        offers.append(
            Proposal(
                method=Version(name=name, revision=rev),
                labels=answers,
                new_feedback=used,
                inherited_feedback=initial + after,
                maintenance_cost=None,
            )
        )
    terms = Terms(
        feedback_budget=n * 300, minimum_cases=2400, value_per_fix=1, loss_per_regression=1
    )
    panel = Panel.freeze(journal, terms, tuple(offers))
    return journal, panel, panel.digest


def score(locked, truth, groups):
    journal, panel, seal = locked
    for i, (uid, d) in enumerate(journal.choices.items()):
        at = EPOCH + timedelta(seconds=len(truth) + i)
        journal.append(
            Outcome(
                key="truth/" + uid,
                case_id=uid,
                source="dataset",
                occurred_at=at,
                known_at=at,
                decision=d.key,
                evidence="clinc/" + uid,
                label=truth[uid],
            )
        )
    revised = next(p for p in panel.proposals if p.method.name == "revised")
    judgments = panel.evaluate(journal, control=revised.method, expected_digest=seal)
    methods = {p.method.name: p for p in panel.proposals}
    hits = {
        key: sum(label == truth[uid] for uid, label in proposal.labels)
        for key, proposal in methods.items()
    }
    contrast = {}
    for check in judgments:
        # Report the revision relative to each control, reversing panel orientation.
        name = check.challenger.name
        wins, losses = check.regressions, check.fixes
        require(
            check.baseline_hits == hits["revised"]
            and check.hits == hits[name]
            and check.gross == losses - wins
            and check.net is None,
            "Paired check failed",
        )
        other = dict(methods[name].labels)
        differences = [0] * 10
        splits = [0] * 2
        for uid, label in revised.labels:
            domain, rep = groups[uid]
            change = int(label == truth[uid]) - int(other[uid] == truth[uid])
            differences[domain] += change
            splits[rep] += change
        contrast[name] = {
            "fixed": wins,
            "broken": losses,
            "change": wins - losses,
            "if_regression_costs_2": wins - 2 * losses,
            "if_regression_costs_5": wins - 5 * losses,
            "by_history": splits,
            "paired_interval_pp": interval(differences, len(truth)),
        }
    return {
        "panel": seal,
        "head": journal.head,
        "n": len(truth),
        "budget": panel.terms.feedback_budget,
        "historical_labels": {k: v.inherited_feedback for k, v in methods.items()},
        "current_labels": {k: v.new_feedback for k, v in methods.items()},
        "hits": hits,
        "revised_minus": contrast,
        "net": None,
        "disposition": "review",
    }


def run(source: Path):
    root = ROOT / "results/primary"
    delivery = json.loads((root / "delivery.json").read_bytes())
    raw = gzip.decompress((root / "predictions.csv.gz").read_bytes()).decode()
    require(digest(raw) == delivery["deliveries"], "Changed original predictions")
    rows = {row["id"]: row for row in csv.DictReader(io.StringIO(raw))}
    queries = [case.query for case in make_cases(source, EXAM)]
    require(set(rows) == {q.uid for q in queries} and len(rows) == 2400, "Exam coverage differs")
    training = Training.read(source, RECORDS)
    batches = {
        name: decode(record_bytes(RECORDS, EXAM, name), queries, EXAM, name) for name in (A, B, C)
    }
    extra = supplementary(training, batches[C].signals)
    require(
        all(row["C/0/K"] == extra[uid, 0] for uid, row in rows.items()), "Fixed control diverged"
    )
    locked = {
        s: freeze(s, batches[model], rows, extra, delivery["freeze"])
        for s, (model, _) in PANELS.items()
    }
    truth = {case.query.uid: str(case.truth) for case in make_cases(source, EXAM)}
    groups = {x.uid: (x.desk // 3, replica(EXAM, x.wave)) for x in queries}
    result = {stage: score(data, truth, groups) for stage, data in locked.items()}
    baseline = sum(row["A/0/F"] == truth[uid] for uid, row in rows.items())
    target = baseline - len(rows) // 100
    crossed = {}
    for name in ("A_only", "revised", "local", "raw", "simple", "no_prior_scores", "facts"):
        crossed[name] = next(
            (
                result[stage]["budget"]
                for stage in ("C/0", "C/1", "C/2")
                if result[stage]["hits"].get(name, result[stage]["hits"]["raw"]) >= target
            ),
            None,
        )
    primary = result["B/2"]["revised_minus"]["no_prior_scores"]
    recovery = result["restore/0"]["revised_minus"]["A_only"]
    original = json.loads((root / "decision.json").read_bytes())
    for compare, prior in ((primary, original["primary"]), (recovery, original["recovery"])):
        require(
            compare["fixed"] == prior["wins"]
            and compare["broken"] == prior["losses"]
            and compare["paired_interval_pp"]["low"] == prior["low"],
            "Original paired comparison changed",
        )
    amounts = {
        k: {field: v[field] for field in ("calls", "output", "input", "cached", "seconds")}
        for k, v in training.stats.items()
        if k in (f"{SOURCE}-{A}", f"{FEEDBACK}-{B}", f"{NEXT}-{C}")
    }
    return {
        "kind": "retrospective",
        "original": delivery["deliveries"],
        "new_model_calls": 0,
        "original_training_receipts": amounts,
        "A_initial_hits": baseline,
        "target_hits": target,
        "first_total_C_feedback": crossed,
        "panels": result,
        "money_and_maintenance_costs_known": False,
        "automatic_activation": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    opts = p.parse_args()
    data = run(opts.source)
    with staged_path(opts.output) as output:
        output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(data["first_total_C_feedback"])
    for stage, item in data["panels"].items():
        print(stage, item["hits"])
