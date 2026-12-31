"""Paired prequential replay of the six registered policies."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .calendar import BUDGETS, MONTHS, UNIT, Month, build, dump, load
from .history import History, Review, choices
from .offers import Offer, canonical, fingerprint, ranked_offer, received_offer

RECORDS = Path(__file__).with_name("records")
RESULTS = Path(__file__).with_name("results")
ARMS = ("own", "ksi", "rank", "rank_review", "ksi_review", "rolling")
CHALLENGERS = ("own", "ksi", "rank_review")


def proposals(donor: list[Month], folder: Path) -> tuple[Offer, Offer]:
    days = donor[0].days
    capture = json.loads((folder / f"qwen-{days}.json").read_text("utf8"))
    receipt = json.loads((folder / f"seed-{days}.json").read_text("utf8"))
    if fingerprint(capture) != receipt["capture"]:
        raise ValueError("Answer and seed do not correspond")
    return received_offer(donor, receipt), ranked_offer(donor)


def _compare(series: list[dict[str, int]], arm: str) -> dict[str, Any]:
    diffs = [r[arm] - r["ksi_review"] for r in series]
    wins = sum(d > 0 for d in diffs)
    ties = diffs.count(0)
    return {
        "gain": round(sum(diffs) / (UNIT * len(diffs)), 12),
        "wins": wins,
        "ties": ties,
        "losses": len(diffs) - wins - ties,
    }


def _transitions(history: list[Review]) -> dict[str, int]:
    approvals = [r.approved for r in history]
    switches = list(zip(approvals[:-1], approvals[1:], strict=True))
    return {
        "approved": sum(approvals),
        "stopped": switches.count((True, False)),
        "started_or_resumed": switches.count((False, True)),
    }


def _summary(scores: list[dict[str, int]], reviews: list[dict[str, Review]]) -> dict[str, Any]:
    contrasts = {a: _compare(scores, a) for a in ARMS if a != "ksi_review"}
    return {
        "mean_brier": {
            a: round(sum(row[a] for row in scores) / (UNIT * len(scores)), 12) for a in ARMS
        },
        "combo_over": contrasts,
        "use": {k: _transitions([r[k] for r in reviews]) for k in ("ksi", "rank")},
        "meets_criterion": all(
            contrasts[a]["gain"] > 0 and contrasts[a]["wins"] >= 8 for a in CHALLENGERS
        ),
    }


def _row(
    observation: Month,
    receiver: str,
    head: str,
    methods: dict[str, str],
    reviews: dict[str, Review],
    scores: dict[str, int],
) -> dict[str, Any]:
    return {
        "days": observation.days,
        "receiver": receiver,
        "month": observation.month,
        "test": observation.test,
        "before": head,
        **{k: methods[k] for k in ARMS},
        **{f"{p}_{k}": v for p, review in reviews.items() for k, v in asdict(review).items()},
        **{k + "_brier": scores[k] / UNIT for k in ARMS},
    }


def evaluate(
    *, archives: Path | None = None, captures: Path = RECORDS, rust: bool = False
) -> dict[str, str]:
    panel = {}
    for site in MONTHS:
        data = load(RECORDS / (site + ".jsonl"), site)
        if archives is not None and dump(build(archives, site)) != dump(data):
            raise ValueError(f"Published scores differ from the hourly source for {site}")
        panel[site] = data

    report: dict[str, Any] = {"primary": "3d-self", "offers": {}, "groups": {}, "heads": {}}
    events = []
    output = []
    for days in BUDGETS:
        donor, closed, target = ([m for m in panel[site] if m.days == days] for site in MONTHS)
        ksi, ranked = proposals(donor, captures)
        report["offers"][str(days)] = {
            "ksi": ksi.method,
            "evidence": ksi.evidence,
            "rank": ranked.method,
            "is_source_minimum": ksi.method == ranked.method,
        }
        chain = History(ksi, ranked)
        for observed in closed:
            chain.close(observed)

        receivers = ("clock", "self")
        scores: dict[str, list[dict[str, int]]] = {r: [] for r in receivers}
        decisions: dict[str, list[dict[str, Review]]] = {r: [] for r in receivers}
        for observation in target:
            for receiver in receivers:
                methods, reviews = chain.decide(observation.month, receiver, observation.local)
                direct = choices((ksi, ranked), closed, receiver, observation.local)
                if (methods, reviews) != direct:
                    raise ValueError("Evidence replay diverged from the same in-memory rule")
                losses = {k: observation.loss[methods[k]] for k in ARMS}
                scores[receiver].append(losses)
                decisions[receiver].append(reviews)
                output.append(_row(observation, receiver, chain.head, methods, reviews, losses))
            chain.close(observation)
            closed.append(observation)
        for receiver in receivers:
            report["groups"][f"{days}d-{receiver}"] = _summary(
                scores[receiver], decisions[receiver]
            )
        report["heads"][str(days)] = chain.head
        events.append(chain.export(rust=rust))

    report["passed"] = report["groups"][report["primary"]]["meets_criterion"]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)
    return {
        "report.json": json.dumps(report, indent=2, sort_keys=True) + "\n",
        "monthly.csv": stream.getvalue(),
        "events.jsonl": "".join(events),
    }


def check(results: dict[str, str], folder: Path) -> None:
    for name, expected in results.items():
        if expected != (folder / name).read_text("utf8"):
            raise ValueError(f"Replay mismatch in {name}")


def describe(results: dict[str, str]) -> str:
    doc = json.loads(results["report.json"])
    return canonical(
        {
            "passed": doc["passed"],
            "group": doc["primary"],
            "scores": doc["groups"][doc["primary"]]["mean_brier"],
        }
    )
