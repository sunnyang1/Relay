"""Freeze a small handoff after paired evidence review, before any traffic scoring."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
from typing import Any

from adl_lite.events.event_hot import EventType

from .backoff import BASE, OBJECTIVES, RULES
from .calendar import MONTHS, UNIT
from .history import REVIEWER, Journal
from .offers import fingerprint

Panel = dict[str, dict[str, dict[str, int]]]
SITES = ("seoul", "london")


def review(panel: Panel, rule: str) -> tuple[bool, Fraction, dict[str, Any]]:
    if set(panel) != set(SITES) or rule not in RULES:
        raise ValueError("Only validation cities and known rules are allowed")
    passed = True
    value = Fraction()
    details = {}
    for site in SITES:
        if set(panel[site]) != set(MONTHS[site]):
            raise ValueError("Incomplete verification period")
        diffs = [row[BASE] - row[rule] for row in panel[site].values()]
        wins = sum(d > 0 for d in diffs)
        losses = sum(d < 0 for d in diffs)
        gain = Fraction(sum(diffs), len(diffs) * UNIT)
        ok = wins + losses >= 3 and wins > losses and gain > 0
        passed &= ok
        value += gain / len(SITES)
        details[site] = {
            "wins": wins,
            "ties": diffs.count(0),
            "losses": losses,
            "gain": round(float(gain), 12),
            "passed": ok,
        }
    return passed, value, details


def choose(
    candidates: tuple[str, ...], ratings: dict[str, tuple[bool, Fraction, dict[str, Any]]]
) -> str:
    accepted = [r for r in candidates if ratings[r][0]]
    return min(accepted, key=lambda r: (-ratings[r][1], RULES[r]), default=BASE)


def recognized(offers: dict[str, dict[str, Any]]) -> tuple[str, ...]:
    if set(offers) != set(OBJECTIVES):
        raise ValueError("Incomplete proposal set")
    usable = []
    for goal in OBJECTIVES:
        row = offers[goal]
        if (
            set(row) != {"rule", "citation_matched", "seed"}
            or type(row["citation_matched"]) is not bool
            or not row["seed"]
            or row["rule"] is not None
            and row["rule"] not in RULES
        ):
            raise ValueError("Malformed proposal")
        if row["citation_matched"] and row["rule"] is not None and row["rule"] not in usable:
            usable.append(row["rule"])
    return tuple(usable)


def verify_measurement(losses: dict[str, int], allowed: set[str]) -> None:
    if set(losses) != allowed or any(
        type(x) is not int or x < 0 or x > UNIT for x in losses.values()
    ):
        raise ValueError("Wrong scope, incomplete or invalid loss vector")


def make_journal(offers: dict[str, dict[str, Any]], evidence: Panel) -> Journal:
    candidates = recognized(offers)
    if set(evidence) != set(SITES):
        raise ValueError("Unexpected verification sites")
    journal = Journal(
        "backoff-handoff", "calendar-02", {"days": 3, "primary": BASE, "offers": offers}
    )
    for site in SITES:
        if set(evidence[site]) != set(MONTHS[site]):
            raise ValueError("Unexpected month")
        for month in MONTHS[site]:
            losses = evidence[site][month]
            verify_measurement(losses, {BASE, "2h-any", "self", *RULES})
            journal.record(
                {"site": site, "month": month, "loss": {m: losses[m] for m in (BASE, *candidates)}}
            )
    return journal


def project(journal: Journal) -> dict[str, Any]:
    journal.verify()
    reg = journal.chain[0]
    if (
        reg.actor != "local.handoff"
        or reg.event_type != EventType.REGISTER
        or reg.payload["protocol"] != "calendar-02"
        or reg.payload["days"] != 3
        or reg.payload["primary"] != BASE
    ):
        raise ValueError("Different study")
    candidates = recognized(reg.payload["offers"])
    evidence: Panel = {s: {} for s in SITES}
    keys = [(s, month) for s in SITES for month in MONTHS[s]]
    for pair, item in zip(keys, journal.chain.events[1:], strict=True):
        payload = item.payload
        if (
            item.event_type != EventType.EVIDENCE
            or item.actor != REVIEWER
            or (payload["site"], payload["month"]) != pair
        ):
            raise ValueError("Wrong feedback order or provenance")
        verify_measurement(payload["loss"], {BASE, *candidates})
        evidence[pair[0]][pair[1]] = payload["loss"]
    ratings = {r: review(evidence, r) for r in candidates}
    selected = choose(candidates, ratings)
    return {
        "tested": {r: grades[2] for r, grades in ratings.items()},
        "handoff": {
            "days": 3,
            "primary": BASE,
            "selected": selected,
            "scope": "calendar-02/three-day",
            "head": journal.head,
        },
    }


def select(
    offers: dict[str, dict[str, Any]], evidence: Panel, *, rust: bool = False
) -> tuple[dict[str, Any], str]:
    journal = make_journal(offers, evidence)
    primary = project(journal)
    ratings = {r: review(evidence, r) for r in RULES}
    fixed = tuple(k for k, (n, _) in RULES.items() if n == 0)
    random = Counter(choose(c, ratings) for c in combinations(RULES, 3))
    direct = next((offers[g]["rule"] for g in OBJECTIVES if offers[g]["rule"] is not None), BASE)
    if primary["handoff"]["selected"] != choose(recognized(offers), ratings):
        raise ValueError("Non-reproducible decision")
    return {
        "proposals": offers,
        **primary,
        "handoff_ref": fingerprint(primary["handoff"]),
        "direct": direct,
        "fixed": choose(fixed, ratings),
        "all": choose(tuple(RULES), ratings),
        "random_counts": dict(sorted(random.items())),
        "diagnostic_reviews": {r: v[2] for r, v in ratings.items()},
    }, journal.export(rust=rust)


def read_handoff(handoff: dict[str, Any], reference: str) -> str:
    selected = handoff.get("selected")
    if (
        selected not in (*RULES, BASE)
        or set(handoff) != {"days", "primary", "selected", "scope", "head"}
        or handoff["days"] != 3
        or handoff["primary"] != BASE
        or handoff["scope"] != "calendar-02/three-day"
        or not handoff["head"]
        or fingerprint(handoff) != reference
    ):
        raise ValueError("Invalid handoff")
    return str(selected)
