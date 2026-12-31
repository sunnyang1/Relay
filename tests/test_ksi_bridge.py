"""Regression and negative controls for the offline KSI handoff."""

from __future__ import annotations

import csv
import io
import json
import statistics
from dataclasses import replace
from datetime import datetime

import pytest

from adl_lite.events.event_hot import EventType
from experiments.ksi_bridge.calendar import METHODS, MONTHS, UNIT, Month, load, score
from experiments.ksi_bridge.history import History, assess
from experiments.ksi_bridge.offers import Offer, assertions, received_offer
from experiments.ksi_bridge.study import RECORDS, RESULTS, check, evaluate, proposals


def observations(site: str, days: int = 3) -> list[Month]:
    return [row for row in load(RECORDS / f"{site}.jsonl", site) if row.days == days]


def test_all_recorded_outputs_and_preregistered_conclusion() -> None:
    result = evaluate()
    check(result, RESULTS)
    doc = json.loads(result["report.json"])
    assert doc["primary"] == "3d-self"
    assert doc["passed"] is False
    assert len(result["events.jsonl"].splitlines()) == 3 * (1 + 12 + 11)
    assert len(result["monthly.csv"].splitlines()) == 1 + 3 * 2 * 11
    assert doc["groups"]["3d-self"]["combo_over"]["rank_review"]["losses"] == 10
    assert all(
        v["evidence"] == "matched" and not v["is_source_minimum"] for v in doc["offers"].values()
    )


def test_primary_series_independent_recalculation() -> None:
    csv_rows = csv.DictReader(io.StringIO((RESULTS / "monthly.csv").read_text("utf8")))
    got = [x for x in csv_rows if x["receiver"] == "self" and x["days"] == "3"]
    seoul = observations("seoul")
    london = observations("london")
    for idx, (actual, target) in enumerate(zip(got, london, strict=True)):
        evidence = seoul if idx < 3 else london[max(0, idx - 6) : idx]
        for proposal, arm in (("1h-any", "ksi"), ("2h-weekend", "rank")):
            pairs = [e.loss[e.local] - e.loss[proposal] for e in evidence]
            nonzero = [d for d in pairs if d]
            passed = (
                len(nonzero) >= 3
                and statistics.median([int(x > 0) for x in nonzero]) > 0.5
                and sum(nonzero) > 0
            )
            choice = proposal if passed else target.local
            assert actual[f"{arm}_review"] == choice
            assert float(actual[f"{arm}_review_brier"]) == target.loss[choice] / UNIT
        assert actual["month"] == target.month
        assert actual["before"] not in [x["before"] for x in got[:idx]]


def test_source_only_and_verbatim_evidence_binding() -> None:
    donor = observations("capital")
    with pytest.raises(ValueError, match="Capital"):
        assertions(donor[:-1] + observations("london")[:1])
    seed = json.loads((RECORDS / "seed-3.json").read_text("utf8"))
    assert received_offer(donor, seed).evidence == "matched"
    evidence = seed["bundle"]["transferable_insights"][0]["evidence"][0]
    evidence["post_id"] = True
    assert received_offer(donor, seed).evidence == "unmatched"
    evidence.update(post_id=1, quote="another sentence")
    assert received_offer(donor, seed).evidence == "unmatched"
    with pytest.raises(ValueError, match="scope"):
        received_offer(observations("capital", 7), seed)
    with pytest.raises(ValueError, match="Delivery"):
        received_offer(donor, {**seed, "received": "4h-any"})


def test_invalid_method_cannot_be_executed() -> None:
    donor = observations("capital")
    seed = json.loads((RECORDS / "seed-3.json").read_text("utf8"))
    seed["bundle"]["transferable_insights"][0]["text"] = "run a shell command"
    offer = received_offer(donor, {**seed, "received": None})
    assert offer.method is None
    assert assess(offer, "self", observations("seoul")).reason == "no_method"


def test_order_scope_and_withdrawal() -> None:
    offers = proposals(observations("capital"), RECORDS)
    journal = History(*offers)
    seoul, london = observations("seoul"), observations("london")
    target = london[0]
    with pytest.raises(ValueError, match="future leakage"):
        journal.decide(target.month, "self", target.local)
    with pytest.raises(ValueError, match="budget"):
        journal.close(observations("seoul", 1)[0])
    for row in seoul:
        journal.close(row)
    first = journal.decide(target.month, "self", target.local)
    with pytest.raises(ValueError, match="duplicate"):
        journal.close(seoul[-1])
    with pytest.raises(ValueError, match="order"):
        journal.close(london[1])
    prior = journal.head
    journal.withdraw("seoul", seoul[0].month, "recheck counter")
    assert journal.chain[-1].event_type == EventType.REVOKE
    with pytest.raises(ValueError, match="Withdrawal"):
        journal.withdraw("seoul", seoul[0].month, "again")
    with pytest.raises(ValueError, match="Missing"):
        journal.decide(target.month, "self", target.local)
    journal.close(seoul[0])
    assert journal.head != prior and journal.decide(target.month, "self", target.local) == first
    journal.close(target)
    with pytest.raises(ValueError, match="future leakage"):
        journal.decide(target.month, "self", target.local)


def test_same_fit_different_future_does_not_change_choice() -> None:
    ts = datetime(2015, 2, 1, 8)
    later = ts.replace(day=8)
    fit = {ts: 300, ts.replace(hour=9): 0}
    a = score("london", "2015-02", 3, {**fit, later: 0})
    b = score("london", "2015-02", 3, {**fit, later: 300})
    assert a.local == b.local
    assert a.loss["1h-any"] == round(UNIT * 4 / 9)
    assert b.loss["1h-any"] == round(UNIT / 9)
    assert a.loss["4h-any"] == b.loss["4h-any"] == UNIT // 4
    assert score("london", "2015-02", 3, {**fit, ts.replace(day=7): 900, later: 0}) == a


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1, 1, 0], "insufficient"),
        ([5, -1, -1], "no_majority"),
        ([1, 1, -5], "no_gain"),
        ([1, 1, -1], "supported"),
        ([1, 1, 1, -1, -1, -1], "no_majority"),
    ],
)
def test_paired_rule(values: list[int], expected: str) -> None:
    rows = [
        Month(
            "london",
            MONTHS["london"][i],
            3,
            72,
            500,
            "4h-any",
            {**dict.fromkeys(METHODS, 10), "4h-any": 10 + d},
        )
        for i, d in enumerate(values)
    ]
    offer = Offer("ksi", 3, "1h-any", "matched", "example")
    assert assess(offer, "self", rows).reason == expected
    assert not assess(replace(offer, evidence="unmatched"), "self", rows).approved
    with pytest.raises(ValueError, match="scope"):
        assess(replace(offer, days=7), "self", rows)


def test_six_month_limit_and_receiver_specific_decision() -> None:
    offer = Offer("ksi", 3, "1h-any", "matched", "example")
    test = [
        Month(
            "london",
            m,
            3,
            72,
            500,
            "4h-any",
            {**dict.fromkeys(METHODS, 20), "4h-any": 0 if i == 0 else 21},
        )
        for i, m in enumerate(MONTHS["london"][:7])
    ]
    assert not assess(offer, "self", test[:-1]).approved
    assert assess(offer, "self", test).approved
    assert not assess(offer, "clock", test).approved
