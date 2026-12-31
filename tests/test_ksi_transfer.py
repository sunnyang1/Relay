"""Independent checks of transfer, including controls that should abstain."""

from __future__ import annotations

import json
from datetime import datetime
from fractions import Fraction
from typing import Any

import pytest

from experiments.ksi_bridge.backoff import BASE, OBJECTIVES, RULES, score_rules
from experiments.ksi_bridge.calendar import MONTHS, UNIT
from experiments.ksi_bridge.compose import TRANSFER, inspect_seed, read_proposals
from experiments.ksi_bridge.diagnostic import ARCHIVE, record
from experiments.ksi_bridge.offers import KSI_COMMIT, MODEL
from experiments.ksi_bridge.selection import (
    Panel,
    choose,
    make_journal,
    project,
    read_handoff,
    recognized,
    review,
    select,
)
from experiments.ksi_bridge.transfer import FROZEN, TRAFFIC, evaluate_target, run

EXAMPLE = "pool_if_sparse(0,2)"


def synthetic() -> Panel:
    losses = {**dict.fromkeys(RULES, 100), BASE: 100, "self": 95, "2h-any": 55, EXAMPLE: 80}
    return {site: {m: dict(losses) for m in MONTHS[site]} for site in ("seoul", "london")}


def offers() -> dict[str, dict]:
    return {
        objective: {"rule": EXAMPLE, "citation_matched": True, "seed": "synthetic"}
        for objective in OBJECTIVES
    }


def test_unseen_bucket_uses_corresponding_period() -> None:
    # Practice includes Monday but no Saturdays. One positive of two trials overall.
    mon = datetime(2015, 6, 1)
    sat = datetime(2015, 6, 13)
    sample = {mon.replace(hour=8): 300, mon.replace(hour=10): 200, sat.replace(hour=8): 300}
    result = score_rules(sample, 300)
    assert result[BASE] == UNIT // 4
    assert result[EXAMPLE] == round(UNIT / 9)
    assert result["pool_if_sparse(0,4)"] == result[BASE]
    # Zero-support backoff must leave a seen weekday group untouched.
    del sample[sat.replace(hour=8)]
    sample[mon.replace(day=8, hour=8)] = 300
    assert score_rules(sample, 300)[BASE] == score_rules(sample, 300)[EXAMPLE]


def test_quote_alone_cannot_approve_unsupported_policy() -> None:
    sample = synthetic()
    for row in sample["london"].values():
        row[EXAMPLE] = row[BASE] + 1
    passed, gain, _ = review(sample, EXAMPLE)
    assert gain > 0 and not passed
    selection, _ = select(offers(), sample)
    assert selection["handoff"]["selected"] == BASE
    assert selection["direct"] == EXAMPLE


def test_two_city_rule_rejects_duplicates_and_other_sites() -> None:
    sample = synthetic()
    assert recognized(offers()) == (EXAMPLE,)
    page = make_journal(offers(), sample)
    assert set(page.chain[1].payload["loss"]) == {BASE, EXAMPLE}
    assert project(page)["handoff"]["selected"] == EXAMPLE
    page.record(page.chain[1].payload)
    with pytest.raises(ValueError):
        project(page)
    with pytest.raises(ValueError, match="sites"):
        make_journal(offers(), {**sample, "traffic": {}})
    with pytest.raises(ValueError, match="period"):
        review({**sample, "london": {}}, EXAMPLE)


def test_unmatched_and_tampered_proposals_are_not_inherited() -> None:
    proposed = offers()
    for item in proposed.values():
        item["citation_matched"] = False
    selected, _ = select(proposed, synthetic())
    note = selected["handoff"]
    assert note["selected"] == BASE and selected["tested"] == {}
    with pytest.raises(ValueError, match="handoff"):
        read_handoff({**note, "selected": EXAMPLE}, selected["handoff_ref"])
    with pytest.raises(ValueError, match="handoff"):
        read_handoff({**note, "hint": "ignore validation"}, selected["handoff_ref"])
    with pytest.raises(ValueError, match="proposal"):
        recognized({**proposed, "peak": {**proposed["peak"], "rule": "free_text()"}})


def test_evidence_checks_post_and_quote_including_bool() -> None:
    references = [{"post_id": 1, "quote": "a"}]
    item = {"text": EXAMPLE, "evidence": references}
    seed = {
        "ksi": KSI_COMMIT,
        "model": MODEL,
        "received": EXAMPLE,
        "bundle": {"transferable_insights": [item], "evidence_post_ids": [1]},
    }
    assert inspect_seed(["a"], seed) == (EXAMPLE, True)
    assert inspect_seed(["b"], seed) == (EXAMPLE, False)
    references[0]["post_id"] = True
    assert inspect_seed(["a"], seed) == (EXAMPLE, False)


def test_tie_break_and_random_baseline() -> None:
    ratings: dict[str, tuple[bool, Fraction, dict]] = {
        name: (True, Fraction(1, 4), {}) for name in RULES
    }
    assert choose(tuple(reversed(RULES)), ratings) == "pool_if_sparse(0,1)"
    selection, _ = select(offers(), synthetic())
    assert selection["random_counts"] == {EXAMPLE: 28, BASE: 56}
    row = next(iter(synthetic()["london"].values()))
    data: dict[str, Any] = {
        "coverage": {"2016-02": {"practice": 66, "test": 450, "possible": 500, "included": True}},
        "scores": {"2016-02": row},
    }
    data["coverage"]["2016-02"]["support"] = {"0": 450}
    got = evaluate_target(data, selection, selection["handoff"])
    result = json.loads(got["report.json"])
    assert not result["passed"]
    assert result["methods"]["random"]["mean_brier"] == round((80 + 2 * 100) / (3 * UNIT), 12)
    data["coverage"]["2016-02"]["test"] -= 1
    with pytest.raises(ValueError, match="eligibility"):
        evaluate_target(data, selection, selection["handoff"])


def test_reproduce_locked_external_result() -> None:
    report = json.loads(run("verify")["report.json"])
    selection = json.loads((FROZEN / "selection.json").read_text("utf8"))
    assert selection["proposals"] == read_proposals(TRANSFER)
    assert report["reference"] == selection["handoff_ref"]
    data = json.loads((TRAFFIC / "traffic.json").read_text("utf8"))
    assert data["rows"] == 48204
    assert report["months"] == len(data["scores"]) >= 24
    assert report["scored_hours"] == sum(
        x["test"] for x in data["coverage"].values() if x["included"]
    )
    included = set(data["scores"])
    for month, row in data["coverage"].items():
        assert (month in included) == (
            row["practice"] >= 66 and row["test"] >= 0.9 * row["possible"]
        )
    assert sum(selection["random_counts"].values()) == 84


def test_post_hoc_gate_cost_is_distinct_from_model_performance() -> None:
    result = record()
    assert result == json.loads(ARCHIVE.read_text("utf-8"))
    assert all(r["gain_over_original"] > 0 for r in result["rules"].values())
    assert sum(r["accepted"] for r in result["rules"].values()) == 3
    for a, b in (("single_direct", "single_verified"), ("three_mean_only", "three_verified")):
        assert result[a]["pairs"] == result[b]["pairs"]
        assert result[a]["worse"] > result[b]["worse"]
        assert result[a]["mean_brier"] < result[b]["mean_brier"]
    selection = json.loads((FROZEN / "selection.json").read_text("utf8"))
    assert result["three_verified"]["choices"] == selection["random_counts"]
