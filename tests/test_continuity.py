"""Local tests for the separation of verified experience, deployment and measurement."""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from experiments.continuity.cases import (
    DESKS,
    EXAM,
    FEEDBACK,
    PHASES,
    SIZE,
    SOURCE,
    Case,
    Query,
    digest,
)
from experiments.continuity.check_switch import against_best
from experiments.continuity.deliver import deliver, read_book, read_manifest
from experiments.continuity.freeze import prepare, update
from experiments.continuity.ksi_relay import AUTHOR, ROUTES, address, recover
from experiments.continuity.local import MODELS, SETTINGS
from experiments.continuity.method import (
    CLASSES,
    EMPTY,
    MODEL,
    N_OPTIONS,
    Book,
    Evidence,
    Feedback,
    Method,
    Signal,
    Trial,
    features,
    fit,
    select,
)
from experiments.continuity.panel import reevaluate, remove_round, variants
from experiments.continuity.receipts import (
    TRAIN,
    A,
    B,
    C,
    Training,
    decode,
    encoding,
    pack,
    record_bytes,
    replica,
)
from experiments.continuity.score import Judge, interval
from experiments.continuity.switch import decide

OPTIONS = ("first", "second", "third", "fourth", "fifth")


def query(desk: int = 0, wave: int = 0, y: int = 1, phase: str = SOURCE) -> Query:
    uid = digest(f"{phase}/{desk}/{wave}/{y}")[:16]
    return Query(uid, desk, wave, OPTIONS, CLASSES, f"fruit {OPTIONS[y]}")


def answer(q: Query, choice: int = 1) -> Signal:
    return Signal(
        q.uid,
        q.desk,
        q.wave,
        features(q.text),
        choice,
        tuple(0.0 if i == choice else -3.0 for i in CLASSES),
    )


def samples(phase: str = SOURCE, waves: int = 1, shift: int = 0) -> tuple[Feedback, ...]:
    return tuple(
        Feedback(answer(query(d, w, y, phase), (y + shift) % SIZE), y)
        for d in DESKS
        for w in range(waves)
        for y in CLASSES
    )


def test_handled_labels_never_enter_query_or_signal() -> None:
    case = Case(query(), 1)
    changed = replace(case, truth=3)
    assert case.query.prompt() == changed.query.prompt()
    assert not hasattr(answer(case.query), "truth")
    assert case.query.uid not in case.query.prompt()
    assert "fruit" not in repr(case)
    assert set(features("Tea, tea!")) == set(features("tea tea"))
    assert len(features("tea tea")) == 5


def test_book_from_events_is_portable_and_update_is_nonmutating() -> None:
    initial = Book()
    rows = samples()[:SIZE]
    book = initial.learn(rows[:2])
    more = book.learn(rows[2:])
    assert more == initial.learn(rows)
    assert not any(initial.counts)
    assert not book.counts[3]
    assert more.cosine(()) == (0.0,) * SIZE
    for y, e in enumerate(rows):
        assert more.options(e.signal)[0] == y
        x = replace(e.signal, choice=(y + 1) % SIZE, scores=(0.0,) * SIZE)
        assert more.options(x)[0] == y
        assert more.options(x)[-1] == x.choice


def test_current_round_never_explains_itself() -> None:
    one = fit(EMPTY, samples())
    assert all(h[0] == 1 and h[MODEL] == 5 for h in one.table.hits)
    two = fit(EMPTY, samples(waves=2, shift=1))
    assert all(h[0] == 10 and h[MODEL] == 0 for h in two.table.hits)
    assert two.table == Evidence.reduce(two.trials)
    with pytest.raises(ValueError, match="Repeated"):
        Evidence.reduce((*two.trials, two.trials[0]))
    with pytest.raises(ValueError, match="Invalid candidate"):
        Evidence.reduce((replace(two.trials[0], mask=256), *two.trials[1:]))


def test_bad_cases_are_not_silently_treated_as_failures() -> None:
    cases = samples()
    with pytest.raises(ValueError, match="duplicated"):
        fit(EMPTY, (*cases, cases[0]))
    with pytest.raises(ValueError, match="unbalanced"):
        fit(EMPTY, cases[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        fit(EMPTY, cases[SIZE:])
    with pytest.raises(ValueError, match="dimensions|descriptor"):
        Method(EMPTY, (0,))
    with pytest.raises(ValueError, match="performance table"):
        Evidence(3, ((4,) * N_OPTIONS,) * len(DESKS))


def test_equal_start_and_matched_facts_with_distinct_actors() -> None:
    source = fit(EMPTY, samples(waves=2))
    h = source.release()
    zero = update(h, source.table, None, None)
    assert all(zero[key] == h for key in ("F", "D", "E", "P", "G", "S"))
    for actor_error in (0, 1):
        data = samples(FEEDBACK, waves=2, shift=actor_error)
        new = fit(EMPTY, data)
        revised = fit(h.books, data)
        arms = update(h, source.table, revised, new)
        assert arms["D"].books is arms["E"].books
        assert arms["F"] == h and arms["N"] == new.release()
        assert arms["M"].weights == (MODEL,) * len(DESKS)
        assert arms["T"].books == revised.books
        assert arms["T0"].books == h.books


def test_centered_old_evidence_uses_the_right_desk_not_a_model_prior() -> None:
    flat = Evidence(5, ((2,) * N_OPTIONS,) * len(DESKS))
    local = Evidence(
        40, tuple(((40, 0) if d % 3 == 0 else (0, 40)) + (0,) * (N_OPTIONS - 2) for d in DESKS)
    )
    inherited = (6,) * len(DESKS)
    assert select(flat, inherited) == inherited
    assert select(flat, inherited, rule="E", history=flat) == inherited
    assert select(flat, inherited, rule="E", history=local)[:3] == (0, 1, 1)
    assert select(flat, inherited, rule="S", history=local)[:3] == (1, 1, 0)
    with pytest.raises(ValueError, match="History"):
        select(flat, rule="E")
    with pytest.raises(ValueError, match="History"):
        select(flat, rule="D", history=local)


def fake_receipt() -> tuple[dict[str, Any], dict[str, Any]]:
    q = query()
    header = {
        "phase": SOURCE,
        "model": A,
        "weights": MODELS[A][1],
        "server": "0" * 64,
        "settings": SETTINGS,
    }
    return header, {
        "id": q.uid,
        "request": digest(q.prompt()),
        "choice": 1,
        "scores": [-1, 0, -1, -1, -1],
        "input": 80,
        "cached": 76,
        "ms": 100.0,
        "missing": 0,
    }


def test_receipt_binding_and_lossless_archive(tmp_path: Path) -> None:
    header, row = fake_receipt()
    raw = (encoding(header) + "\n" + encoding(row) + "\n").encode()
    record = decode(raw, [query()], SOURCE, A)
    assert record.summary["cached"] == 76
    (tmp_path / f"{SOURCE}-{A}.jsonl").write_bytes(raw)
    pack(tmp_path, tmp_path / "packed", ((SOURCE, A),))
    assert record_bytes(tmp_path / "packed", SOURCE, A) == raw
    with pytest.raises(ValueError, match="Missing"):
        decode(raw, [query(), query()], SOURCE, A)
    with pytest.raises(ValueError, match="Unexpected model"):
        decode(raw, [query()], FEEDBACK, A)


@pytest.mark.parametrize(
    ("key", "val"),
    [
        ("choice", 4),
        ("choice", False),
        ("cached", 85),
        ("scores", [0.0, 1.0, 0.0, 0.0, 0.0]),
        ("id", "other"),
        ("request", "other"),
        ("private", "unused"),
        ("ms", -1),
    ],
)
def test_malformed_observations_fail_closed(key: str, val: Any) -> None:
    header, row = fake_receipt()
    row[key] = val
    data = (encoding(header) + "\n" + encoding(row)).encode()
    with pytest.raises(ValueError):
        decode(data, [query()], SOURCE, A)


def test_no_access_to_future_labels_or_replicas() -> None:
    t = Training({}, {(FEEDBACK, B): samples(FEEDBACK, waves=8)})
    assert {e.signal.wave for e in t.subset(FEEDBACK, B, 1, 2)} == {4, 5}
    assert replica(EXAM, 7) == 0 and replica(EXAM, 8) == 1
    with pytest.raises(ValueError, match="boundary"):
        t.subset(EXAM, B, 0, 1)
    with pytest.raises(ValueError, match="budget"):
        t.subset(FEEDBACK, B, 0, 5)


def test_journal_to_sealed_delivery_without_per_case_evidence(tmp_path: Path) -> None:
    rows = {
        (phase, actor): samples(phase, PHASES[phase][2], int(actor == B)) for phase, actor in TRAIN
    }
    seal = prepare(Training({}, rows), tmp_path)
    events = (tmp_path / "events.jsonl").read_bytes()
    manifest = read_manifest(tmp_path, seal)
    assert digest(events.decode()) == manifest["events"]
    assert json.loads(events.splitlines()[-1])["hash"] == manifest["head"]
    (tmp_path / "events.jsonl").rename(tmp_path / "offline.log")
    with pytest.raises(ValueError, match="seal"):
        read_manifest(tmp_path, "incorrect")
    with pytest.raises(ValueError, match="identifier"):
        read_book(tmp_path, "../bad")
    exams = [Case(query(d, w, 3, EXAM), 3) for d in DESKS for w in (0, 8)]
    inputs = {actor: tuple(answer(c.query, i) for c in exams) for i, actor in enumerate((A, B, C))}
    out = deliver(tmp_path, manifest, inputs)
    assert all(r["B/0/F"] == r["B/0/E"] == r["B/0/D"] for r in out.values())
    assert all(r["C/0/T"] == r["restore/0/T"] == r["B/4/T"] for r in out.values())
    assert all(r["B/0/M"] == 1 and r["A/0/M"] == 0 and r["C/0/M"] == 2 for r in out.values())
    assert len(Judge(exams, out).breakdown(list("0123456789"))) == 60
    with pytest.raises(ValueError, match="Inconsistent"):
        deliver(tmp_path, manifest, {**inputs, B: inputs[B][:-1]})
    key = manifest["cards"]["0/B/2"]["D"]["book"]
    (tmp_path / "books" / f"{key}.json.gz").write_bytes(gzip.compress(b"[]"))
    with pytest.raises(ValueError, match="frozen revision"):
        read_book(tmp_path, key)


def test_paired_retention_counts_and_domain_sample_unit() -> None:
    cases = [Case(query(d, w, 0, EXAM), 0) for d in DESKS for w in (0, 8)]
    answers = {
        c.query.uid: {"A/0/F": int(c.query.wave == 0), "B/2/E": int(c.query.desk % 3 == 2)}
        for c in cases
    }
    judge = Judge(cases, answers)
    assert judge.rates()[1]["retained"] == 20
    assert judge.rates()[1]["gained"] == 20 and judge.rates()[1]["lost"] == 10
    info = judge.compare("toy", judge.gap("B/2/E", "A/0/F"))
    assert info["wins"] == 20 and info["losses"] == 10
    assert info["delta"] == info["low"] == info["high"] == info["drop_min"] == info["drop_max"]
    with pytest.raises(ValueError, match="equal domain"):
        interval([0, 1], 2)


def test_diagnostic_panel_peels_out_the_reviewed_round() -> None:
    earlier = list(samples(waves=2))
    h = fit(EMPTY, earlier).release()
    first = [e for e in earlier if e.signal.desk == 0 and e.signal.wave == 0]
    second = [e for e in earlier if e.signal.desk == 0 and e.signal.wave == 1]
    reduced = remove_round(h.books[0], first)
    assert reduced == Book().learn(second)
    assert reduced.learn(first) == h.books[0]
    with pytest.raises(ValueError, match="not contained"):
        remove_round(Book(), first)
    assert reevaluate(h, earlier, subtract=True).table == fit(EMPTY, earlier).table
    with pytest.raises(ValueError, match="Unbalanced"):
        reevaluate(h, earlier[1:], subtract=True)


def test_diagnostic_panel_does_not_import_new_outcomes_into_the_facts_only_control() -> None:
    prior = list(samples(waves=2))
    replay = list(samples(waves=2, shift=1))
    live = list(samples(FEEDBACK, waves=2, shift=1))
    h = fit(EMPTY, prior).release()
    policies = variants(h, prior, replay, live)
    assert all(review.books == h.books for name, review in policies.items() if name != "Fresh+")
    assert policies["Fresh+"].books != h.books
    assert all(row[MODEL] == 10 for row in policies["Prior"].table.hits)
    assert all(row[MODEL] == 0 for row in policies["Replay"].table.hits)
    with pytest.raises(ValueError, match="overlap"):
        variants(h, prior, replay, prior)
    with pytest.raises(ValueError, match="Different panel"):
        variants(h, prior, live, prior)


def test_ksi_handoff_rejects_wrong_revision_evidence_and_activation() -> None:
    assert len({address(key) for key in ROUTES}) == len(ROUTES)
    plan = "1/B/2/E"
    base = {"studies": ["source"], "books": {"origin": []}}
    method = {"book": "origin", "w": [1] * 30}
    payload = {"method": method, "plan": plan, "studies": base["studies"], "deploy": False}
    row = {"text": encoding(payload), "generation": 3, "agent_id": AUTHOR, "scope": "task"}
    assert recover(base, plan, [row]) == method
    for override in (
        {"plan": "0/B/2/E"},
        {"studies": ["other"]},
        {"deploy": True},
        {"method": {"book": "wrong"}},
    ):
        with pytest.raises(ValueError, match="Outside"):
            recover(base, plan, [{**row, "text": encoding({**payload, **override})}])
    with pytest.raises(ValueError, match="source or learning"):
        recover(base, plan, [{**row, "generation": 1}])
    with pytest.raises(ValueError, match="exactly one"):
        recover(base, plan, [row, row])
    with pytest.raises(ValueError, match="Unknown"):
        address("0/missing/0/F")


def test_pooled_rule_uses_strict_cost_margin_and_no_actor_identity() -> None:
    def evidence(hits: int) -> list[Trial]:
        return [Trial(str(i), i // 10, (i // 5) % 2, 6 if i < hits else 0) for i in range(300)]

    assert decide(evidence(3))["option"] == 0
    assert decide(evidence(4))["option"] == 1
    assert decide(list(reversed(evidence(4)))) == decide(evidence(4))
    with pytest.raises(ValueError):
        decide(evidence(100)[:150])


def test_best_single_mix_is_reselected_in_each_paired_domain_resample() -> None:
    one = (1,) * 5 + (-1,) * 5
    opposite = tuple(-x for x in one)
    stats = against_best([one, opposite] + [(1,) * 10] * (N_OPTIONS - 2), 100)
    assert stats["delta"] == 0 and stats["high"] == 0 and stats["low"] < 0
    with pytest.raises(ValueError, match="Missing fixed"):
        against_best([one], 100)
