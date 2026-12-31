"""The successor must distinguish history, performance, evidence and missing inputs."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from graphlib import CycleError

import pytest

from adl_lite.experience import (
    Assessment,
    Decision,
    DependencyIndex,
    ExperienceLedger,
    Handover,
    JournalSpec,
    Knowledge,
    Outcome,
    Panel,
    Policy,
    Proposal,
    Reference,
    Terms,
    Version,
    Withdrawal,
    project,
)
from adl_lite.memory import ADLMemory
from adl_lite.models import Event, EventType

T = datetime(2025, 1, 1, tzinfo=timezone.utc)
A = Version(name="planner", revision="A")
B = Version(name="planner", revision="B")
C = Version(name="successor", revision="3")
V1 = Version(name="allocate", revision="1")
V2 = Version(name="allocate", revision="2")
SPEC = JournalSpec(
    stream="review",
    scope="private/ops",
    task=Version(name="classify", revision="3"),
    owner="ops",
    reviewers=("auditor", "counter"),
    opened_at=T,
    unit="credit",
)
POLICY = Policy(window=4, minimum=3, min_rate=0.75)


def tick(n):
    return T + timedelta(seconds=n)


def choose(i, **changes):
    fields = {
        "key": f"d{i}",
        "case_id": str(i),
        "source": "operator",
        "stage": "executed",
        "choice": "yes",
        "executor": A,
        "method": V1,
        "context": "busy",
        "visible": (("queue", "high"),),
        "cost": 2,
        "occurred_at": tick(2 * i),
        "known_at": tick(2 * i),
    }
    return Decision(**(fields | changes))


def outcome(i, **changes):
    fields = {
        "key": f"o{i}",
        "case_id": str(i),
        "source": "auditor",
        "decision": f"d{i}",
        "evidence": f"invoice-{i}",
        "label": "yes",
        "cost": 1,
        "occurred_at": tick(2 * i + 1),
        "known_at": tick(2 * i + 1),
    }
    return Outcome(**(fields | changes))


def question(view, **changes):
    query = {
        "scope": SPEC.scope,
        "task": SPEC.task,
        "head": view.head,
        "context": "busy",
        "executor": A,
        "method": V1,
    }
    return view.advise(**(query | changes))


def history(n=4):
    ledger = ExperienceLedger(SPEC)
    for i in range(n):
        ledger.append(choose(i))
        ledger.append(outcome(i))
    return ledger


def correction(ledger, i=0, **changes):
    old = ledger.outcomes[str(i)]
    fields = {
        "key": f"r{len(ledger.records)}",
        "supersedes": old.key,
        "reason": "invoice revised",
        "known_at": ledger.known_at + timedelta(seconds=1),
        "label": "no" if old.label == "yes" else "yes",
    }
    return outcome(i, **(fields | changes))


def test_late_outcome_and_revision_replay_by_knowledge_time_and_exact_head():
    book = history(0)
    book.append(choose(1))
    first = book.head
    late = outcome(1, known_at=tick(50))
    assert book.append(late)
    earlier = book.head
    assert not book.append(late)
    assert not book.at(as_of="2025-01-01T08:00:49+08:00").outcomes
    assert book.at(as_of=tick(50)).outcomes["1"] == late
    replacement = correction(book, 1, known_at=tick(50))
    book.append(replacement)
    assert book.at(as_of=tick(50)).outcomes["1"] == replacement
    assert book.at(through=earlier).outcomes["1"] == late
    assert not book.at(through=first).outcomes
    assert not book.append(late)
    assert len(book.records) == 3
    assert book.costs == 4
    with pytest.raises(ValueError, match="backwards"):
        book.append(choose(12))
    with pytest.raises(ValueError, match="head"):
        book.at(through="not-seen")
    with pytest.raises(ValueError, match="opened"):
        book.at(as_of=tick(-1))
    with pytest.raises(ValueError):
        book.at(as_of="2025-01-01T00:00:50")
    with pytest.raises(ValueError, match="before"):
        choose(10, known_at=tick(18))


def test_no_implicit_ground_truth_and_only_chosen_outcomes():
    book = history(0)
    book.append(choose(1, stage="proposal"))
    book.append(choose(2, stage="attempt"))
    with pytest.raises(ValueError, match="executed"):
        book.append(outcome(2))
    book.append(choose(3, choice="accept"))
    book.append(
        Assessment(
            key="assess",
            source="peer",
            case_id="3",
            decision="d3",
            occurred_at=tick(7),
            known_at=tick(7),
            claim="reject",
            basis="simulation",
        )
    )
    pending = project(book).knowledge
    assert (pending.pending, pending.observations, pending.total_cost) == (1, 0, 6)
    assert pending.profiles == pending.facts == ()
    book.append(outcome(3, success=False, label=None))
    view = project(book, Policy(minimum=1)).knowledge
    assert view.facts == () and view.profiles[0].action == "accept"
    assert question(view, action="accept").disposition == "pause"
    unknown = question(view, action="reject")
    assert unknown.disposition == "review" and unknown.alternative is None
    with pytest.raises(ValueError, match="one independent"):
        outcome(5, success=True)


def test_reject_duplicate_stale_cross_case_self_and_ambiguous_evidence():
    s = SPEC.model_copy(update={"reviewers": ("auditor", "planner", "operator")})
    book = ExperienceLedger(s)
    d = choose(1)
    book.append(d)
    for actor in ("planner", "operator", "unknown"):
        with pytest.raises(ValueError):
            book.append(outcome(1, source=actor))
    with pytest.raises(ValueError, match="Conflicting"):
        book.append(choose(1, choice="no"))
    with pytest.raises(ValueError, match="different decision"):
        book.append(outcome(1, decision="d2"))
    with pytest.raises(ValueError, match="already recorded"):
        book.append(choose(1, key="second"))
    book.append(outcome(1))
    with pytest.raises(ValueError, match="supersede"):
        book.append(outcome(1, key="another"))
    with pytest.raises(ValueError, match="requires a reason"):
        correction(book, 1, reason=None)
    with pytest.raises(ValueError, match="Ambiguous"):
        choose(3, visible=(("x", "1"), ("x", "2")))
    with pytest.raises(ValueError):
        choose(2, cost=-1)
    with pytest.raises(ValueError):
        choose(1, cost=2.5)
    with pytest.raises(ValueError):
        choose(1, truth="yes")


def test_model_deterioration_then_recovery_does_not_erase_business_facts():
    book = history()
    original = project(book, POLICY)
    assert question(original.knowledge).disposition == "candidate"
    for i in range(4, 8):
        book.append(choose(i, choice="no", executor=B))
        book.append(outcome(i))
    weak = project(book, POLICY, previous=original)
    assert weak.knowledge.facts[0].labels == (("yes", 8),)
    assert question(weak.knowledge, executor=B).disposition == "pause"
    assert question(weak.knowledge, executor=B).alternative == "yes"
    assert question(weak.knowledge, executor=C).disposition == "review"
    assert question(weak.knowledge, method=V2).disposition == "review"
    assert question(weak.knowledge, scope="private/another").alternative is None
    assert question(weak.knowledge, task=V1).reason == "outside_scope"
    assert question(weak.knowledge, context="quiet").reason == "unseen_context"
    assert question(original.knowledge, head=book.head).reason == "stale_revision"
    for i in range(8, 12):
        book.append(choose(i, choice="no"))
        book.append(outcome(i))
    drift = project(book, POLICY, previous=weak)
    assert question(drift.knowledge).disposition == "pause"
    for i in range(12, 16):
        book.append(choose(i))
        book.append(outcome(i))
    recovered = project(book, POLICY, previous=drift)
    assert recovered.knowledge == project(book, POLICY).knowledge
    current = question(recovered.knowledge)
    assert current.disposition == "candidate"
    p = current.performance
    assert (p.hits, p.n, p.recent_hits, p.recent_n, p.execution_cost) == (8, 12, 4, 4, 24)
    assert len(p.failures) == 4 and p.recent_interval[0] < 0.75
    assert recovered.knowledge.facts[0].n == 16
    assert question(recovered.knowledge, executor=B).disposition == "pause"


def test_late_correction_not_a_new_execution_and_withdrawal_invalidation():
    book = history(7)
    book.append(choose(7, context="quiet"))
    book.append(outcome(7))
    start = project(book, POLICY)
    book.append(correction(book))
    updated = project(book, POLICY, previous=start)
    assert ("fact", "busy") in updated.explain("0")
    assert ("candidate",) in updated.dependencies.changed
    assert ("fact", "quiet") not in updated.dependencies.changed
    assert updated.knowledge == project(book, POLICY).knowledge
    profile = question(updated.knowledge).performance
    assert (profile.n, profile.hits, profile.recent_hits) == (7, 6, 4)
    r = book.outcomes["0"]
    cancel = Withdrawal(
        key="cancel",
        case_id="0",
        target=r.key,
        source="counter",
        reason="incorrect",
        occurred_at=tick(17),
        known_at=tick(17),
    )
    book.append(cancel)
    assert not book.append(cancel)
    reduced = project(book, POLICY, previous=updated)
    assert reduced.knowledge == project(book, POLICY).knowledge
    assert (reduced.knowledge.observations, reduced.knowledge.pending) == (7, 1)
    with pytest.raises(ValueError, match="active"):
        book.append(cancel.model_copy(update={"key": "again"}))
    book.append(outcome(0, key="o0-final", known_at=tick(18)))
    assert book.at(through=start.knowledge.head).outcomes["0"] == outcome(0)
    book.append(
        cancel.model_copy(
            update={"key": "drop", "target": "d7", "case_id": "7", "known_at": tick(19)}
        )
    )
    final = project(book, POLICY, previous=reduced)
    assert final.knowledge == project(book, POLICY).knowledge
    assert ("fact", "quiet") in final.dependencies.removed
    assert question(final.knowledge, context="quiet").reason == "unseen_context"


def test_no_reuse_of_unavailable_external_evidence_or_incomplete_release(tmp_path):
    data = b"observed result"
    book = history(3)
    book.append(choose(3))
    book.append(outcome(3, artifact=Reference.of("r3", data)))
    good = project(book, POLICY, resolve={"r3": data}.get)
    for resolve in (None, {}.get, {"r3": b"incorrect"}.get):
        missing = project(book, POLICY, resolve=resolve, previous=good)
        assert missing.knowledge.unavailable == 1 and missing.knowledge.observations == 3
        assert ("candidate",) in missing.dependencies.blocked
        assert not missing.knowledge.profiles
        assert question(missing.knowledge).reason == "missing_source"
        with pytest.raises(ValueError, match="missing"):
            missing.knowledge.write(tmp_path / "bad")
        assert not (tmp_path / "bad").exists()
        repaired = project(book, POLICY, resolve={"r3": data}.get, previous=missing)
        assert repaired.knowledge.digest == good.knowledge.digest


def test_coverage_and_simulation_limits():
    book = history()
    for i in range(4, 10):
        book.append(choose(i))
    assert question(project(book, POLICY).knowledge).reason == "insufficient_coverage"
    demo = ExperienceLedger(SPEC.model_copy(update={"purpose": "simulation"}))
    demo = demo.revised(book.records.values())
    assert question(project(demo, POLICY).knowledge).reason == "simulation_only"


def test_storage_reopen_archive_and_closed_source_export(tmp_path):
    args = {
        "db_path": str(tmp_path / "e.db"),
        "cold_base_dir": tmp_path / "cold",
        "cold_threshold": 15,
    }
    mem = ADLMemory(**args)
    ledger = history(10)
    mem.store(ledger.document())
    prior = project(ledger, POLICY).knowledge
    mem.close()
    mem = ADLMemory(**args)
    chain = mem.retrieve(SPEC.stream).event_chain
    restored = ExperienceLedger.replay(chain, expected_spec=SPEC)
    assert project(restored, POLICY).knowledge == prior
    restored.append(correction(restored, 8))
    mem.store(restored.document())
    mem.close()
    restored.write(tmp_path / "all.json")
    view = ExperienceLedger.read(tmp_path / "all.json", expected_head=restored.head)
    assert project(view, POLICY).knowledge == project(restored, POLICY).knowledge
    assert project(view.at(through=prior.head), POLICY).knowledge == prior
    with pytest.raises(ValueError):
        ExperienceLedger.read(tmp_path / "all.json", expected_head=prior.head)
    with pytest.raises(ValueError):
        ExperienceLedger.read(
            tmp_path / "all.json", expected_spec=SPEC.model_copy(update={"owner": "x"})
        )


def test_foreign_envelope_or_invalid_export_is_rejected(tmp_path):
    ledger = history(1)
    chain = ledger.document().event_chain
    chain.append(
        Event(
            concept_id=SPEC.stream,
            event_type=EventType.EVIDENCE,
            actor="imposter",
            payload=chain[-1].payload,
            timestamp=chain[-1].timestamp,
        )
    )
    assert chain.verify_integrity()
    with pytest.raises(ValueError, match="envelope"):
        ExperienceLedger.replay(chain)
    with pytest.raises(ValueError, match="envelope"):
        project(ledger)
    with pytest.raises(ValueError, match="envelope"):
        ledger.write(tmp_path / "invalid.json")
    path = tmp_path / "bundle.json"
    history(2).write(path)
    bundle = json.loads(path.read_bytes())
    bundle["events"][2]["event"]["payload"]["record"]["label"] = "no"
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="history"):
        ExperienceLedger.read(path)


def test_dependency_dag_is_explicit_transitive_and_blocks_stale_results():
    a, b, x, y, r = [(i,) for i in "abxyr"]
    graph = DependencyIndex("v1", {a: (), b: (), x: (a,), y: (a, b), r: (x, y)})
    calls = []

    def compute(key, data):
        calls.append(key)
        return sum(data.values())

    before = graph.rebuild({a: 1, b: 2}, compute)
    assert before.require(r) == 4 and calls == [x, y, r]
    calls.clear()
    after = graph.rebuild({a: 1, b: 5}, compute, previous=before)
    assert after.require(r) == 7 and calls == [y, r]
    assert graph.affected([b]) == {b, y, r}
    assert graph.rebuild({a: 1, b: 5}, compute, previous=after).changed == frozenset()
    missing = graph.rebuild({a: 1}, compute, previous=after)
    assert set(missing.values) == {a, x}
    with pytest.raises(ValueError, match="Missing"):
        missing.require(r)
    assert graph.rebuild({a: 1, b: 5}, compute, previous=missing).values == after.values
    assert before.require(r) == 4
    with pytest.raises(CycleError):
        DependencyIndex("cycle", {x: (y,), y: (x,)})
    with pytest.raises(ValueError, match="Unknown"):
        DependencyIndex("bad", {x: (a,)})
    with pytest.raises(ValueError, match="Unknown"):
        graph.affected([("undefined",)])
    with pytest.raises(ValueError, match="derived"):
        graph.rebuild({r: 5}, compute)
    changed = DependencyIndex("v2", {a: (), b: (), x: (a,), y: (a, b), r: (x, y)})
    assert changed.rebuild({a: 1, b: 5}, compute, previous=after).changed == set(graph.parents)


def test_cold_process_handover_and_standalone_advice(tmp_path):
    ledger = history()
    batch = tmp_path / "batch.json"
    base = tmp_path / "base.json"
    nxt = tmp_path / "next.json"
    policy = tmp_path / "policy.json"
    package = tmp_path / "knowledge.json"
    query = tmp_path / "query.json"
    policy.write_text(POLICY.model_dump_json())

    def write(items):
        batch.write_text(
            json.dumps(
                {
                    "spec": SPEC.model_dump(mode="json"),
                    "records": [r.model_dump(mode="json") for r in items],
                }
            )
        )

    def cli(*args, success=True):
        call = subprocess.run(
            [sys.executable, "-m", "adl_lite.experience", *map(str, args)],
            capture_output=True,
            check=False,
        )
        assert call.returncode == (0 if success else 2), call.stderr
        return json.loads(call.stdout if success else call.stderr)

    write(ledger.records.values())
    ingest = cli("ingest", batch, base)
    assert ingest["added"] == 8 and ingest["head"] == ledger.head
    write([correction(ledger)])
    assert "error" in cli("ingest", batch, base, "--base", base, success=False)
    append = cli("ingest", batch, nxt, "--base", base, "--expect-head", ledger.head)
    old = cli("replay", nxt, "--through", ledger.head, "--policy", policy)
    assert old["digest"] == project(ledger, POLICY).knowledge.digest
    state = cli("replay", nxt, "--export", package, "--policy", policy, "--case", "0")
    assert ["candidate"] in state["affected"]
    assert "invoice-" not in package.read_text() and "queue" not in package.read_text()
    info = {
        "scope": SPEC.scope,
        "task": SPEC.task.model_dump(),
        "executor": A.model_dump(),
        "method": V1.model_dump(),
        "head": append["head"],
        "context": "busy",
    }
    query.write_text(json.dumps(info))
    nxt.unlink()
    base.unlink()
    batch.unlink()
    answer = cli("advise", package, query, "--digest", state["digest"])
    assert answer["disposition"] == "candidate" and answer["performance"]["hits"] == 3
    assert "error" in cli("advise", package, query, "--digest", old["digest"], success=False)
    data = json.loads(package.read_bytes())
    data["knowledge"]["total_cost"] = 0
    package.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="digest"):
        Knowledge.read(package)


def comparison_data(maintenance=1):
    ledger = ExperienceLedger(SPEC)
    for i in range(4):
        ledger.append(choose(i))
    base = Proposal(
        method=V1,
        labels=tuple((str(i), "yes") for i in range(4)),
        new_feedback=0,
        inherited_feedback=0,
        maintenance_cost=0,
    )
    update = Proposal(
        method=V2,
        labels=tuple((str(i), y) for i, y in enumerate(("no", "no", "no", "yes"))),
        new_feedback=2,
        inherited_feedback=6,
        maintenance_cost=maintenance,
    )
    terms = Terms(feedback_budget=2, minimum_cases=4, value_per_fix=4, loss_per_regression=6)
    return ledger, base, update, terms


@pytest.mark.parametrize(
    "maintenance,net,state", [(1, 1, "candidate"), (2, 0, "pause"), (None, None, "review")]
)
def test_independent_panel_balances_regressions_cost_and_corrections(maintenance, net, state):
    book, base, other, terms = comparison_data(maintenance)
    panel = Panel.freeze(book, terms, (base, other))
    pin = panel.digest
    panel = Panel.model_validate_json(panel.model_dump_json())
    with pytest.raises(ValueError, match="Missing results"):
        panel.evaluate(book, control=V1, expected_digest=pin)
    for i, s in enumerate(("no", "no", "yes", "yes")):
        book.append(outcome(i, label=s, known_at=tick(8 + i)))
    (result,) = panel.evaluate(book, control=V1, expected_digest=pin)
    assert (result.fixes, result.regressions, result.baseline_hits, result.hits) == (2, 1, 2, 3)
    assert result.gross == 2 and result.net == net and result.disposition == state
    assert result.current(book)
    with pytest.raises(ValueError, match="before ingesting"):
        Panel.freeze(book, terms, (base, other))
    with pytest.raises(ValueError, match="Unexpected"):
        panel.evaluate(book, control=V1, expected_digest="0" * 64)
    book.append(correction(book, 0))
    assert not result.current(book)
    (new,) = panel.evaluate(book, control=V1, expected_digest=pin)
    assert new.gross == -8 and new.disposition != "candidate"


def test_comparison_requires_same_inputs_and_no_invented_outcome():
    book, base, other, terms = comparison_data()
    with pytest.raises(ValueError, match="budget"):
        Panel.freeze(book, terms, (base, other.model_copy(update={"new_feedback": 3})))
    with pytest.raises(ValueError, match="Unmatched"):
        Panel.freeze(book, terms, (base, other.model_copy(update={"labels": other.labels[1:]})))
    mixed = book.revised([choose(4, executor=C)])
    with pytest.raises(ValueError, match="executor"):
        Panel.freeze(mixed, terms, (base, other))
    panel = Panel.freeze(book, terms, (base, other))
    for i in range(4):
        book.append(outcome(i, label=None, success=True, known_at=tick(8 + i)))
    with pytest.raises(ValueError, match="unchosen"):
        panel.evaluate(book, control=V1, expected_digest=panel.digest)


class LocalStore:
    def __init__(self):
        self.rows = []

    def record_insight(self, **data):
        self.rows.append(data)
        return len(self.rows)

    def query_task(self, task_id, *, generation, entry_types):
        return {
            "insights": [
                r for r in self.rows if r["task_id"] == task_id and r["generation"] == generation
            ]
        }


def test_relay_pins_scope_generation_payload_and_rejects_activation():
    store = LocalStore()
    a = history()
    old = project(a, POLICY).knowledge
    first = Handover.pin(old, 1)
    assert first.send(store, old)
    assert not first.send(store, old)
    assert first.receive(store) == old
    a.append(correction(a))
    new = project(a, POLICY).knowledge
    with pytest.raises(ValueError, match="Changed"):
        Handover.pin(new, 1).send(store, new)
    second = Handover.pin(new, 2)
    assert second.send(store, new)
    assert question(first.receive(store), head=new.head).reason == "stale_revision"
    assert second.receive(store) == new
    assert "invoice-" not in store.rows[0]["text"] and "queue" not in store.rows[0]["text"]
    with pytest.raises(ValueError, match="Missing"):
        first.model_copy(update={"scope": "private/unrelated"}).receive(store)
    text = json.loads(store.rows[1]["text"])
    store.rows[1]["text"] = json.dumps(text | {"deploy": True})
    with pytest.raises(ValueError, match="payload"):
        second.receive(store)
    store.rows.append(store.rows[0])
    with pytest.raises(ValueError, match="ambiguous"):
        first.receive(store)


def test_archived_handover_resumes_without_the_original_archive(tmp_path):
    from pathlib import Path

    from adl_lite.exceptions import ADLMemoryError

    ledger = history(13)
    origin = ADLMemory(
        str(tmp_path / "first.db"), cold_base_dir=tmp_path / "origin", cold_threshold=16
    )
    origin.store(ledger.document())
    old = project(ledger, POLICY).knowledge
    path = tmp_path / "transfer.json"
    ledger.write(path)
    original_archive = Path(ledger.document().event_chain[-1].payload["archive_file"])
    origin.close()
    original_archive.unlink()
    incoming = ExperienceLedger.read(path, expected_head=ledger.head)
    target = ADLMemory(
        str(tmp_path / "target.db"), cold_base_dir=tmp_path / "target", cold_threshold=16
    )
    target.store_with_events(incoming.document(), relocate=True)
    assert target.retrieve_chain(SPEC.stream).verify_integrity(full=True)
    assert not original_archive.exists()
    with pytest.raises(ADLMemoryError, match="already contains"):
        target.store_with_events(incoming.document(), relocate=True)
    incoming.append(correction(incoming))
    target.store(incoming.document())
    target.close()
    target = ADLMemory(
        str(tmp_path / "target.db"), cold_base_dir=tmp_path / "target", cold_threshold=16
    )
    loaded = ExperienceLedger.replay(target.retrieve_chain(SPEC.stream))
    assert project(loaded.at(through=old.head), POLICY).knowledge == old
    assert project(loaded, POLICY).knowledge == project(incoming, POLICY).knowledge
    assert loaded.outcomes["0"].label == "no"
    target.close()


def test_many_old_wins_cannot_mask_missing_recent_results_for_this_version():
    book = history(20)
    for i in range(20, 24):
        book.append(choose(i))
    view = project(book, POLICY)
    advice = question(view.knowledge)
    assert advice.disposition == "review"
    assert advice.performance.recent_n == 0
    assert advice.performance.executions == 24
    assert advice.performance.recent_rate is None and advice.performance.recent_interval is None
    for i in range(24, 32):
        book.append(choose(i, executor=B))
        book.append(outcome(i))
    book.append(outcome(23, known_at=tick(64)))
    current = project(book, POLICY, previous=view)
    assert current.knowledge == project(book, POLICY).knowledge
    assert question(current.knowledge).disposition == "review"
    assert question(current.knowledge, executor=B).disposition == "candidate"
    assert question(current.knowledge).performance.recent_n == 1
    with pytest.raises(ValueError, match="separate task"):
        book.append(outcome(21, known_at=tick(65), label=None, success=True))


def test_current_feedback_coverage_is_measured_per_executor():
    book = history(24)
    for i in range(24, 30):
        book.append(choose(i, executor=B))
        if i % 2:
            book.append(outcome(i))
    advice = question(
        project(book, Policy(window=6, minimum=3, min_coverage=0.75)).knowledge, executor=B
    )
    assert advice.reason == "insufficient_recent_coverage"
    assert advice.performance.recent_executions == 6
    assert advice.performance.execution_cost == 12


def test_workshop_fixture_replays_after_export(tmp_path):
    from examples.experience_handover import generate

    folder = tmp_path / "demo"
    result = generate(folder)
    before, pending, current = result["history"]
    assert [v["n"] for v in (before, pending, current)] == [8, 7, 8]
    assert result["executor_status"] == {
        "regular": "candidate",
        "reversed": "pause",
        "unseen": "review",
    }
    old = ExperienceLedger.read(folder / "history.json", through=before["head"])
    assert old.outcomes["7"].label == "fits"
    latest = ExperienceLedger.read(folder / "history.json", expected_head=current["head"])
    assert latest.outcomes["7"].label == "over"
    with pytest.raises(FileExistsError):
        generate(folder)
