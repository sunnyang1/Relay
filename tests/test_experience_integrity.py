"""A successor must see the same evidence after execution, ingestion and storage."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from adl_lite.action_executor import ActionExecutor
from adl_lite.events.calibration import MARGINCalibrator
from adl_lite.events.consensus import ConsensusEngine
from adl_lite.events.crdt import CRDTState, merge_event_chains
from adl_lite.evidence.attestation import (
    AttestationIndex,
    AttestationValidator,
    capability_backed,
    feed_calibrator,
    refute_status,
)
from adl_lite.evidence.replay import append_attestation
from adl_lite.ld_proof import generate_keypair, verify_event_proof
from adl_lite.memory import ADLMemory
from adl_lite.models import (
    ADLActionBlock,
    ADLDocument,
    ADLFrontMatter,
    ADLType,
    DiscoveryStatus,
    Event,
    EventChain,
    EventType,
)
from adl_lite.ontology import default_ontology
from adl_lite.parser import parse_text

CAP = "allocation"
ZERO = datetime(2025, 1, 1, tzinfo=timezone.utc)


def add(chain, kind, actor="reviewer", **payload):
    event = Event(
        concept_id=chain.concept_id,
        event_type=kind,
        actor=actor,
        timestamp=(ZERO + timedelta(seconds=len(chain))).isoformat(),
        payload=payload,
    )
    chain.append(event)
    return event


def history(n=2):
    chain = EventChain(CAP)
    add(chain, EventType.REGISTER, "desk", scope="public")
    add(chain, EventType.VALIDATE, confidence=0.95)
    for i in range(n - 2):
        add(chain, EventType.EVIDENCE, case=i)
    return chain


def document(chain):
    return ADLDocument(
        front_matter=ADLFrontMatter.from_chain(chain, ADLType.CONCEPT, {}),
        event_chain=chain,
        markdown_body="First method",
    )


def test_proposal_and_rejection_never_approve():
    action = ADLActionBlock(action="validate", actor="reviewer")
    doc = ADLDocument(
        front_matter=ADLFrontMatter(adl_type=ADLType.CONCEPT, adl_id=CAP, confidence=0.25),
        action_blocks=[action],
    )
    assert doc.event_chain.status == DiscoveryStatus.PROVISIONAL
    ActionExecutor(default_ontology()).execute_pending(doc)
    assert doc.actions[0].exec_status.value == "failed"
    engine = ConsensusEngine()
    assert engine.register(doc).status == DiscoveryStatus.PROVISIONAL
    assert not doc.event_chain.validators
    assert not ADLDocument.model_validate_json(doc.model_dump_json()).event_chain.validators


def test_validation_confidence_is_not_accuracy(tmp_path):
    cal = MARGINCalibrator(tmp_path / "cal.yml")
    exe = ActionExecutor(default_ontology(), cal)
    doc = ADLDocument(
        front_matter=ADLFrontMatter(
            adl_type=ADLType.CONCEPT, adl_id=CAP, confidence=0.8, validators=["other"]
        )
    )
    vote = ADLActionBlock(action="validate", actor="reviewer", params={"confidence": 0.95})
    exe.execute_one(doc, vote)
    assert vote.exec_status.value == "executed"
    exe.execute_one(doc, vote)
    assert len([e for e in doc.event_chain if e.event_type == EventType.VALIDATE]) == 1
    assert cal.get_accuracy("reviewer") == 0.5
    cal.update_accuracy("reviewer", 0.91)
    exe.execute_one(
        doc, ADLActionBlock(action="deprecate", actor="reviewer", params={"reason": "retired"})
    )
    assert cal.get_accuracy("reviewer") == 0.91


def test_no_double_counting_repeated_attestations_or_pending_scopes(tmp_path):
    chain = history()
    for actor, verdict in (("one", "confirm"), ("two", "refute")):
        add(
            chain,
            EventType.ATTEST,
            actor,
            subject_execution="s",
            method="manual",
            verdict=verdict,
            evidence_ref="receipt",
        )
    path = tmp_path / "cal.yml"
    assert feed_calibrator(chain.events, MARGINCalibrator(path)) == 1
    assert feed_calibrator(chain.events, MARGINCalibrator(path)) == 0
    assert MARGINCalibrator(path).get_accuracy("one", "attestation") == pytest.approx(0.35)
    add(chain, EventType.ATTEST, "three", subject_execution="s", method="manual", verdict="confirm")
    add(
        chain,
        EventType.ATTEST,
        "four",
        subject_execution="s",
        method="manual",
        verdict="refute",
        evidence_ref="reason",
    )
    index = AttestationIndex(chain.events, AttestationValidator())
    assert not capability_backed(chain, index)
    assert not refute_status(chain, index)["proposal"]


def test_new_writer_preserves_profiles_and_calibration_replays_once(tmp_path):
    path = tmp_path / "profiles.yml"
    MARGINCalibrator(path).update_accuracy("old", 0.9, "sales")
    MARGINCalibrator(path).update_accuracy("new", 0.3, "marketing")
    assert MARGINCalibrator(path).get_accuracy("old", "sales") == 0.9
    observation = Event(
        concept_id=CAP,
        event_type=EventType.CALIBRATE,
        actor="old",
        payload={"observed_accuracy": 0, "context": "sales"},
    )
    for _ in range(2):
        MARGINCalibrator(path).apply_calibration_event(observation)
    assert MARGINCalibrator(path).get_accuracy("old", "sales") == pytest.approx(0.63)


def test_merge_preserves_both_sources_and_breaks_ties_deterministically():
    a = history()
    b = EventChain(CAP, [e.model_copy(deep=True) for e in a])
    add(a, EventType.EVIDENCE, "A", case="A")
    add(b, EventType.EVIDENCE, "B", case="B")
    before = [c.history() for c in [a, b]]
    ab, ba = merge_event_chains(a, b), merge_event_chains(b, a)
    assert all(c.verify_integrity() for c in (a, b, ab, ba))
    assert before == [c.history() for c in [a, b]]
    assert ab.history() == ba.history()
    assert CRDTState.from_chain(a).merge(CRDTState.from_chain(b)).evidence_count == 2


@pytest.mark.parametrize("cold", [False, True])
def test_signed_reviews_survive_reopen(tmp_path, cold):
    chain = history()
    review = Event(
        concept_id=CAP,
        event_type=EventType.ATTEST,
        actor="auditor",
        payload={"method": "manual", "verdict": "confirm", "subject_execution": "job-1"},
    )
    append_attestation(chain, review, private_key=generate_keypair())
    for i in range(20):
        add(chain, EventType.EVIDENCE, case=i)
    assert chain.verify_integrity()
    args = {
        "db_path": str(tmp_path / "data.db"),
        "cold_threshold": 15 if cold else None,
        "cold_base_dir": tmp_path / "cold",
    }
    mem = ADLMemory(**args)
    mem.store_with_events(document(chain))
    mem.close()
    mem = ADLMemory(**args)
    restored = mem.retrieve_chain(CAP)
    assert restored[2].proof == review.proof and verify_event_proof(restored[2])
    assert restored.verify_integrity() and restored.verify_integrity(full=True)
    mem.close()


def test_saved_prefix_then_archive_then_reopen_then_grow(tmp_path):
    args = {
        "db_path": str(tmp_path / "replica.db"),
        "cold_threshold": 15,
        "cold_base_dir": tmp_path / "cold",
    }
    mem = ADLMemory(**args)
    chain = history(10)
    mem.store_with_events(document(chain))
    for i in range(12):
        add(chain, EventType.EVIDENCE, case=i + 8)
    ids = [e.event_id for e in chain]
    mem.store_with_events(document(chain))
    mem.close()
    mem = ADLMemory(**args)
    expanded = mem.retrieve_chain(CAP)
    assert [e.event_id for e in expanded][:-1] == ids
    assert expanded.verify_integrity(full=True)
    assert len(mem.history(CAP)) == len(expanded)
    assert expanded.status == DiscoveryStatus.VALIDATED
    doc = mem.retrieve(CAP)
    assert doc.front_matter.confidence == 0.95 and doc.front_matter.validators == ["reviewer"]
    assert doc.event_chain.history() == expanded.history()
    assert mem.version_at(CAP, ZERO.isoformat()).status == DiscoveryStatus.PROVISIONAL
    assert mem.version_at(CAP, "2025-01-01T08:00:00+08:00").status == DiscoveryStatus.PROVISIONAL
    old = mem.version_at(CAP, (ZERO + timedelta(seconds=6)).isoformat())
    assert len(old.event_chain) == 7 and old.status == DiscoveryStatus.VALIDATED
    mem.store_with_events(doc)
    assert len(mem.history(CAP)) == len(expanded)
    for i in range(18):
        add(doc.event_chain, EventType.EVIDENCE, case=i + 20)
    mem.store_with_events(doc)
    full = mem.retrieve_chain(CAP)
    assert [e.event_id for e in full][: len(ids)] == ids
    assert full.verify_integrity(full=True)
    assert len({e.event_id for e in full}) == len(full) == 42
    mem.close()


def test_utc_cutoff_and_late_arrivals(tmp_path):
    mem = ADLMemory(cold_base_dir=tmp_path / "cold")
    chain = history()
    mem.store_with_events(document(chain))
    assert mem.version_at(CAP, "2025-01-01T08:00:00+08:00").status == DiscoveryStatus.PROVISIONAL
    assert mem.version_at(CAP, "2025-01-01T00:00:01Z").status == DiscoveryStatus.VALIDATED
    mem.close()


def test_l3_assertions_are_preserved_in_history(tmp_path):
    fence = chr(96) * 3
    doc = parse_text(
        "---\nadl_type: concept\nadl_id: allocation\n---\n\n"
        f"{fence}adl:evidence\ndata_ref: local/case-1\n{fence}\n"
    )
    mem = ADLMemory(cold_base_dir=tmp_path / "cold")
    mem.store(doc)
    assert [row["event_type"] for row in mem.history(CAP)] == ["snapshot", "evidence"]
    assert mem.retrieve_chain(CAP)[1].payload["data_ref"] == "local/case-1"
    mem.close()


def test_second_generation_sql_abort_keeps_old_generation_and_snapshot(tmp_path, monkeypatch):
    path = str(tmp_path / "old.db")
    mem = ADLMemory(path, cold_base_dir=tmp_path / "cold", cold_threshold=15)
    doc = document(history(20))
    mem.store(doc)
    old = mem.history(CAP)
    assert len(doc.event_chain.unarchive(tmp_path / "cold")) == 9
    for i in range(12):
        add(doc.event_chain, EventType.EVIDENCE, case=i + 18)
    doc.markdown_body = "Second version"

    def fail(*args, **kwargs):
        raise OSError("interrupted before commit")

    monkeypatch.setattr(mem.warm, "insert_document", fail)
    with pytest.raises(OSError, match="interrupted"):
        mem.store(doc)
    assert len(doc.event_chain) == len(old) + 12
    mem.close()
    mem = ADLMemory(path, cold_base_dir=tmp_path / "cold", cold_threshold=15)
    restored = mem.retrieve(CAP)
    assert restored.markdown_body == "First method"
    assert restored.event_chain.history() == old
    assert restored.event_chain.verify_integrity(full=True)
    mem.store(doc)
    assert mem.retrieve(CAP).markdown_body == "Second version"
    assert mem.version_at(CAP, old[-1]["timestamp"]).markdown_body == "First method"
    mem.close()


def test_snapshot_revision_and_late_writer_cannot_replace_prior_history(tmp_path):
    from adl_lite.exceptions import ADLMemoryError

    path = str(tmp_path / "revision.db")
    first = ADLMemory(path, cold_base_dir=tmp_path / "cold")
    second = ADLMemory(path, cold_base_dir=tmp_path / "cold")
    doc = document(history())
    first.store(doc)
    older = second.retrieve(CAP)
    cutoff = older.event_chain[-1].timestamp
    doc.markdown_body = "Current method"
    first.store(doc)
    assert first.version_at(CAP, cutoff).markdown_body == "First method"
    assert first.version_at(CAP, doc.event_chain[-1].timestamp).markdown_body == "Current method"
    add(older.event_chain, EventType.EVIDENCE, case="late")
    with pytest.raises(ADLMemoryError, match="Divergent"):
        second.store(older)
    assert first.history(CAP) == doc.event_chain.history()
    first.close()
    second.close()


def test_legacy_rows_migrate_and_invalid_stored_link_is_not_rewritten(tmp_path):
    import json
    import sqlite3

    from adl_lite.exceptions import ADLMemoryError

    path = str(tmp_path / "old.db")
    chain = history()
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE events(event_id TEXT PRIMARY KEY, concept_id TEXT, event_type TEXT,
      actor TEXT,reasoning TEXT,timestamp TEXT,previous_event_id TEXT,prev_hash TEXT,hash TEXT,
      payload_json TEXT, synthetic INTEGER)""")
    db.executemany(
        "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                e.event_id,
                e.concept_id,
                e.event_type.value,
                e.actor,
                e.reasoning,
                e.timestamp,
                e.previous_event_id,
                e._prev_hash,
                e.hash,
                json.dumps(e.payload),
                0,
            )
            for e in chain
        ],
    )
    db.commit()
    db.close()
    mem = ADLMemory(path, cold_base_dir=tmp_path / "cold")
    assert mem.retrieve_chain(CAP).history() == chain.history()
    mem.store(document(chain))
    mem.warm.conn.execute("UPDATE events SET previous_event_id='stale' WHERE position=1")
    mem.warm.conn.commit()
    with pytest.raises(ADLMemoryError, match="Invalid persisted"):
        mem.retrieve(CAP)
    mem.close()


def test_withdrawn_or_missing_archive_must_not_silently_truncate(tmp_path):
    from pathlib import Path

    mem = ADLMemory(str(tmp_path / "record.db"), cold_base_dir=tmp_path / "cold", cold_threshold=15)
    doc = document(history(20))
    mem.store(doc)
    marker = doc.event_chain[-1]
    Path(marker.payload["archive_file"]).write_bytes(b"unreadable")
    assert not doc.event_chain.verify_integrity(full=True)
    for read in (mem.retrieve, mem.history, mem.retrieve_chain):
        with pytest.raises(ValueError, match="archive"):
            read(CAP)
    mem.close()


def test_conflicting_event_or_signed_reparent_never_harms_inputs():
    a = history()
    b = EventChain.from_stored(CAP, a.events)
    vote = add(a, EventType.EVIDENCE, case=1)
    b.append(vote.model_copy(update={"payload": {"case": 2}}))
    with pytest.raises(ValueError, match="Conflicting"):
        merge_event_chains(a, b)
    branch = EventChain.from_stored(CAP, a.events[:2])
    review = Event(
        concept_id=CAP,
        event_type=EventType.ATTEST,
        actor="auditor",
        payload={"method": "manual", "verdict": "confirm", "subject_execution": "job-1"},
    )
    append_attestation(branch, review, private_key=generate_keypair())
    with pytest.raises(ValueError, match="signed"):
        merge_event_chains(a, branch)
    assert verify_event_proof(review)
    assert a.verify_integrity() and b.verify_integrity() and branch.verify_integrity()


def test_forking_an_attached_genesis_does_not_mutate_its_source():
    source = history(3)
    prior = source.history()
    fork = history(2)
    for event in source:
        fork.append(event)
    assert source.history() == prior
    assert source.verify_integrity() and fork.verify_integrity()


def test_review_calibration_respects_scope_and_receipt_lookup(tmp_path):
    chain = history()
    a = add(
        chain, EventType.ATTEST, "one", subject_execution="s", method="manual", verdict="confirm"
    )
    b = add(
        chain,
        EventType.ATTEST,
        "two",
        subject_execution="s",
        method="manual",
        verdict="refute",
        evidence_ref="receipt",
    )
    cal = MARGINCalibrator(tmp_path / "p.yaml")
    assert feed_calibrator([a, b.model_copy(update={"concept_id": "another"})], cal) == 0
    assert feed_calibrator([a, b], cal, validator=AttestationValidator()) == 0
    assert cal.get_accuracy("one", "attestation") == 0.5


def test_completed_feedback_is_recorded_once_even_when_history_already_materialized(tmp_path):
    action = ADLActionBlock(
        action="calibrate",
        actor="actor",
        action_block_id="review-1",
        params={"observed_accuracy": 0.0, "context": "ops"},
    )
    doc = ADLDocument(
        front_matter=ADLFrontMatter(adl_type=ADLType.CONCEPT, adl_id=CAP), action_blocks=[action]
    )
    chain = doc.event_chain
    assert len(chain) == 1
    cal = MARGINCalibrator(tmp_path / "p.yaml")
    ActionExecutor(default_ontology(), cal).execute_pending(doc)
    assert chain[-1].event_type == EventType.CALIBRATE
    before = cal.get_accuracy("actor", "ops")
    assert before == pytest.approx(0.35)
    cal.apply_calibration_event(chain[-1])
    rebuilt = ADLDocument.model_validate_json(doc.model_dump_json())
    cal.apply_calibration_event(rebuilt.event_chain[-1])
    assert cal.get_accuracy("actor", "ops") == before
    assert len(rebuilt.event_chain) == 2


def test_restored_cli_state_does_not_hide_broken_links(tmp_path):
    import json

    from adl_lite.cli import _load_engine, _save_engine

    engine = ConsensusEngine()
    engine.chains[CAP] = history(3)
    path = tmp_path / "state.json"
    _save_engine(engine, path)
    assert _load_engine(path).chains[CAP].verify_integrity()
    state = json.loads(path.read_bytes())
    state["chains"][CAP][2]["previous_event_id"] = "invalid"
    path.write_text(json.dumps(state))
    assert not _load_engine(path).chains[CAP].verify_integrity()


def test_parallel_profile_writers_keep_all_receipts(tmp_path):
    import subprocess
    import sys

    path = tmp_path / "p.yaml"
    worker = """from adl_lite.events.calibration import MARGINCalibrator
import sys
cal=MARGINCalibrator(sys.argv[1])
for i in range(5):
    cal.update_accuracy_ewma('judge',1,observation_id=f'{sys.argv[2]}-{i}')
"""
    writers = [
        subprocess.Popen([sys.executable, "-c", worker, str(path), str(i)]) for i in range(3)
    ]
    try:
        assert [p.wait(timeout=60) for p in writers] == [0, 0, 0]
    finally:
        for p in writers:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=10)
    cal = MARGINCalibrator(path)
    assert cal.get_accuracy("judge") == pytest.approx(1 - 0.5 * 0.7**15)
    assert len(cal._profiles["judge"].observations) == 15


def test_reimport_preserves_versions_and_never_recreates_the_same_evidence(tmp_path):
    from adl_lite.exceptions import ADLMemoryError

    fence = chr(96) * 3
    text = (
        "---\nadl_id: allocation\nadl_type: concept\n---\n\noriginal\n\n"
        f"{fence}adl:evidence\ndata_ref: original-source\n{fence}\n"
    )
    mem = ADLMemory(str(tmp_path / "docs.db"), cold_base_dir=tmp_path / "archives")
    first = parse_text(text)
    mem.store(first)
    old = mem.history(CAP)
    mem.store(parse_text(text))
    assert mem.history(CAP) == old and len(old) == 2
    second = parse_text(text.replace("original\n", "updated\n"))
    mem.store(second)
    assert len(mem.history(CAP)) == 3
    assert mem.history(CAP)[:2] == old
    assert mem.retrieve(CAP).markdown_body == second.markdown_body
    assert mem.version_at(CAP, old[-1]["timestamp"]).markdown_body == first.markdown_body
    mem.store(parse_text(text.replace("original\n", "updated\n")))
    assert len(mem.history(CAP)) == 3
    mem.store(parse_text(text.replace("original-source", "new-source")))
    assert [
        r["payload"]["data_ref"] for r in mem.history(CAP) if r["event_type"] == "evidence"
    ] == ["original-source", "new-source"]
    with pytest.raises(ADLMemoryError):
        mem.store(
            parse_text(text.replace("adl_type: concept", "adl_type: concept\nscope: private/other"))
        )
    mem.close()


def test_normal_saves_append_to_the_verified_tail_in_place(tmp_path):
    mem = ADLMemory(str(tmp_path / "append.db"), cold_base_dir=tmp_path / "cold", cold_threshold=15)
    doc = document(history(20))
    mem.store(doc)
    conn = mem.warm.conn
    conn.execute("""CREATE TRIGGER preserve_existing_rows BEFORE DELETE ON events
                   BEGIN SELECT RAISE(ABORT,'unexpected prefix rewrite'); END""")
    mem.store(doc)
    add(doc.event_chain, EventType.EVIDENCE, case="new")
    mem.store(doc)
    assert len(mem.history(CAP)) == 22
    assert mem.retrieve_chain(CAP).verify_integrity(full=True)
    mem.close()


def test_append_matches_the_existing_v1_wire_format():
    import hashlib
    import json

    chain = history()
    parent = chain[-1]
    event = add(chain, EventType.EVIDENCE, "核验员", z=[{"数值": 0.12345678}], a="✅")
    expected = {
        "event_id": event.event_id,
        "concept_id": CAP,
        "event_type": "evidence",
        "actor": "核验员",
        "timestamp": event.timestamp,
        "payload": {"a": "✅", "z": [{"数值": 0.123457}]},
        "previous_event_id": parent.event_id,
        "prev_hash": parent.hash,
        "canon_version": "1.0",
    }
    encoded = json.dumps(expected, sort_keys=True, default=str).encode("utf-8")
    assert event.hash == hashlib.sha256(encoded).hexdigest()
    assert chain.verify_integrity(full=True)


def test_incremental_verification_detects_a_changed_prefix_hash():
    chain = history(110)
    assert chain.verify_integrity()
    add(chain, EventType.EVIDENCE, case="more")
    assert chain.verify_integrity()
    object.__setattr__(chain[4], "hash", "")
    assert not chain.verify_integrity()
    assert not chain.verify_integrity(full=True)
