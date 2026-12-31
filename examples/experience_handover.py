"""A local, fully scored software fixture. No API keys, production tasks or model calls.

Run from the repository root with python -m examples.experience_handover OUTPUT.
The measures describe the two test programs on these inputs only.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from adl_lite.experience import (
    Decision,
    ExperienceLedger,
    JournalSpec,
    Knowledge,
    Outcome,
    Policy,
    Version,
    Withdrawal,
    project,
)

T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
TASK = Version(name="fixture-capacity-check", revision="1")
METHOD = Version(name="compare-capacity", revision="1")
A = Version(name="fixture", revision="regular")
B = Version(name="fixture", revision="reversed")
POLICY = Policy(window=4, minimum=3, min_rate=0.75)


def check(program: Version, requested: int, available: int) -> str:
    fits = requested <= available if program == A else requested >= available
    return "fits" if fits else "over"


def generate(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    stream = ExperienceLedger(
        JournalSpec(
            stream="capacity-fixture",
            scope="private/workshop",
            task=TASK,
            owner="workshop",
            reviewers=("test-key",),
            unit="record",
            opened_at=T0,
        )
    )
    # This is a deterministic unit-test answer key, not a claim about business outcomes.
    fixtures = ((5, 3, "over"), (7, 4, "over"), (6, 2, "over"), (4, 1, "over"))
    programs = (A, B)
    for i in range(8):
        requested, available, expected = fixtures[i % 4]
        program = programs[i // 4]
        now = T0 + timedelta(seconds=2 * i)
        result = check(program, requested, available)
        stream.append(
            Decision(
                key=f"run-{i}",
                case_id=str(i),
                source="test-runner",
                occurred_at=now,
                known_at=now,
                context="overloaded",
                executor=program,
                stage="executed",
                visible=(("requested", str(requested)), ("available", str(available))),
                choice=result,
                method=METHOD,
                cost=1,
            )
        )
        at = now + timedelta(seconds=1)
        stream.append(
            Outcome(
                key=f"feedback-{i}",
                case_id=str(i),
                source="test-key",
                occurred_at=at,
                known_at=at,
                decision=f"run-{i}",
                evidence=f"fixture-{i % 4}",
                label="fits" if i == 7 else expected,
            )
        )
    original = stream.head
    stream.append(
        Withdrawal(
            key="withdraw-7",
            case_id="7",
            target="feedback-7",
            source="test-key",
            occurred_at=T0 + timedelta(seconds=16),
            known_at=T0 + timedelta(seconds=16),
            reason="Fixture label transcribed incorrectly",
        )
    )
    pending = stream.head
    stream.append(
        Outcome(
            key="recheck-7",
            case_id="7",
            decision="run-7",
            source="test-key",
            occurred_at=T0 + timedelta(seconds=15),
            known_at=T0 + timedelta(seconds=17),
            evidence="fixture-3",
            label=fixtures[3][2],
            reason="Checked the original answer key",
        )
    )
    stream.write(out / "history.json")
    view = project(stream, POLICY).knowledge
    view.write(out / "knowledge.json")
    (out / "policy.json").write_text(POLICY.model_dump_json(indent=2), encoding="utf-8")
    (out / "batch.json").write_text(
        json.dumps(
            {
                "spec": stream.spec.model_dump(mode="json"),
                "records": [r.model_dump(mode="json") for r in stream.records.values()],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    transferred = Knowledge.read(out / "knowledge.json", expected_digest=view.digest)
    states = {}
    for model in (A, B, Version(name="fixture", revision="unseen")):
        query = {
            "scope": stream.spec.scope,
            "task": TASK,
            "executor": model,
            "method": METHOD,
            "head": stream.head,
            "context": "overloaded",
        }
        advice = transferred.advise(**query)
        states[model.revision] = advice.disposition
        if model == B:
            (out / "query.json").write_text(
                json.dumps(query, default=lambda x: x.model_dump(), indent=2), encoding="utf-8"
            )
    result = {
        "test_only": True,
        "head": stream.head,
        "digest": view.digest,
        "history": [
            {
                "head": v.head,
                "n": v.observations,
                "pending": v.pending,
                "labels": dict(v.facts[0].labels),
            }
            for v in [
                project(stream.at(through=h), POLICY).knowledge
                for h in (original, pending, stream.head)
            ]
        ],
        "executor_status": states,
    }
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    print(json.dumps(generate(p.parse_args().output), indent=2))
