"""A typed, append-only experience stream on the existing ADL EventChain."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ..events.event_hot import storage_marker
from ..models import ADLDocument, ADLFrontMatter, ADLType, Event, EventChain, EventType
from ..storage.atomic import staged_path
from .records import (
    ENTRY,
    Assessment,
    Decision,
    Entry,
    JournalSpec,
    Outcome,
    Withdrawal,
    canonical,
    cutoff,
    fingerprint,
)

SCHEMA = "adl-experience/1"


def _event(spec: JournalSpec, receipt: Entry | None = None) -> Event:
    if receipt is None:
        kind, actor, at = EventType.REGISTER, spec.owner, spec.opened_at
        data = {"schema": SCHEMA, "scope": spec.scope, "spec": spec.model_dump(mode="json")}
    else:
        kind = EventType.REVOKE if isinstance(receipt, Withdrawal) else EventType.EVIDENCE
        actor, at = receipt.source, receipt.known_at
        data = {"schema": SCHEMA, "record": receipt.model_dump(mode="json")}
    return Event(
        concept_id=spec.stream,
        event_type=kind,
        actor=actor,
        event_id=fingerprint([spec.stream, receipt.key if receipt else None]),
        timestamp=at.isoformat(),
        payload=data,
    )


class ExperienceLedger:
    """Single-writer working copy. Use ADLMemory.store for a durable optimistic commit.

    Reviewer identifiers must be supplied by a trusted ingestion boundary. A name
    in a file does not authenticate its origin. Pin the head/spec on handover.
    """

    def __init__(self, spec: JournalSpec):
        self.spec = JournalSpec.model_validate(spec)
        self._chain = EventChain(spec.stream, [_event(spec)])
        self._records: dict[str, Entry] = {}
        self._chosen: dict[str, Decision] = {}
        self._active: dict[str, Outcome] = {}
        self._has_labels: bool | None = None
        self._last = spec.opened_at

    @property
    def head(self) -> str:
        return self._chain[-1].hash

    @property
    def action_specific(self) -> bool:
        return self._has_labels is False

    @property
    def known_at(self) -> datetime:
        return self._last

    @property
    def records(self) -> Mapping[str, Entry]:
        return MappingProxyType(self._records)

    @property
    def choices(self) -> Mapping[str, Decision]:
        return MappingProxyType(self._chosen)

    @property
    def outcomes(self) -> Mapping[str, Outcome]:
        return MappingProxyType(self._active)

    @property
    def costs(self) -> int:
        """Total recorded cost, including attempts, invalidated outcomes and corrections."""
        return sum(r.cost for r in self._records.values())

    def _check(self, r: Entry) -> None:
        if r.known_at < self._last:
            raise ValueError("Knowledge time went backwards. Append late evidence at arrival.")
        if isinstance(r, Decision):
            if r.stage == "executed" and r.case_id in self._chosen:
                raise ValueError("A choice is already recorded for this case")
            return
        if isinstance(r, Assessment):
            target = self._records.get(r.decision)
            if not isinstance(target, Decision) or target.case_id != r.case_id:
                raise ValueError("Assessment has no matching decision")
            return
        if r.source not in self.spec.reviewers:
            raise ValueError("Unknown reviewer")
        chosen = self._chosen.get(r.case_id)
        if chosen is None:
            raise ValueError("Missing executed decision")
        if r.source in (chosen.source, chosen.executor.name):
            raise ValueError("Self-report is not independent feedback")
        if r.occurred_at < chosen.occurred_at:
            raise ValueError("Result predates the decision")
        previous = self._active.get(r.case_id)
        if isinstance(r, Withdrawal):
            if r.target != chosen.key and (previous is None or r.target != previous.key):
                raise ValueError("Only an active decision or result can be withdrawn")
            return
        if r.decision != chosen.key:
            raise ValueError("Outcome targets a different decision")
        if self._has_labels is not None and self._has_labels != (r.label is not None):
            raise ValueError("Use a separate task stream for action-specific outcomes")
        if r.supersedes != (previous.key if previous else None):
            raise ValueError("A correction must supersede the current outcome")
        if previous is not None and (previous.label is None) != (r.label is None):
            raise ValueError("Cannot change the meaning of an outcome in a correction")

    def _index(self, r: Entry) -> None:
        self._records[r.key] = r
        self._last = r.known_at
        if isinstance(r, Decision) and r.stage == "executed":
            self._chosen[r.case_id] = r
        elif isinstance(r, Outcome):
            self._has_labels = r.label is not None
            self._active[r.case_id] = r
        elif isinstance(r, Withdrawal):
            self._active.pop(r.case_id, None)
            if self._chosen[r.case_id].key == r.target:
                self._chosen.pop(r.case_id)

    def append(self, receipt: Entry) -> bool:
        """True only for a new receipt. A conflicting key is never last-write-wins."""
        r = ENTRY.validate_python(receipt)
        existing = self._records.get(r.key)
        if existing is not None:
            if existing != r:
                raise ValueError("Conflicting receipt key")
            return False
        self._check(r)
        self._chain.append(_event(self.spec, r))
        self._index(r)
        return True

    def revised(self, entries: Iterable[Entry]) -> ExperienceLedger:
        """Isolated scenario or transactional batch. Unchanged frozen inputs are shared."""
        clone = ExperienceLedger(self.spec)
        clone._chain = EventChain.from_stored(self.spec.stream, self._chain.events)
        clone._records = self._records.copy()
        clone._active = self._active.copy()
        clone._has_labels = self._has_labels
        clone._chosen = self._chosen.copy()
        clone._last = self._last
        for r in entries:
            clone.append(r)
        return clone

    def document(self) -> ADLDocument:
        """Attach the actual chain so the publishing storage marker is also visible here."""
        fm = ADLFrontMatter.from_chain(
            self._chain, ADLType.CONCEPT, {"scope": self.spec.scope, "domain": self.spec.task.name}
        )
        return ADLDocument(front_matter=fm, event_chain=self._chain)

    @classmethod
    def replay(
        cls,
        chain: EventChain,
        *,
        as_of: str | datetime | None = None,
        through: str | None = None,
        expected_spec: JournalSpec | None = None,
    ) -> ExperienceLedger:
        """Strict reconstruction, selecting the prefix by knowledge time or exact head."""
        if not chain or not chain.verify_expanded():
            raise ValueError("Missing or invalid experience history")
        header = chain[0]
        spec = JournalSpec.model_validate(header.payload.get("spec"))
        if expected_spec is not None and spec != expected_spec:
            raise ValueError("Unexpected journal specification")
        if chain.concept_id != spec.stream or header != _event(spec):
            raise ValueError("Invalid experience registration")
        result = cls(spec)
        stop = cutoff(as_of) if as_of is not None else None
        if stop is not None and spec.opened_at > stop:
            raise ValueError("Stream not yet opened")
        prefix = [header]
        for e in chain.events[1:]:
            if through and prefix[-1].hash == through:
                break
            known = cutoff(e.timestamp)
            if stop is not None and known > stop:
                break
            if storage_marker(e.event_type, e.payload):
                result._last = known
            else:
                r = ENTRY.validate_python(e.payload.get("record"))
                expected = _event(spec, r)
                if (
                    e.payload != expected.payload
                    or e.event_id != expected.event_id
                    or e.actor != expected.actor
                    or e.event_type != expected.event_type
                    or known != r.known_at
                    or r.key in result._records
                ):
                    raise ValueError("Invalid or duplicated experience envelope")
                result._check(r)
                result._index(r)
            prefix.append(e)
        if through is not None and prefix[-1].hash != through:
            raise ValueError("Requested head is not in the visible prefix")
        result._chain = EventChain.from_stored(spec.stream, prefix)
        return result

    def at(
        self, *, as_of: str | datetime | None = None, through: str | None = None
    ) -> ExperienceLedger:
        return self.replay(self._chain, as_of=as_of, through=through, expected_spec=self.spec)

    def write(self, path: Path) -> None:
        """Export complete records for an authorized successor. Historical markers are inert."""
        self.checked()
        data = {
            "format": SCHEMA,
            "head": self.head,
            "stream": self.spec.stream,
            "events": [
                {"event": e.model_dump(mode="json"), "prev_hash": e._prev_hash} for e in self._chain
            ],
        }
        with staged_path(path) as temp:
            temp.write_bytes(canonical(data) + b"\n")

    def checked(self) -> ExperienceLedger:
        """Reconcile the ADL chain with its index at an export or projection boundary.

        ADLMemory may append storage markers to document(). A foreign business
        event must never silently enter the head of an unrelated projection.
        """
        source = self.at()
        if (
            self._records != source._records
            or self._active != source._active
            or self._chosen != source._chosen
            or self._has_labels != source._has_labels
        ):
            raise ValueError("Ledger index disagrees with the experience stream")
        return source

    @classmethod
    def read(
        cls,
        path: Path,
        *,
        expected_head: str | None = None,
        expected_spec: JournalSpec | None = None,
        as_of: str | datetime | None = None,
        through: str | None = None,
    ) -> ExperienceLedger:
        data = json.loads(path.read_bytes())
        if (
            not isinstance(data, dict)
            or data.get("format") != SCHEMA
            or set(data) != {"format", "events", "head", "stream"}
            or not isinstance(data["events"], list)
            or not data["events"]
        ):
            raise ValueError("Invalid experience bundle")
        events = []
        for row in data["events"]:
            if not isinstance(row, dict) or set(row) != {"event", "prev_hash"}:
                raise ValueError("Invalid event envelope")
            fields: dict[str, Any] = row["event"]
            if (
                not isinstance(fields, dict)
                or set(fields) != set(Event.model_fields)
                or not fields["hash"]
            ):
                raise ValueError("Incomplete event")
            e = Event.model_validate(fields)
            e._prev_hash = row["prev_hash"]
            events.append(e)
        if data["head"] != events[-1].hash or (
            expected_head is not None and expected_head != data["head"]
        ):
            raise ValueError("Unexpected experience head")
        return cls.replay(
            EventChain.from_stored(data["stream"], events),
            expected_spec=expected_spec,
            as_of=as_of,
            through=through,
        )
