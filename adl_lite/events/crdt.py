"""CRDT Lattice for ADL Lite derived states."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from functools import reduce
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..models import EventChain


class StatusOrder(IntEnum):
    """Lattice-ordered status — higher = more progressed."""

    PROVISIONAL = 1
    FORKED = 2
    VALIDATED = 3
    DEPRECATED = 4
    ARCHIVED = 5


# Valid status transitions (CRDT lattice): keys are every status in the
# lattice; values are the statuses reachable from it. Mirrors the
# ``status_transitions`` table in adl_core_ontology.yaml.
_VALID_TRANSITIONS: dict[StatusOrder, frozenset[StatusOrder]] = {
    StatusOrder.PROVISIONAL: frozenset(
        {
            StatusOrder.VALIDATED,
            StatusOrder.DEPRECATED,
            StatusOrder.FORKED,
            StatusOrder.ARCHIVED,
        }
    ),
    StatusOrder.FORKED: frozenset(
        {StatusOrder.VALIDATED, StatusOrder.DEPRECATED, StatusOrder.ARCHIVED}
    ),
    StatusOrder.VALIDATED: frozenset(
        {StatusOrder.DEPRECATED, StatusOrder.FORKED, StatusOrder.ARCHIVED}
    ),
    StatusOrder.DEPRECATED: frozenset({StatusOrder.ARCHIVED}),
    StatusOrder.ARCHIVED: frozenset(),
}


@dataclass(frozen=True)
class CRDTState:
    """CRDT-correct derived state for an ADL capability."""

    status: StatusOrder = StatusOrder.PROVISIONAL
    confidence: float = 0.0
    validator_count: int = 0
    evidence_count: int = 0

    _actors: frozenset[str] = frozenset()
    _evidence: frozenset[str] = frozenset()

    def merge(self, other: CRDTState) -> CRDTState:
        """Union known identities. Legacy count-only inputs are lower bounds."""
        actors = self._actors | other._actors
        evidence = self._evidence | other._evidence
        return CRDTState(
            status=max(self.status, other.status),
            confidence=max(self.confidence, other.confidence),
            validator_count=max(self.validator_count, other.validator_count, len(actors)),
            evidence_count=max(self.evidence_count, other.evidence_count, len(evidence)),
            _actors=actors,
            _evidence=evidence,
        )

    @classmethod
    def from_chain(cls, chain: EventChain) -> CRDTState:
        from .event_hot import EventType

        actors = frozenset(chain.validators)
        evidence = frozenset(e.event_id for e in chain.events if e.event_type == EventType.EVIDENCE)
        return cls(
            StatusOrder[chain.status.name],
            chain.confidence,
            len(actors),
            len(evidence),
            actors,
            evidence,
        )

    def apply_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        actor: str | None = None,
        event_id: str | None = None,
    ) -> CRDTState:
        """Pass the envelope actor and event_id for exact incremental counts."""
        from .event_hot import EventType, storage_marker

        if storage_marker(event_type, payload):
            return self
        statuses: dict[str, StatusOrder] = {
            EventType.VALIDATE: StatusOrder.VALIDATED,
            EventType.DEPRECATE: StatusOrder.DEPRECATED,
            EventType.FORK: StatusOrder.FORKED,
            EventType.ARCHIVE: StatusOrder.ARCHIVED,
        }
        status = statuses.get(event_type, self.status)
        confidence = self.confidence
        if event_type in (EventType.VALIDATE, EventType.SNAPSHOT):
            confidence = max(confidence, min(1.0, float(payload.get("confidence", 0.0))))
        actors, evidence = self._actors, self._evidence
        validators, n = self.validator_count, self.evidence_count
        if event_type == EventType.VALIDATE:
            actor = actor or payload.get("actor")
            if not actor or actor not in actors:
                validators += 1
            if actor:
                actors = actors.union((actor,))
        if event_type == EventType.EVIDENCE:
            event_id = event_id or payload.get("event_id")
            if not event_id or event_id not in evidence:
                n += 1
            if event_id:
                evidence = evidence.union((event_id,))
        return CRDTState(max(self.status, status), confidence, validators, n, actors, evidence)


def _merge_two_chains(chain_a: EventChain, chain_b: EventChain) -> EventChain:
    from .chain import EventChain
    from .event_hot import Event, instant

    if chain_a.concept_id != chain_b.concept_id:
        raise ValueError("Cannot merge chains with different concept_ids")
    a, b = chain_a.events, chain_b.events
    # Preserve the shared prefix even when several facts have the same
    # timestamp. A signed prefix cannot be sorted by random identifiers.
    common = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        common += 1
    if common == min(len(a), len(b)):
        source = a if len(a) >= len(b) else b
        return EventChain.from_stored(chain_a.concept_id, [e.model_copy(deep=True) for e in source])
    if any(not c.verify_expanded() for c in (chain_a, chain_b)):
        raise ValueError("Merge requires complete, valid source histories")
    events: dict[str, Event] = {}
    for event in (*a, *b):
        other = events.get(event.event_id)
        if other is None or instant(event.timestamp) > instant(other.timestamp):
            events[event.event_id] = event
        elif instant(event.timestamp) == instant(other.timestamp):
            if event.model_dump(exclude={"previous_event_id", "hash"}) != other.model_dump(
                exclude={"previous_event_id", "hash"}
            ):
                raise ValueError("Conflicting events share an identifier and timestamp")
    merged = EventChain.from_stored(
        chain_a.concept_id, [e.model_copy(deep=True) for e in a[:common]]
    )
    for e in a[:common]:
        del events[e.event_id]
    for event in sorted(events.values(), key=lambda e: (instant(e.timestamp), e.event_id)):
        merged.append(event)
        if (event.proof or event.signature) and event.hash != merged[-1].hash:
            raise ValueError("Cannot re-anchor signed events. Retain separate source chains.")
    return merged


def merge_event_chains(*chains: EventChain) -> EventChain:
    from ..models import EventChain

    if len(chains) == 0:
        raise ValueError("At least one EventChain required")
    if len(chains) >= 2:
        first_id = chains[0].concept_id
        for i, chain in enumerate(chains[1:], start=2):
            if chain.concept_id != first_id:
                raise ValueError(
                    f"Cannot merge chains with different concept_ids: "
                    f"{first_id} (chain 1) vs {chain.concept_id} (chain {i})"
                )
    if len(chains) == 1:
        return EventChain.from_stored(
            chains[0].concept_id, [e.model_copy(deep=True) for e in chains[0]]
        )
    if len(chains) == 2:
        return _merge_two_chains(chains[0], chains[1])
    return reduce(_merge_two_chains, chains)


def prove_event_chain_multi_way_merge(*chains: EventChain) -> bool:
    """Check the Theorem 9 multi-way merge properties for the given
    chains (commutativity, associativity, idempotence, integrity).

    With no chains, three small demo chains are built and the same
    properties are checked on them. Returns True when every property
    holds; raises AssertionError otherwise.
    """
    from ..models import Event, EventChain, EventType

    demo_chains: list[EventChain] = list(chains)
    if not demo_chains:
        for i, event_type in enumerate(
            (EventType.REGISTER, EventType.VALIDATE, EventType.EVIDENCE)
        ):
            chain = EventChain(concept_id="prove-multi-way")
            chain.append(
                Event(
                    concept_id="prove-multi-way",
                    event_type=event_type,
                    actor=f"agent_{i}",
                    timestamp=f"2025-01-01T{10 + i:02d}:00:00+00:00",
                    payload={"seq": i},
                )
            )
            demo_chains.append(chain)

    concept_ids = {c.concept_id for c in demo_chains}
    assert len(concept_ids) == 1, "all chains must share one concept_id"

    def _ids(chain: EventChain) -> set[str]:
        return {e.event_id for e in chain.events}

    reference = merge_event_chains(*demo_chains)
    assert reference.verify_integrity(), "merged chain must verify"

    # Commutativity: any order merges to the same event set.
    for perm in (
        list(reversed(demo_chains)),
        demo_chains[1:] + demo_chains[:1] if len(demo_chains) > 1 else demo_chains,
    ):
        merged = merge_event_chains(*perm)
        assert _ids(merged) == _ids(reference), "merge must be commutative"
        assert merged.verify_integrity(), "permuted merge must verify"

    # Associativity: fold order must not change the event set.
    if len(demo_chains) >= 3:
        left = merge_event_chains(
            merge_event_chains(demo_chains[0], demo_chains[1]), *demo_chains[2:]
        )
        right = merge_event_chains(demo_chains[0], merge_event_chains(*demo_chains[1:]))
        assert _ids(left) == _ids(right) == _ids(reference), "merge must be associative"

    # Idempotence: merging a chain with itself changes nothing.
    for chain in demo_chains:
        merged = merge_event_chains(chain, chain)
        assert _ids(merged) == _ids(chain), "merge must be idempotent"
        assert merged.length == chain.length, "merge must be idempotent"

    return True
