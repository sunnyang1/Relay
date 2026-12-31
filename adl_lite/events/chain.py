from __future__ import annotations

import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from .crdt import StatusOrder
from .event_hot import Event, EventType, instant, storage_marker


class DiscoveryStatus(str, Enum):
    PROVISIONAL = "provisional"
    VALIDATED = "validated"
    DEPRECATED = "deprecated"
    FORKED = "forked"
    ARCHIVED = "archived"


_EAL_REQUIRED_PAYLOAD_FIELDS: dict[EventType, tuple[str, ...]] = {
    EventType.EXECUTE: ("execution_id", "input_commitment", "output_commitment"),
    EventType.ATTEST: ("subject_execution", "method", "verdict"),
    EventType.EXEC_ANCHOR: ("log_merkle_root",),
    EventType.CHALLENGE: ("challenge_id", "phase"),
}

_EAL_PROOF_REQUIRED_TYPES: frozenset[EventType] = frozenset(
    {EventType.EXECUTE, EventType.ATTEST, EventType.CHALLENGE}
)

_CHALLENGE_PHASES: frozenset[str] = frozenset({"open", "reveal", "answer"})
_CHALLENGE_PHASE_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "open": ("seed_commitment", "reveal_deadline", "response_window_s"),
    "reveal": ("seed",),
    "answer": ("output_commitment",),
}


def _challenge_payload_well_formed(payload: dict) -> bool:
    phase = payload.get("phase")
    if phase not in _CHALLENGE_PHASES:
        return False
    for field_name in _CHALLENGE_PHASE_REQUIRED_FIELDS[phase]:
        value = payload.get(field_name)
        if value is None or (isinstance(value, str) and not value.strip()):
            return False
    return True


def _attest_verdict_consistent(payload: dict) -> bool:
    """Axiom 15 for ATTEST events: the verdict must be consistent with the
    replay block / evidence supplied.

    - verdict must be one of confirm / refute / inconclusive;
    - a replay-method ``confirm`` requires a replay block with ``match`` True;
    - a ``refute`` requires evidence — either a non-empty ``evidence_ref``
      or a replay block with ``match`` False.
    """
    verdict = payload.get("verdict")
    if verdict not in ("confirm", "refute", "inconclusive"):
        return False
    replay = payload.get("replay")
    if verdict == "confirm" and payload.get("method") == "replay":
        return isinstance(replay, dict) and replay.get("match") is True
    if verdict == "refute":
        has_evidence_ref = bool(payload.get("evidence_ref"))
        replay_mismatch = isinstance(replay, dict) and replay.get("match") is False
        return has_evidence_ref or replay_mismatch
    return True


def _eal13_missing_fields(event: Event) -> list[str]:
    """Required EAL payload fields (axiom 13) missing/empty on *event*."""
    if not isinstance(event.payload, dict):
        return []
    required = _EAL_REQUIRED_PAYLOAD_FIELDS.get(event.event_type)
    if required is None:
        return []
    missing = []
    for field_name in required:
        value = event.payload.get(field_name)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(field_name)
    return missing


def _eal14_missing_proof(event: Event) -> bool:
    """True when *event* is of a proof-required type but carries no usable
    LD-Proof (axiom 14)."""
    if event.event_type not in _EAL_PROOF_REQUIRED_TYPES:
        return False
    proof = event.proof
    return not (isinstance(proof, dict) and proof.get("type") and proof.get("proofValue"))


def _eal15_violated(event: Event) -> bool:
    """True when *event* violates axiom 15 (verdict / phase consistency)."""
    if not isinstance(event.payload, dict):
        return False
    if event.event_type is EventType.ATTEST:
        return not _attest_verdict_consistent(event.payload)
    if event.event_type is EventType.CHALLENGE:
        return not _challenge_payload_well_formed(event.payload)
    return False


_ACTION_EVENT_TYPES: frozenset[EventType] = frozenset(
    {
        EventType.ANNOUNCE,
        EventType.PUBLISH,
        EventType.SYNC_DASHBOARD,
        EventType.LISTEN,
    }
)

# Chains at or above this length use the incremental integrity cache:
# re-verifying only newly appended events. Shorter chains always verify
# in full, so in-place tampering of a small chain is always detected.
_INCREMENTAL_VERIFY_MIN_LEN = 100


class EventChain:
    def __init__(
        self,
        concept_id: str,
        events: list[Event] | None = None,
        markdown_body: str = "",
        source_path: str | None = None,
    ) -> None:
        self.concept_id = concept_id
        self.markdown_body = markdown_body
        self.source_path = source_path
        self._events_lock = threading.RLock()
        self._cache_lock = threading.RLock()
        self._cached_status: DiscoveryStatus = DiscoveryStatus.PROVISIONAL
        self._cached_status_order: int = 0
        self._cached_confidence: float = 0.0
        self._cached_validators: dict[str, None] = {}
        # Incremental integrity cache: fingerprint of the verified prefix.
        # Each entry is (event_id, stored hash, object). Events are
        # immutable, so content cannot change in place; object identity
        # additionally forces a full re-verification if an event object
        # is replaced by a forged copy carrying the same id and hash.
        # Only populated by a successful full verification of a long
        # chain; see verify_integrity().
        self._verified_len: int = 0
        self._verified_fingerprint: list[tuple[str, str, Event]] = []
        self._verified_seen_ids: set[str] = set()
        self._verified_last_dt: datetime | None = None
        self._events: list[Event] = []
        if events:
            for e in events:
                self.append(e)

    @classmethod
    def from_stored(cls, concept_id: str, events: list[Event]) -> EventChain:
        """Restore persisted linkage verbatim. No implicit repair or re-signing."""
        chain = cls(concept_id)
        chain._events = list(events)
        for event in events:
            object.__setattr__(event, "_attached", True)
        chain._rebuild_crdt_caches()
        return chain

    def append(self, event: Event) -> None:
        """Append an event, finalising its linkage fields in place.

        This is the single privileged writer for events: it sets
        ``previous_event_id``, ``_prev_hash``, the timestamp clamp and
        ``hash`` on the passed event via ``object.__setattr__`` (frozen
        models reject normal assignment). The first append finalises the
        caller's object. Reusing an attached event forks a copy, including
        when the reused event was the genesis of a different chain.
        """
        if event.concept_id != self.concept_id:
            raise ValueError(
                f"Event concept_id {event.concept_id} != chain concept_id {self.concept_id}"
            )
        with self._events_lock:
            previous = self._events[-1] if self._events else None
            if event.__dict__.get("_attached", False):
                event = event.model_copy(deep=True)
            object.__setattr__(event, "_attached", True)
            object.__setattr__(event, "previous_event_id", previous.event_id if previous else None)
            event._prev_hash = previous.hash if previous else ""
            if previous and self._parse_event_dt(event.timestamp) < self._parse_event_dt(
                previous.timestamp
            ):
                object.__setattr__(event, "timestamp", previous.timestamp)
            # Finalize under the writer lock. A failed finalizer must never
            # expose a half-linked event or update a derived view.
            object.__setattr__(event, "hash", "")
            event.model_post_init(None)
            self._events.append(event)
            self._update_crdt_caches(event)

    def _update_crdt_caches(self, event: Event) -> None:
        if event.event_type == EventType.EVIDENCE:
            return
        if storage_marker(event.event_type, event.payload):
            return
        if event.event_type == EventType.VALIDATE:
            self._cached_validators[event.actor] = None
        type_to_status = {
            EventType.REGISTER: DiscoveryStatus.PROVISIONAL,
            EventType.VALIDATE: DiscoveryStatus.VALIDATED,
            EventType.DEPRECATE: DiscoveryStatus.DEPRECATED,
            EventType.FORK: DiscoveryStatus.FORKED,
            EventType.ARCHIVE: DiscoveryStatus.ARCHIVED,
        }
        if event.event_type in type_to_status:
            status = type_to_status[event.event_type]
            order = StatusOrder[status.name.upper()].value
            if order > self._cached_status_order:
                self._cached_status_order = order
                self._cached_status = DiscoveryStatus[StatusOrder(order).name]
        if event.event_type in (EventType.VALIDATE, EventType.SNAPSHOT):
            val = min(1.0, max(0.0, float(event.payload.get("confidence", 0.0))))
            self._cached_confidence = max(self._cached_confidence, val)

    def _invalidate_caches(self) -> None:
        """Drop the derived status/confidence caches (e.g. after direct
        ``_events`` replacement); they are recomputed lazily on next access."""
        self._cached_status = DiscoveryStatus.PROVISIONAL
        self._cached_status_order = 0
        self._cached_confidence = 0.0
        self._cached_validators.clear()
        self._invalidate_verify_cache()

    def _invalidate_verify_cache(self) -> None:
        """Drop the incremental integrity cache so the next
        :meth:`verify_integrity` call re-verifies the whole chain."""
        with self._cache_lock:
            self._verified_len = 0
            self._verified_fingerprint = []
            self._verified_seen_ids = set()
            self._verified_last_dt = None

    def _rebuild_crdt_caches(self) -> None:
        """Recompute the derived caches from the current ``_events`` list."""
        self._invalidate_caches()
        for event in self._events:
            self._update_crdt_caches(event)

    @property
    def events(self) -> list[Event]:
        return list(self._events)

    @property
    def length(self) -> int:
        return len(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self):
        return iter(list(self._events))

    def __getitem__(self, index: int) -> Event:
        return self._events[index]

    @property
    def status(self) -> DiscoveryStatus:
        if self._events and self._cached_status_order == 0:
            return self._compute_status_from_events()
        return self._cached_status

    def _compute_status_from_events(self) -> DiscoveryStatus:
        max_order = 0
        type_to_status = {
            EventType.REGISTER: DiscoveryStatus.PROVISIONAL,
            EventType.VALIDATE: DiscoveryStatus.VALIDATED,
            EventType.DEPRECATE: DiscoveryStatus.DEPRECATED,
            EventType.FORK: DiscoveryStatus.FORKED,
            EventType.ARCHIVE: DiscoveryStatus.ARCHIVED,
        }
        for event in self._events:
            if storage_marker(event.event_type, event.payload):
                continue
            if event.event_type in type_to_status:
                status = type_to_status[event.event_type]
                order = StatusOrder[status.name.upper()].value
                max_order = max(max_order, order)
        if max_order == 0:
            return DiscoveryStatus.PROVISIONAL
        return DiscoveryStatus[StatusOrder(max_order).name]

    @property
    def confidence(self) -> float:
        if self._events and self._cached_confidence == 0.0:
            return self._compute_confidence_from_events()
        return self._cached_confidence

    def _compute_confidence_from_events(self) -> float:
        max_conf = 0.0
        for event in self._events:
            if event.event_type in (EventType.VALIDATE, EventType.SNAPSHOT):
                val = min(1.0, max(0.0, float(event.payload.get("confidence", 0.0))))
                max_conf = max(max_conf, val)
        return max_conf

    @property
    def validators(self) -> list[str]:
        return list(self._cached_validators)

    @property
    def created_at(self) -> str:
        if self._events:
            return self._events[0].timestamp
        return datetime.now(timezone.utc).isoformat()

    @property
    def updated_at(self) -> str:
        if self._events:
            return self._events[-1].timestamp
        return self.created_at

    def _parse_event_dt(self, ts: str) -> datetime:
        try:
            return instant(ts)
        except (ValueError, TypeError):
            return datetime.min.replace(tzinfo=timezone.utc)

    def _verify_events(
        self,
        events: list[Event],
        start: int,
        seen: set[str],
        last_dt: datetime | None,
        allow_archive_gap: bool,
    ) -> tuple[bool, set[str], datetime | None]:
        """Verify ``events[start:]`` against the 12 base axioms plus EAL
        conditional axioms 13–15.

        ``seen`` / ``last_dt`` carry the state of the already-verified
        prefix so a caller can verify only a suffix. Returns
        ``(ok, seen, last_dt)``; on failure ``ok`` is False and the
        returned state must not be cached.
        """
        archive_gap = (
            allow_archive_gap
            and start <= 1
            and any(
                storage_marker(e.event_type, e.payload)
                and isinstance(e.payload.get("archived_count"), int)
                and e.payload["archived_count"] > 0
                for e in events
            )
        )
        for i in range(start, len(events)):
            event = events[i]
            if i == 0:
                if event.previous_event_id is not None or event._prev_hash:
                    return False, seen, last_dt
            else:
                prev_event = events[i - 1]
                # A chain archived to cold storage keeps only genesis plus
                # the hot tail: the first hot event links to the last
                # archived event, not to genesis. That single gap is
                # expected (and is re-checked against the archive file by
                # verify_integrity(full=True)); every other link must hold.
                if not (archive_gap and i == 1):
                    if event.previous_event_id != prev_event.event_id:
                        return False, seen, last_dt
                    if event._prev_hash != prev_event.hash:
                        return False, seen, last_dt
            if event.concept_id != self.concept_id:
                return False, seen, last_dt
            try:
                expected_hash = event._compute_hash()
            except Exception:
                return False, seen, last_dt
            if event.hash != expected_hash:
                return False, seen, last_dt
            if event.event_id in seen:
                return False, seen, last_dt
            seen.add(event.event_id)
            if not event.actor or not str(event.actor).strip():
                return False, seen, last_dt
            ts = self._parse_event_dt(event.timestamp)
            if last_dt is not None and ts < last_dt:
                return False, seen, last_dt
            last_dt = ts
            if not isinstance(event.payload, dict):
                return False, seen, last_dt
            if event.event_type in _ACTION_EVENT_TYPES and not event.payload.get("action"):
                return False, seen, last_dt
            if not event.hash or len(event.hash) != 64:
                return False, seen, last_dt
            if i > 0 and not event.previous_event_id:
                return False, seen, last_dt
            if not isinstance(event.event_type, EventType):
                return False, seen, last_dt
            if _eal13_missing_fields(event):
                return False, seen, last_dt
            if _eal14_missing_proof(event):
                return False, seen, last_dt
            if _eal15_violated(event):
                return False, seen, last_dt
        return True, seen, last_dt

    def _verify_integrity_full(self, events: list[Event]) -> bool:
        """Full verification, consulting cold-storage archives when the
        hot chain contains an ARCHIVE event.

        The archive file named by the latest ARCHIVE event must hash to
        its recorded pointer and contain exactly ``archived_count``
        events; the reconstructed chain (genesis + archived + hot tail)
        must then pass every axiom. Archive pointers carried by ARCHIVE
        events *inside* the archive file are historical and are not
        re-checked — the file they pointed at has been superseded.
        """
        if not events:
            return True
        archive_events = [
            e
            for e in events
            if storage_marker(e.event_type, e.payload)
            and isinstance(e.payload.get("archived_count"), int)
            and e.payload["archived_count"] > 0
        ]
        if not archive_events:
            ok, _, _ = self._verify_events(events, 0, set(), None, False)
            return ok
        latest = archive_events[-1]
        pointer = latest.payload.get("archive_pointer") or ""
        archive_file = latest.payload.get("archive_file") or ""
        if not pointer or not archive_file:
            return False
        try:
            from ..storage.cold_storage import ColdStorage

            if not ColdStorage.verify_archive(str(pointer), archive_file):
                return False
            archived = ColdStorage._read_events(Path(archive_file))
        except Exception:
            return False
        if len(archived) != latest.payload["archived_count"]:
            return False
        if len(events) < 2:
            return False
        if events[1].previous_event_id == events[0].event_id:
            if events[1 : 1 + len(archived)] != archived:
                return False
            reconstructed = events
        else:
            reconstructed = [events[0]] + archived + events[1:]
        ok, _, _ = self._verify_events(reconstructed, 0, set(), None, False)
        return ok

    def verify_expanded(self) -> bool:
        """Require an unbroken chain, including the first link after genesis."""
        return self._verify_events(self.events, 0, set(), None, False)[0]

    def verify_integrity(self, full: bool = False, registry=None) -> bool:
        """Validate the chain against the 12 base axioms plus EAL
        conditional axioms 13–15 (evidence schema, LD-Proof presence,
        verdict consistency — applied to EXECUTE/ATTEST/EXEC_ANCHOR/
        CHALLENGE events only).

        With ``full=True`` an archived chain is verified against its
        cold-storage archive file; otherwise the archive file is not
        consulted and the single linkage gap it leaves in the hot chain
        is allowed. For long chains the verification is incremental:
        once a prefix has been verified, only newly appended events are
        re-checked, provided the prefix fingerprint (event ids, hashes
        and object ids) is unchanged. The fingerprint is sound because
        events are immutable: content cannot change in place, and
        replacing an event object changes its fingerprint entry, so
        either case falls back to a full verification. Direct mutation
        of ``_events`` (deletion, insertion, replacement) likewise
        falls back to a full verification; chains below
        ``_INCREMENTAL_VERIFY_MIN_LEN`` events always verify in full.
        """
        with self._events_lock:
            events = self.events
        if full:
            return self._verify_integrity_full(events)
        with self._cache_lock:
            return self._verify_cached(events)

    def _verify_cached(self, events: list[Event]) -> bool:
        """Compare the complete prefix in place and allocate only new cache entries.

        Prefix comparison is still linear. Keeping the previous immutable event
        objects avoids id reuse and allocating a second set of fingerprint tuples.
        """
        if not events:
            self._invalidate_verify_cache()
            return True
        old = self._verified_len
        prefix = self._verified_fingerprint
        if old >= _INCREMENTAL_VERIFY_MIN_LEN and old <= len(events) and len(prefix) == old:
            for e, (uid, stored, prior) in zip(events, prefix, strict=False):
                if e is not prior or e.event_id is not uid or e.hash is not stored:
                    break
            else:
                try:
                    ok, _, last_dt = self._verify_events(
                        events, old, self._verified_seen_ids, self._verified_last_dt, True
                    )
                except Exception:
                    self._invalidate_verify_cache()
                    raise
                if not ok:
                    self._invalidate_verify_cache()
                    return False
                prefix.extend((e.event_id, e.hash, e) for e in events[old:])
                self._verified_last_dt = last_dt
                self._verified_len = len(events)
                return True
        self._invalidate_verify_cache()
        ok, seen, last_dt = self._verify_events(events, 0, set(), None, True)
        if ok and len(events) >= _INCREMENTAL_VERIFY_MIN_LEN:
            self._verified_fingerprint = [(e.event_id, e.hash, e) for e in events]
            self._verified_seen_ids = seen
            self._verified_last_dt = last_dt
            self._verified_len = len(events)
        return ok

    # -- Well-formedness report (Theorem 7, axioms 1–15) -------------------

    def _check_wf1_genesis_anchoring(self) -> list[str]:
        events = self._events
        if events and events[0].previous_event_id is not None:
            return [events[0].event_id]
        return []

    def _check_wf2_shared_concept(self) -> list[str]:
        return [e.event_id for e in self._events if e.concept_id != self.concept_id]

    def _check_wf3_cryptographic_linkage(self) -> list[str]:
        events = self._events
        archive_gap = any(
            e.event_type is EventType.ARCHIVE
            and isinstance(e.payload, dict)
            and isinstance(e.payload.get("archived_count"), int)
            and e.payload["archived_count"] > 0
            for e in events
        )
        violations = []
        for i in range(1, len(events)):
            if archive_gap and i == 1:
                continue
            prev_event = events[i - 1]
            if (
                events[i].previous_event_id != prev_event.event_id
                or events[i]._prev_hash != prev_event.hash
            ):
                violations.append(events[i].event_id)
        return violations

    def _check_wf4_hash_correctness(self) -> list[str]:
        violations = []
        for e in self._events:
            try:
                expected = e._compute_hash()
            except Exception:
                violations.append(e.event_id)
                continue
            if e.hash != expected:
                violations.append(e.event_id)
        return violations

    def _check_wf5_distinct_event_ids(self) -> list[str]:
        seen: set[str] = set()
        duplicates: set[str] = set()
        for e in self._events:
            if e.event_id in seen:
                duplicates.add(e.event_id)
            seen.add(e.event_id)
        return sorted(duplicates)

    def _check_wf6_non_empty_actor(self) -> list[str]:
        return [e.event_id for e in self._events if not e.actor or not str(e.actor).strip()]

    def _check_wf7_timestamp_monotonicity(self) -> list[str]:
        violations = []
        last_dt: datetime | None = None
        for e in self._events:
            ts = self._parse_event_dt(e.timestamp)
            if last_dt is not None and ts < last_dt:
                violations.append(e.event_id)
            last_dt = ts
        return violations

    def _check_wf8_payload_schema(self) -> list[str]:
        return [e.event_id for e in self._events if not isinstance(e.payload, dict)]

    def _check_wf9_action_preconditions(self) -> list[str]:
        return [
            e.event_id
            for e in self._events
            if e.event_type in _ACTION_EVENT_TYPES
            and (not isinstance(e.payload, dict) or not e.payload.get("action"))
        ]

    def _check_wf10_hash_algorithm(self) -> list[str]:
        violations = []
        for e in self._events:
            h = e.hash
            if not h or len(h) != 64 or any(c not in "0123456789abcdef" for c in h.lower()):
                violations.append(e.event_id)
        return violations

    def _check_wf11_canonical_fields(self) -> list[str]:
        return [e.event_id for e in self._events[1:] if not e.previous_event_id]

    def _check_wf12_event_type_valid(self) -> list[str]:
        return [e.event_id for e in self._events if not isinstance(e.event_type, EventType)]

    def _check_wf13_evidence_schema(self) -> list[str]:
        return [e.event_id for e in self._events if _eal13_missing_fields(e)]

    def _check_wf14_proof_presence(self) -> list[str]:
        return [e.event_id for e in self._events if _eal14_missing_proof(e)]

    def _check_wf15_verdict_consistency(self) -> list[str]:
        return [e.event_id for e in self._events if _eal15_violated(e)]

    def well_formedness_report(self) -> dict[str, list[str]]:
        """Per-axiom well-formedness report (Theorem 7, axioms 1–15).

        Each key maps to the list of ``event_id``\\ s violating that
        axiom; an empty list means the axiom holds for the whole chain.
        """
        return {
            "axiom_1_genesis_anchoring": self._check_wf1_genesis_anchoring(),
            "axiom_2_shared_concept": self._check_wf2_shared_concept(),
            "axiom_3_cryptographic_linkage": self._check_wf3_cryptographic_linkage(),
            "axiom_4_hash_correctness": self._check_wf4_hash_correctness(),
            "axiom_5_distinct_event_ids": self._check_wf5_distinct_event_ids(),
            "axiom_6_non_empty_actor": self._check_wf6_non_empty_actor(),
            "axiom_7_timestamp_monotonicity": self._check_wf7_timestamp_monotonicity(),
            "axiom_8_payload_schema": self._check_wf8_payload_schema(),
            "axiom_9_action_preconditions": self._check_wf9_action_preconditions(),
            "axiom_10_hash_algorithm": self._check_wf10_hash_algorithm(),
            "axiom_11_canonical_fields": self._check_wf11_canonical_fields(),
            "axiom_12_event_type_valid": self._check_wf12_event_type_valid(),
            "axiom_13_evidence_schema": self._check_wf13_evidence_schema(),
            "axiom_14_proof_presence": self._check_wf14_proof_presence(),
            "axiom_15_verdict_consistency": self._check_wf15_verdict_consistency(),
        }

    def integrity_violations(self) -> list[str]:
        """Human-readable list of well-formedness violations, one string
        per (axiom, event) pair, e.g. ``"axiom_6_non_empty_actor: ..."``."""
        violations = []
        for axiom, event_ids in self.well_formedness_report().items():
            for event_id in event_ids:
                violations.append(f"{axiom}: event {event_id} violates {axiom}")
        return violations

    # -- Confidence aggregation (delegates to adl_lite.calibration) ---------

    def aggregated_confidence(self) -> float:
        """Bonus-formula aggregate γ_agg(C) over VALIDATE events (O(N);
        see :func:`adl_lite.calibration.aggregated_confidence`)."""
        from .calibration import aggregated_confidence as _aggregated_confidence

        return _aggregated_confidence(list(self._events))

    def calibrated_confidence(self, calibrator: Any = None) -> float:
        """Per-actor accuracy-weighted confidence γ_cal(C)."""
        from .calibration import (
            MARGINCalibrator,
            calibrated_confidence as _calibrated_confidence,
        )

        if calibrator is None:
            calibrator = MARGINCalibrator()
        return _calibrated_confidence(list(self._events), calibrator)

    def ewma_confidence(self, alpha: float = 0.3) -> float:
        """EWMA-calibrated confidence γ_ewma(C)."""
        from .calibration import ewma_confidence as _ewma_confidence

        return _ewma_confidence(list(self._events), alpha=alpha)

    def context_calibrated_confidence(self, calibrator: Any, context: str = "general") -> float:
        """Context-scoped calibrated confidence γ_ctx(C)."""
        from .calibration import context_calibrated_confidence as _context_calibrated

        return _context_calibrated(list(self._events), calibrator, context=context)

    def band_calibrated_confidence(
        self,
        calibrator: Any = None,
        bands: list[tuple[float, float, float]] | None = None,
    ) -> float:
        """Epistemic-band calibrated confidence γ_band(C)."""
        from .calibration import band_calibrated_confidence as _band_calibrated

        return _band_calibrated(list(self._events), calibrator, bands=bands)

    # -- Cold-storage wrappers ----------------------------------------------

    def archive(
        self,
        keep_last_n: int = 10,
        compressed: bool = False,
        base_dir: str | Path | None = None,
    ) -> Event | None:
        """Archive this chain to cold storage (see
        :meth:`adl_lite.cold_storage.ColdStorage.archive`)."""
        from ..storage.cold_storage import ColdStorage

        storage = ColdStorage(base_dir) if base_dir is not None else ColdStorage()
        return storage.archive(self, keep_last_n=keep_last_n, compressed=compressed)

    def unarchive(self, base_dir: str | Path | None = None) -> list[Event]:
        """Read this chain's cold-storage archive back as Event objects."""
        from ..storage.cold_storage import ColdStorage

        storage = ColdStorage(base_dir) if base_dir is not None else ColdStorage()
        marker = storage.marker(self.events)
        if marker:
            return storage.expand(self.events)[1 : 1 + marker.payload["archived_count"]]
        return storage.unarchive(self.concept_id)

    def history(self) -> list[dict[str, Any]]:
        return [
            {
                "event_id": e.event_id,
                "event_type": e.event_type.value,
                "actor": e.actor,
                "reasoning": e.reasoning,
                "timestamp": e.timestamp,
                "hash": e.hash,
                "payload": e.payload,
            }
            for e in self._events
        ]
