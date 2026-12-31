"""ADL research projection. No live permissions or lifecycle promotions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from adl_lite.events.chain import EventChain
from adl_lite.events.event_hot import Event, EventType

from .calendar import METHODS, MONTHS, UNIT, Month, rank
from .offers import Offer, canonical

SCHEDULE = tuple((site, m) for site in ("seoul", "london") for m in MONTHS[site])
EPOCH = datetime(2026, 12, 26, tzinfo=timezone.utc)
REVIEWER = "local.calendar.scorer"


@dataclass(frozen=True)
class Review:
    approved: bool
    basis: str
    wins: int
    ties: int
    losses: int
    gain: float
    reason: str


def assess(offer: Offer, receiver: str, history: list[Month]) -> Review:
    if receiver not in ("clock", "self") or any(
        m.days != offer.days or m.site not in ("seoul", "london") for m in history
    ):
        raise ValueError("Feedback outside receiver scope")
    london = [m for m in history if m.site == "london"]
    use_local = len(london) >= 3
    window = london[-6:] if use_local else [m for m in history if m.site == "seoul"]
    differences = [
        m.loss[m.baseline(receiver)] - m.loss[offer.method] for m in window if offer.method
    ]
    wins = sum(d > 0 for d in differences)
    losses = sum(d < 0 for d in differences)
    if offer.evidence != "matched":
        reason = offer.evidence
    elif wins + losses < 3:
        reason = "insufficient"
    elif wins <= losses:
        reason = "no_majority"
    elif sum(differences) <= 0:
        reason = "no_gain"
    else:
        reason = "supported"
    return Review(
        reason == "supported",
        "london" if use_local else "seoul",
        wins,
        differences.count(0),
        losses,
        round(sum(differences) / (len(differences) * UNIT), 12) if differences else 0.0,
        reason,
    )


def choices(
    offers: tuple[Offer, Offer], history: list[Month], receiver: str, local: str
) -> tuple[dict[str, str], dict[str, Review]]:
    ksi, ranked = offers
    if (
        local not in METHODS
        or receiver not in ("clock", "self")
        or ksi.source != "ksi"
        or ranked.source != "rank"
        or ksi.days != ranked.days
    ):
        raise ValueError("Incompatible scoring context")
    fallback = "1h-any" if receiver == "clock" else local
    reviews = {p.source: assess(p, receiver, history) for p in offers}
    methods = {"own": fallback, "rolling": rank(history)}
    for offer in offers:
        methods[offer.source] = offer.method or fallback
        methods[offer.source + "_review"] = (
            methods[offer.source] if reviews[offer.source].approved else fallback
        )
    return methods, reviews


class Journal:
    """A deterministic, inspectable log of local measurements."""

    def __init__(
        self,
        name: str,
        protocol: str,
        registration: dict[str, Any],
        *,
        reviewer: str = REVIEWER,
        scope: str = "private/ksi-study",
    ) -> None:
        self.chain = EventChain(name)
        self.reviewer = reviewer
        self._append(
            EventType.REGISTER,
            "local.handoff",
            {
                **registration,
                "scope": scope,
                "protocol": protocol,
                "clock": "synthetic-order",
            },
        )

    @property
    def head(self) -> str:
        return self.chain[-1].hash

    def _append(self, kind: EventType, actor: str, payload: dict[str, Any]) -> None:
        seq = len(self.chain)
        name = self.chain.concept_id
        self.chain.append(
            Event(
                event_id=f"{name}.{seq:03d}",
                concept_id=name,
                event_type=kind,
                actor=actor,
                timestamp=(EPOCH + timedelta(seconds=seq)).isoformat(),
                payload=payload,
            )
        )

    def record(self, data: dict[str, Any]) -> None:
        self._append(EventType.EVIDENCE, self.reviewer, data)

    def verify(self) -> None:
        if not self.chain.verify_integrity(full=True):
            raise ValueError("Invalid event chain")

    def export(self, *, rust: bool = False) -> str:
        self.verify()
        if rust:
            from adl_lite.kernel_authority import load_kernel

            kernel = load_kernel()
        prev = ""
        lines = []
        for event in self.chain.events:
            row = event.model_dump(mode="json", exclude={"signature", "proof", "reasoning"})
            row["prev_hash"] = prev
            line = canonical(row)
            if rust and kernel.legacy_hash_json(line) != event.hash:
                raise ValueError("ADL and Rust event hashes differ")
            lines.append(line)
            prev = event.hash
        return "\n".join(lines) + "\n"


class History(Journal):
    """Maintain separate, ordered evidence per budget. Corrections require withdrawal."""

    def __init__(self, ksi: Offer, ranked: Offer) -> None:
        if ksi.source != "ksi" or ranked.source != "rank" or ksi.days != ranked.days:
            raise ValueError("Expected two offers for the same budget")
        self.days = ksi.days
        super().__init__(
            f"calendar-handoff-{self.days}d",
            "calendar-01",
            {"days": self.days, "ksi": asdict(ksi), "rank": asdict(ranked)},
        )

    def _active(self) -> dict[tuple[str, str], Event]:
        self.verify()
        active: dict[tuple[str, str], Event] = {}
        for event in self.chain.events[1:]:
            if event.actor != REVIEWER:
                raise ValueError("Unknown evidence source")
            payload = event.payload
            key = (payload["site"], payload["month"])
            if event.event_type == EventType.REVOKE:
                if (
                    key not in active
                    or active[key].event_id != payload["target"]
                    or not payload["reason"].strip()
                ):
                    raise ValueError("Unknown withdrawal")
                del active[key]
            elif (
                event.event_type == EventType.EVIDENCE
                and key not in active
                and payload["days"] == self.days
                and key in SCHEDULE
            ):
                active[key] = event
            else:
                raise ValueError("Invalid or duplicated evidence")
        return active

    def close(self, row: Month) -> None:
        if row.days != self.days:
            raise ValueError("Wrong budget")
        active = self._active()
        first_missing = next((k for k in SCHEDULE if k not in active), None)
        if (row.site, row.month) != first_missing:
            raise ValueError("Out-of-order or duplicate month")
        self.record(asdict(row))

    def withdraw(self, site: str, month: str, reason: str) -> None:
        target = self._active().get((site, month))
        if target is None or not reason.strip():
            raise ValueError("Withdrawal needs an active event and reason")
        self._append(
            EventType.REVOKE,
            REVIEWER,
            {"site": site, "month": month, "target": target.event_id, "reason": reason},
        )

    def decide(
        self, month: str, receiver: str, local: str
    ) -> tuple[dict[str, str], dict[str, Review]]:
        active = self._active()
        cursor = SCHEDULE.index(("london", month))
        if set(active) != set(SCHEDULE[:cursor]):
            raise ValueError("Missing evidence or future leakage")
        rows = [Month(**active[key].payload) for key in SCHEDULE[:cursor]]
        root = self.chain[0].payload
        offers = (Offer(**root["ksi"]), Offer(**root["rank"]))
        return choices(offers, rows, receiver, local)
