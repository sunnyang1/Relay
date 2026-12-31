"""Domain boundary. Free-form discussion cannot instruct the receiver."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from .calendar import BUDGETS, METHODS, MONTHS, UNIT, Month, dump, rank

KSI_COMMIT = "ac709263bc3d316fdf9682fcf7b5475a9f86c16f"
MODEL = "qwen2.5-coder-3b-instruct-q4_k_m.gguf"


def canonical(doc: Any) -> str:
    return json.dumps(
        doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def fingerprint(doc: Any) -> str:
    return sha256(canonical(doc).encode()).hexdigest()


def action(method: str) -> str:
    if method not in METHODS:
        raise ValueError("Unrecognized method")
    return f"calendar_group('{method}')"


def assertions(donor: list[Month]) -> dict[str, str]:
    if (
        not donor
        or tuple(m.month for m in donor) != MONTHS["capital"]
        or any(m.site != "capital" or m.days != donor[0].days for m in donor)
    ):
        raise ValueError("Expected 24 Capital months with one observation budget")
    return {
        method: f"{action(method)} had mean Brier "
        f"{sum(r.loss[method] for r in donor) / (len(donor) * UNIT):.8f} "
        f"over 24 months with {donor[0].days} days of observations."
        for method in METHODS
    }


@dataclass(frozen=True)
class Offer:
    source: str
    days: int
    method: str | None
    evidence: str
    reference: str

    def __post_init__(self) -> None:
        if (
            self.source not in ("rank", "ksi")
            or type(self.days) is not int
            or self.days not in BUDGETS
            or (self.method is not None and self.method not in METHODS)
            or self.evidence not in ("matched", "unmatched", "no_method")
            or (self.method is None) != (self.evidence == "no_method")
            or not self.reference
        ):
            raise ValueError("Invalid offer")


def ranked_offer(donor: list[Month]) -> Offer:
    assertions(donor)
    return Offer("rank", donor[0].days, rank(donor), "matched", fingerprint(dump(donor)))


def received_offer(donor: list[Month], delivery: dict[str, Any]) -> Offer:
    statements = assertions(donor)
    days = donor[0].days
    if (
        delivery["days"] != days
        or delivery["donor"] != fingerprint(dump(donor))
        or delivery["ksi"] != KSI_COMMIT
        or delivery["model"] != MODEL
        or delivery["statements"] != statements
    ):
        raise ValueError("Mismatched source or proposal scope")
    bundle = delivery["bundle"]
    items = bundle.get("transferable_insights", []) if isinstance(bundle, dict) else []
    item = items[0] if len(items) == 1 and isinstance(items[0], dict) else {}
    method = next((m for m in METHODS if action(m) == item.get("text")), None)
    if method != delivery["received"]:
        raise ValueError("Delivery does not reflect upstream seed")
    ref = fingerprint(delivery)
    if method is None:
        return Offer("ksi", days, None, "no_method", ref)
    index = METHODS.index(method) + 1
    expected = [{"post_id": index, "quote": statements[method]}]
    matched = canonical(item.get("evidence")) == canonical(expected) and canonical(
        bundle.get("evidence_post_ids")
    ) == canonical([index])
    return Offer("ksi", days, method, "matched" if matched else "unmatched", ref)
