"""Immutable observations. A business case can have only one observed choice per stream."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    model_validator,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Cost = Annotated[int, Field(ge=0, strict=True)]
Time = Annotated[AwareDatetime, AfterValidator(lambda t: t.astimezone(timezone.utc))]
TIME = TypeAdapter(Time)


def canonical(data: Any) -> bytes:
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def fingerprint(data: Any) -> str:
    return hashlib.sha256(canonical(data)).hexdigest()


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class Version(Frozen):
    name: Text
    revision: Text


class Reference(Frozen):
    """Opaque lookup key. Readers never open an arbitrary path supplied in a receipt."""

    key: Text
    sha256: Digest

    @classmethod
    def of(cls, key: str, contents: bytes) -> Reference:
        return cls(key=key, sha256=hashlib.sha256(contents).hexdigest())


class JournalSpec(Frozen):
    stream: Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,120}$")]
    scope: Annotated[str, StringConstraints(pattern=r"^(public|(shared|private|user)/\S+)$")]
    task: Version
    owner: Text
    reviewers: tuple[Text, ...] = Field(min_length=1)
    opened_at: Time
    unit: Text
    purpose: Literal["observed", "simulation"] = "observed"

    @model_validator(mode="after")
    def unique_reviewers(self) -> JournalSpec:
        if len(set(self.reviewers)) != len(self.reviewers):
            raise ValueError("Duplicate reviewer")
        return self


class Receipt(Frozen):
    key: Text
    case_id: Text
    source: Text
    occurred_at: Time
    known_at: Time
    cost: Cost = 0
    artifact: Reference | None = None

    @model_validator(mode="after")
    def available(self) -> Receipt:
        if self.known_at < self.occurred_at:
            raise ValueError("A receipt cannot be known before it occurs")
        return self


class Decision(Receipt):
    kind: Literal["decision"] = "decision"
    stage: Literal["proposal", "attempt", "executed"]
    context: Text
    visible: tuple[tuple[Text, Text], ...]
    executor: Version
    method: Version
    choice: Text

    @model_validator(mode="after")
    def no_duplicate_features(self) -> Decision:
        if len(dict(self.visible)) != len(self.visible):
            raise ValueError("Ambiguous feature")
        return self


class Assessment(Receipt):
    """Review and hypothetical judgments stay out of the measured sample."""

    kind: Literal["assessment"] = "assessment"
    decision: Text
    basis: Literal["opinion", "simulation"]
    claim: Text


class Outcome(Receipt):
    """A task label scores a prediction. An observed action only scores that choice."""

    kind: Literal["outcome"] = "outcome"
    decision: Text
    evidence: Text
    label: Text | None = None
    success: Annotated[bool, Field(strict=True)] | None = None
    supersedes: Text | None = None
    reason: Text | None = None

    @model_validator(mode="after")
    def check_outcome(self) -> Outcome:
        if (self.label is None) == (self.success is None):
            raise ValueError("Record one independent label or one realized action result")
        if self.supersedes and not self.reason:
            raise ValueError("A correction requires a reason")
        return self

    def correct(self, decision: Decision) -> bool:
        if self.decision != decision.key or self.case_id != decision.case_id:
            raise ValueError("Mismatched case or action")
        if self.success is not None:
            return self.success
        return decision.choice == self.label


class Withdrawal(Receipt):
    kind: Literal["withdrawal"] = "withdrawal"
    target: Text
    reason: Text


Entry = Annotated[Decision | Assessment | Outcome | Withdrawal, Field(discriminator="kind")]
ENTRY = TypeAdapter(Entry)


def cutoff(value: str | datetime) -> datetime:
    return TIME.validate_python(value)
