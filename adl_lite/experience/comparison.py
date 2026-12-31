"""Paired, pre-outcome comparisons. Only independently labeled predictions are comparable."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from .ledger import ExperienceLedger
from .projection import Resolver, project
from .records import Cost, Digest, Frozen, JournalSpec, Outcome, Text, Version, fingerprint


class Proposal(Frozen):
    """Frozen labels per case. Accounting uses the same integer units as the stream."""

    method: Version
    labels: tuple[tuple[Text, Text], ...] = Field(min_length=1)
    new_feedback: Cost
    inherited_feedback: Cost
    maintenance_cost: Cost | None = None

    @model_validator(mode="after")
    def unique(self) -> Proposal:
        if len(dict(self.labels)) != len(self.labels):
            raise ValueError("Duplicate prediction for one case")
        return self


class Terms(Frozen):
    """The comparator, budget and loss tradeoff must be declared before scoring."""

    feedback_budget: Cost
    minimum_cases: int = Field(gt=0, strict=True)
    value_per_fix: int = Field(gt=0, strict=True)
    loss_per_regression: int = Field(gt=0, strict=True)


class Comparison(Frozen):
    plan: Digest
    head: Digest
    executor: Version
    control: Version
    challenger: Version
    n: Cost
    baseline_hits: Cost
    hits: Cost
    fixes: Cost
    regressions: Cost
    gross: int
    net: int | None
    disposition: Literal["review", "pause", "candidate"]
    reason: Text

    def current(self, ledger: ExperienceLedger) -> bool:
        return self.head == ledger.head


class Panel(Frozen):
    """Pin a single executor, matched cases, alternatives, policy and pre-feedback prefix.

    An external party can retain the digest before revealing independent labels.
    The local object cannot establish that a producer was blind to those labels.
    """

    format: Literal["adl-paired-panel/1"] = "adl-paired-panel/1"
    spec: JournalSpec
    head: Digest
    executor: Version
    terms: Terms
    proposals: tuple[Proposal, ...] = Field(min_length=2)

    @property
    def digest(self) -> str:
        return fingerprint(self.model_dump(mode="json"))

    @model_validator(mode="after")
    def consistent(self) -> Panel:
        if len({p.method for p in self.proposals}) != len(self.proposals):
            raise ValueError("Duplicate method version")
        keys = set(dict(self.proposals[0].labels))
        for p in self.proposals:
            if p.new_feedback > self.terms.feedback_budget:
                raise ValueError("Feedback budget exceeded")
            if set(dict(p.labels)) != keys:
                raise ValueError("Unmatched predictions")
        return self

    @classmethod
    def freeze(
        cls, ledger: ExperienceLedger, terms: Terms, proposals: tuple[Proposal, ...]
    ) -> Panel:
        if not ledger.choices or any(isinstance(r, Outcome) for r in ledger.records.values()):
            raise ValueError("Freeze on a fresh cohort before ingesting outcomes")
        executors = {d.executor for d in ledger.choices.values()}
        if len(executors) != 1:
            raise ValueError("Evaluate each executor version separately")
        if not proposals or set(dict(proposals[0].labels)) != ledger.choices.keys():
            raise ValueError("Missing or extra evaluation cases")
        return cls(
            spec=ledger.spec,
            head=ledger.head,
            executor=executors.pop(),
            terms=terms,
            proposals=proposals,
        )

    def evaluate(
        self,
        ledger: ExperienceLedger,
        *,
        control: Version,
        expected_digest: str,
        resolve: Resolver | None = None,
    ) -> tuple[Comparison, ...]:
        if expected_digest != self.digest or self.spec != ledger.spec:
            raise ValueError("Unexpected panel or scope")
        before = ledger.at(through=self.head)
        if (
            Panel.freeze(before, self.terms, self.proposals) != self
            or ledger.choices != before.choices
            or ledger.choices.keys() != ledger.outcomes.keys()
        ):
            raise ValueError("Missing results or changed evaluation cohort")
        if project(ledger, resolve=resolve).knowledge.missing:
            raise ValueError("Missing supporting artifact")
        if any(o.label is None for o in ledger.outcomes.values()):
            raise ValueError("An observed action outcome cannot score unchosen alternatives")
        selected = next((p for p in self.proposals if p.method == control), None)
        if selected is None:
            raise ValueError("Unknown comparator")
        known = {key: o.label for key, o in ledger.outcomes.items()}
        baseline = {key: label == known[key] for key, label in selected.labels}
        results = []
        digest = self.digest
        for p in self.proposals:
            if p == selected:
                continue
            fixes = losses = 0
            for key, label in p.labels:
                hit = label == known[key]
                fixes += int(hit and not baseline[key])
                losses += int(not hit and baseline[key])
            gross = self.terms.value_per_fix * fixes - self.terms.loss_per_regression * losses
            net = (
                gross - p.maintenance_cost + selected.maintenance_cost
                if p.maintenance_cost is not None and selected.maintenance_cost is not None
                else None
            )
            state: Literal["review", "pause", "candidate"] = "review"
            if self.spec.purpose == "simulation":
                reason = "simulation_only"
            elif len(known) < self.terms.minimum_cases:
                reason = "insufficient_cases"
            elif net is None:
                reason = "costs_unknown"
            elif net <= 0:
                state, reason = "pause", "no_net_gain"
            else:
                state, reason = "candidate", "positive_paired_balance"
            results.append(
                Comparison(
                    plan=digest,
                    head=ledger.head,
                    executor=self.executor,
                    control=control,
                    challenger=p.method,
                    n=len(known),
                    baseline_hits=sum(baseline.values()),
                    hits=sum(baseline.values()) + fixes - losses,
                    fixes=fixes,
                    regressions=losses,
                    gross=gross,
                    net=net,
                    disposition=state,
                    reason=reason,
                )
            )
        return tuple(results)
