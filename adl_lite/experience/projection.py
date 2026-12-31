"""Reconstruct scoped, revisable knowledge separately from the lifecycle maxima."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from ..storage.atomic import staged_path
from .dependencies import DependencyIndex, Node, Rebuild
from .ledger import ExperienceLedger
from .records import (
    Cost,
    Decision,
    Digest,
    Frozen,
    Outcome,
    Reference,
    Text,
    Time,
    Version,
    canonical,
    fingerprint,
)

Resolver = Callable[[str], bytes | None]
_RELEASE = ("candidate",)


class Policy(Frozen):
    """Explicit, portable heuristics for a shadow recommendation, never an approval."""

    window: int = Field(default=8, ge=1, strict=True)
    minimum: int = Field(default=4, ge=1, strict=True)
    min_rate: float = Field(default=0.6, ge=0, le=1)
    min_coverage: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def possible(self) -> Policy:
        if self.minimum > self.window:
            raise ValueError("Minimum support exceeds the rolling window")
        return self


class Fact(Frozen):
    """Counts of verified, action-independent labels. No unchosen payoffs."""

    context: Text
    labels: tuple[tuple[Text, Cost], ...]
    sources: tuple[tuple[Text, Cost], ...]

    @property
    def n(self) -> int:
        return sum(count for _, count in self.labels)

    def mode(self, policy: Policy) -> str | None:
        if self.n < policy.minimum or not self.labels:
            return None
        ranking = sorted(self.labels, key=lambda item: -item[1])
        if len(ranking) > 1 and ranking[0][1] == ranking[1][1]:
            return None
        return ranking[0][0] if ranking[0][1] / self.n >= policy.min_rate else None


class Performance(Frozen):
    """Conditional on the observed executor, method and (for an intervention) action."""

    context: Text
    executor: Version
    method: Version
    action: Text | None
    executions: Cost
    n: Cost
    hits: Cost
    recent_executions: Cost
    recent_n: Cost
    recent_hits: Cost
    execution_cost: Cost
    sources: tuple[tuple[Text, Cost], ...]
    failures: tuple[Digest, ...]

    @model_validator(mode="after")
    def coherent(self) -> Performance:
        if (
            not self.recent_n <= self.n <= self.executions
            or not 0 < self.recent_executions <= self.executions
            or self.recent_n > self.recent_executions
            or self.executions - self.n < self.recent_executions - self.recent_n
            or self.hits > self.n
            or self.recent_hits > min(self.recent_n, self.hits)
            or self.n - self.hits < self.recent_n - self.recent_hits
            or sum(v for _, v in self.sources) != self.n
            or len(self.failures) != self.n - self.hits
        ):
            raise ValueError("Inconsistent performance counts")
        return self

    @property
    def recent_rate(self) -> float | None:
        return self.recent_hits / self.recent_n if self.recent_n else None

    @property
    def recent_interval(self) -> tuple[float, float] | None:
        """Descriptive 95% Wilson interval. Selection and dependence can bias it."""
        n, p, z = self.recent_n, self.recent_rate, 1.96
        if p is None:
            return None
        d = 1 + z * z / n
        mid = (p + z * z / (2 * n)) / d
        radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return max(0.0, mid - radius), min(1.0, mid + radius)


class Advice(Frozen):
    disposition: Literal["review", "pause", "candidate"]
    reason: Text
    alternative: Text | None = None
    performance: Performance | None = None


class Knowledge(Frozen):
    """A provisional method and its conditions, with a revision pinned to the source."""

    format: Literal["adl-knowledge/1"] = "adl-knowledge/1"
    stream: Text
    scope: Text
    task: Version
    purpose: Literal["observed", "simulation"]
    head: Digest
    known_at: Time
    policy: Policy
    unit: Text
    total_cost: Cost
    observations: Cost
    pending: Cost
    unavailable: Cost
    missing: tuple[Digest, ...]
    facts: tuple[Fact, ...]
    profiles: tuple[Performance, ...]
    coverage: tuple[tuple[Text, Cost, Cost], ...]

    @model_validator(mode="after")
    def counts(self) -> Knowledge:
        if any(n > size or not size for _, n, size in self.coverage):
            raise ValueError("Invalid coverage")
        if (
            sum(size for _, _, size in self.coverage)
            != self.pending + self.observations + self.unavailable
        ):
            raise ValueError("Inconsistent case counts")
        if sum(n for _, n, _ in self.coverage) != self.observations:
            raise ValueError("Inconsistent evidence counts")
        if len({f.context for f in self.facts}) != len(self.facts):
            raise ValueError("Repeated fact group")
        if any(sum(n for _, n in f.sources) != f.n for f in self.facts):
            raise ValueError("Inconsistent fact counts")
        if len({(p.context, p.executor, p.method, p.action) for p in self.profiles}) != len(
            self.profiles
        ):
            raise ValueError("Repeated performance group")
        if not self.missing and sum(p.n for p in self.profiles) != self.observations:
            raise ValueError("Incomplete performance counts")
        return self

    @property
    def digest(self) -> str:
        return fingerprint(self.model_dump(mode="json"))

    def advise(
        self,
        *,
        scope: str,
        task: Version,
        head: str,
        context: str,
        executor: Version,
        method: Version,
        action: str | None = None,
    ) -> Advice:
        """Use only with an independently supplied current head and task identity."""
        if scope != self.scope or task != self.task:
            return Advice(disposition="review", reason="outside_scope")
        if self.head != head:
            return Advice(disposition="review", reason="stale_revision")
        if self.purpose != "observed":
            return Advice(disposition="review", reason="simulation_only")
        if self.missing:
            return Advice(disposition="review", reason="missing_source")
        support = next(((n, total) for key, n, total in self.coverage if key == context), None)
        if not support:
            return Advice(disposition="review", reason="unseen_context")
        if support[0] / support[1] < self.policy.min_coverage:
            return Advice(disposition="review", reason="insufficient_coverage")
        fact = next((f for f in self.facts if f.context == context), None)
        alternative = fact.mode(self.policy) if fact and action is None else None
        perf = next(
            (
                p
                for p in self.profiles
                if (p.context, p.executor, p.method, p.action)
                == (context, executor, method, action)
            ),
            None,
        )
        if not perf or perf.recent_n < self.policy.minimum:
            return Advice(
                disposition="review",
                reason="insufficient_matched_feedback",
                alternative=alternative,
                performance=perf,
            )
        if perf.recent_n / perf.recent_executions < self.policy.min_coverage:
            return Advice(
                disposition="review",
                reason="insufficient_recent_coverage",
                alternative=alternative,
                performance=perf,
            )
        if perf.recent_rate is None or perf.recent_rate < self.policy.min_rate:
            return Advice(
                disposition="pause",
                reason="recent_below_threshold",
                alternative=alternative,
                performance=perf,
            )
        return Advice(
            disposition="candidate",
            reason="eligible_for_comparison",
            alternative=alternative,
            performance=perf,
        )

    def write(self, path: Path) -> None:
        if self.missing:
            raise ValueError("Resolve missing inputs before exporting a candidate")
        with staged_path(path) as tmp:
            tmp.write_bytes(
                canonical({"digest": self.digest, "knowledge": self.model_dump(mode="json")})
                + b"\n"
            )

    @classmethod
    def read(cls, path: Path, *, expected_digest: str | None = None) -> Knowledge:
        bundle = json.loads(path.read_bytes())
        if not isinstance(bundle, dict) or set(bundle) != {"knowledge", "digest"}:
            raise ValueError("Invalid knowledge bundle")
        result = cls.model_validate(bundle["knowledge"])
        if result.digest != bundle["digest"] or (
            expected_digest is not None and expected_digest != result.digest
        ):
            raise ValueError("Unexpected knowledge digest")
        return result


@dataclass(frozen=True)
class Projection:
    knowledge: Knowledge
    dependencies: Rebuild

    def explain(self, case_id: str) -> frozenset[Node]:
        """List consumers of an active case, including sibling statistics and the candidate."""
        return self.dependencies.graph.affected([("case", case_id)])


def _available(ref: Reference | None, resolve: Resolver | None) -> bool:
    if ref is None:
        return True
    try:
        data = resolve(ref.key) if resolve else None
    except (OSError, KeyError):
        return False
    return isinstance(data, bytes) and hashlib.sha256(data).hexdigest() == ref.sha256


def project(
    ledger: ExperienceLedger,
    policy: Policy | None = None,
    *,
    resolve: Resolver | None = None,
    previous: Projection | None = None,
) -> Projection:
    """Replay from active, independently observed labels. Every group is a pure function."""
    ledger = ledger.checked()
    policy = policy or Policy()
    spec = ledger.spec
    deps: dict[Node, list[Node]] = defaultdict(list)
    inputs: dict[Node, Any] = {}
    missing: set[str] = set()
    support: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    pending: dict[Node, list[Node]] = defaultdict(list)
    for case_id, d in sorted(ledger.choices.items()):
        row = ("case", case_id)
        outcome = ledger.outcomes.get(case_id)
        support[d.context][1] += 1
        for receipt in (d, outcome):
            if receipt is None:
                continue
            key = ("receipt", receipt.key)
            deps[key] = []
            deps[row].append(key)
            if _available(receipt.artifact, resolve):
                inputs[key] = receipt
            else:
                missing.add(fingerprint([spec.stream, receipt.key]))
        action = ("chosen", d.choice) if ledger.action_specific else ("label",)
        profile = (
            "profile",
            d.context,
            d.executor.name,
            d.executor.revision,
            d.method.name,
            d.method.revision,
            *action,
        )
        if not outcome:
            pending[profile].append(row)
            continue
        if all(k in inputs for k in deps[row]):
            support[d.context][0] += 1
        if outcome.label is not None:
            deps[("fact", d.context)].append(row)
        deps[profile].append(row)

    for group, open_rows in pending.items():
        if group in deps:
            deps[group].extend(open_rows)

    metadata = ("journal",)
    deps[metadata] = []
    inputs[metadata] = (ledger.head, ledger.costs)
    deps[_RELEASE] = [metadata] + sorted(k for k in deps if k[0] in ("profile", "fact", "case"))
    version = fingerprint(
        ["adl-projection/1", spec.model_dump(mode="json"), policy.model_dump(mode="json")]
    )
    graph = DependencyIndex(version, deps)

    def compute(node: Node, parents: Mapping[Node, Any]) -> Any:
        if node == _RELEASE:
            return tuple(sorted(k for k in parents if k[0] in ("profile", "fact")))
        if node[0] == "case":
            return tuple(parents.values())
        executions = sorted(
            parents.values(), key=lambda p: (p[0].occurred_at, p[0].known_at, p[0].key)
        )
        pairs: list[tuple[Decision, Outcome]] = [pair for pair in executions if len(pair) == 2]
        sources = tuple(sorted(Counter(o.source for _, o in pairs).items()))
        if node[0] == "fact":
            return Fact(
                context=node[1],
                labels=tuple(
                    sorted(Counter(o.label for _, o in pairs if o.label is not None).items())
                ),
                sources=sources,
            )
        d, o = pairs[0]
        hits = [y.correct(x) for x, y in pairs]
        # Late results can correct the past, but cannot make an old execution recent.
        window = executions[-policy.window :]
        recent = [pair[1].correct(pair[0]) for pair in window if len(pair) == 2]
        return Performance(
            context=d.context,
            executor=d.executor,
            method=d.method,
            action=d.choice if o.label is None else None,
            executions=len(executions),
            n=len(pairs),
            hits=sum(hits),
            recent_executions=len(window),
            recent_n=len(recent),
            recent_hits=sum(recent),
            execution_cost=sum(pair[0].cost for pair in executions),
            sources=sources,
            failures=tuple(fingerprint([spec.stream, y.key]) for x, y in pairs if not y.correct(x)),
        )

    rebuild = graph.rebuild(inputs, compute, previous=previous.dependencies if previous else None)
    available = [rebuild.values[k] for k in sorted(rebuild.values) if k[0] in ("fact", "profile")]
    n_available = sum(n for n, _ in support.values())
    view = Knowledge(
        stream=spec.stream,
        scope=spec.scope,
        task=spec.task,
        purpose=spec.purpose,
        head=ledger.head,
        known_at=ledger.known_at,
        policy=policy,
        unit=spec.unit,
        total_cost=ledger.costs,
        observations=n_available,
        unavailable=len(ledger.outcomes) - n_available,
        pending=len(ledger.choices) - len(ledger.outcomes),
        missing=tuple(sorted(missing)),
        coverage=tuple((c, n, size) for c, (n, size) in sorted(support.items())),
        facts=tuple(x for x in available if isinstance(x, Fact)),
        profiles=tuple(x for x in available if isinstance(x, Performance)),
    )
    return Projection(view, rebuild)
