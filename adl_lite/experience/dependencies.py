"""Explicit, deterministic invalidation of derived facts, scores and release candidates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from graphlib import TopologicalSorter
from types import MappingProxyType
from typing import Any

Node = tuple[str, ...]
Compute = Callable[[Node, Mapping[Node, Any]], Any]


@dataclass(frozen=True)
class Rebuild:
    """In-memory checkpoint. Values and source inputs must themselves be immutable."""

    graph: DependencyIndex
    values: Mapping[Node, Any]
    changed: frozenset[Node]
    blocked: frozenset[Node]
    removed: frozenset[Node]

    def require(self, node: Node) -> Any:
        if node in self.blocked:
            raise ValueError(f"Missing evidence for {node!r}")
        return self.values[node]


class DependencyIndex:
    """Register all inputs, including unavailable ones, with explicit empty dependencies.

    A node is an immutable tuple of components, never a concatenation of user keys.
    Change the version if the computation changes. Reuse is safe only for pure
    functions of the registered inputs. No incremental arithmetic is assumed.
    """

    def __init__(self, version: str, dependencies: Mapping[Node, Iterable[Node]]):
        if not version or not dependencies:
            raise ValueError("A dependency graph needs a version and explicit sources")
        self.version = version
        parents = {k: tuple(v) for k, v in dependencies.items()}
        children: dict[Node, list[Node]] = defaultdict(list)
        for key, items in parents.items():
            if (
                not key
                or not isinstance(key, tuple)
                or not all(isinstance(c, str) and c for c in key)
            ):
                raise ValueError("Invalid dependency key")
            if len(set(items)) != len(items):
                raise ValueError("Duplicate dependency")
            for item in items:
                if item not in parents:
                    raise ValueError(f"Unknown dependency {item!r}")
                children[item].append(key)
        self.order = tuple(TopologicalSorter(parents).static_order())
        self.parents = MappingProxyType(parents)
        self.children = MappingProxyType({k: tuple(v) for k, v in children.items()})
        self.sources = frozenset(k for k, v in parents.items() if not v)

    def affected(self, changes: Iterable[Node]) -> frozenset[Node]:
        seen = set(changes)
        if not seen.issubset(self.parents):
            raise ValueError("Unknown change. Rebuild the dependency graph.")
        queue = list(seen)
        while queue:
            for child in self.children.get(queue.pop(), ()):
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
        return frozenset(seen)

    def rebuild(
        self, inputs: Mapping[Node, Any], compute: Compute, *, previous: Rebuild | None = None
    ) -> Rebuild:
        """Supply the complete current set of available inputs, never just a delta.

        Missing leaves block every dependent. Reappearance, removal, a changed
        dependency list and a new algorithm version all invalidate cached values.
        A failed computation cannot mutate the last successful checkpoint.
        """
        if not inputs.keys() <= self.sources:
            raise ValueError("Unregistered or derived input")
        blocked = self.affected(self.sources - inputs.keys())
        removed = (
            frozenset(previous.graph.parents.keys() - self.parents.keys())
            if previous
            else frozenset()
        )
        if previous is None or previous.graph.version != self.version:
            changed = frozenset(self.parents)
        else:
            changes = {k for k, v in self.parents.items() if previous.graph.parents.get(k) != v}
            changes.update(
                k for k in inputs if k not in previous.values or inputs[k] != previous.values[k]
            )
            changes.update(self.sources - inputs.keys() - previous.blocked)
            changed = self.affected(changes)
        values: dict[Node, Any] = {}
        for key in self.order:
            if key in blocked:
                continue
            if key in self.sources:
                values[key] = inputs[key]
            elif previous and key not in changed and key in previous.values:
                values[key] = previous.values[key]
            else:
                values[key] = compute(
                    key, MappingProxyType({k: values[k] for k in self.parents[key]})
                )
        return Rebuild(self, MappingProxyType(values), changed, blocked, removed)
