from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from domain import DEPTH, N_WORDS, Edges, Machine, word
from evidence import SINGLE, Evidence, Log, estimate


@dataclass(frozen=True)
class Proposal:
    edges: Edges
    access: tuple[int, ...]
    depth: int
    flip: int | None


@dataclass(frozen=True)
class Discovery:
    model: Machine
    proposal: Proposal
    score: float
    candidates: int


def signature(signs: bytes, prefix: int, depth: int) -> bytes:
    return b"".join(
        signs[((prefix + 1) << j) - 1 : ((prefix + 2) << j) - 1]
        for j in range(depth + 1)
    )


def grow(signs: bytes, depth: int, flip: int | None = None) -> Proposal | None:
    access = [0]
    index = {signature(signs, 0, depth): 0}
    edges = []
    for prefix in access:
        if (prefix + 1).bit_length() + depth > DEPTH:
            return None
        row = []
        for child in (2 * prefix + 1, 2 * prefix + 2):
            key = signature(signs, child, depth)
            if key not in index:
                index[key] = len(access)
                access.append(child)
            row.append(index[key])
        edges.append((row[0], row[1]))
    return Proposal(tuple(edges), tuple(access), depth, flip)


def implied(edges: Edges, labels: bytes) -> bytes:
    states = [0]
    for i in range(N_WORDS // 2):
        states.extend(edges[states[i]])
    return bytes(labels[q] for q in states)


def ideal(signs: bytes) -> Machine | None:
    for depth in range(DEPTH):
        graph = grow(signs, depth)
        if graph is not None:
            labels = bytes(signs[i] for i in graph.access)
            if implied(graph.edges, labels) == signs:
                return Machine(graph.edges, tuple(2 * c - 1 for c in labels))
    return None


def variants(data: Evidence):
    z = data.z()
    raw = (z > 0).astype(np.uint8).tobytes()
    yield raw, None
    for ix in np.argsort(np.abs(z), kind="stable")[:12]:
        i = int(ix)
        yield raw[:i] + bytes([1 - raw[i]]) + raw[i + 1 :], i


def discover(observations: Log, max_depth: int = DEPTH - 1) -> Discovery:
    data = Evidence.from_log(observations)
    if data.count.min() == 0:
        raise ValueError("initial sweep incomplete")
    best, model = estimate(SINGLE, data)
    winner = Proposal(SINGLE, (0,), -1, None)
    scored = {SINGLE: (best, model)}
    for signs, flip in variants(data):
        for depth in range(max_depth + 1):
            graph = grow(signs, depth, flip)
            if graph is None or graph.edges == SINGLE:
                continue
            if graph.edges not in scored:
                scored[graph.edges] = estimate(graph.edges, data)
            value, candidate = scored[graph.edges]
            if value <= best:
                continue
            emitted = implied(graph.edges, bytes(x > 0 for x in candidate.levels))
            if all(
                signature(emitted, p, depth) == signature(signs, p, depth)
                for p in graph.access
            ):
                winner, best, model = graph, value, candidate
    return Discovery(model, winner, best, len(scored))


def witnesses(result: Discovery) -> list[dict]:
    graph = result.proposal
    out = []
    for i, p in enumerate(graph.access):
        for q in graph.access[:i]:
            left, right = word(q), word(p)
            for j in range((2 << graph.depth) - 1):
                suffix = word(j)
                a = result.model.output(left + suffix)
                b = result.model.output(right + suffix)
                if (a > 0) != (b > 0):
                    out.append({"left": left, "right": right, "suffix": suffix})
                    break
            else:
                raise ValueError("state lacks a distinguishing continuation")
    return out
