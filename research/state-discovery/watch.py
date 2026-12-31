from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from math import log

from domain import VAR, Machine, word

SUFFIXES = tuple(map(word, range(15)))
ALPHA = 0.01
LIMIT = log(511 / ALPHA)
BUDGET = 1800


@dataclass(frozen=True)
class Contrast:
    left: str
    right: str
    suffix: str

    def pair(self):
        return self.left + self.suffix, self.right + self.suffix


def access(old):
    route = {0: ""}
    queue = [0]
    for q in queue:
        for letter, dest in zip("AB", old.edges[q]):
            if dest not in route:
                route[dest] = route[q] + letter
                queue.append(dest)
    if len(route) != len(old.edges):
        raise ValueError("unreachable state")
    return route


def questions(old):
    route = access(old)
    return [
        Contrast(route[q] + a, route[r], ending)
        for q in route
        for a, r in zip("AB", old.edges[q])
        if route[q] + a != route[r]
        for ending in SUFFIXES
    ]


def first_crossing(bits, size):
    barrier = log(2 * size / ALPHA)
    win, lose = log(1.9), log(0.1)
    up = [float("-inf")] * size
    down = up.copy()
    for i, bit in enumerate(bits):
        visit, lane = divmod(i, size)
        start = -log((visit + 1) * (visit + 2))
        up[lane] = max(up[lane], start) + (win if bit else lose)
        down[lane] = max(down[lane], start) + (lose if bit else win)
        if max(up[lane], down[lane]) >= barrier:
            return i + 1
    return None


class Abstain(Exception):
    pass


class EvidenceTable:
    def __init__(self, measure):
        self.measure = measure
        self.reads = {}
        self.labels = {}
        self.used = 0

    def sign(self, text):
        if text in self.labels:
            return self.labels[text]
        if len(text) > 8:
            raise Abstain("depth")
        history = self.reads[text] = []
        ratio = 0.0
        for _ in range(40):
            if self.used >= BUDGET:
                raise Abstain("budget")
            self.used += 1
            y = self.measure(text)
            history.append(y)
            ratio += 2 * y / VAR
            if abs(ratio) >= LIMIT:
                self.labels[text] = 1 if ratio > 0 else -1
                return self.labels[text]
        raise Abstain("uncertain")


def revise(old: Machine, alert: Contrast, sign) -> Machine:
    x, y = alert.pair()
    if sign(x) == sign(y):
        raise Abstain("unconfirmed")

    @cache
    def row(p):
        return tuple(sign(p + s) for s in SUFFIXES)

    keys = {}

    def identify(p):
        key = row(p)
        index = keys.setdefault(key, len(keys))
        if index >= 5:
            raise Abstain("state limit")
        return index

    for p in (*access(old).values(), alert.left):
        identify(p)
    reached = {0}
    frontier = [""]
    edges = {}
    for p in frontier:
        if len(p) > 4:
            raise Abstain("access length")
        edge = []
        for action in "AB":
            nxt = identify(p + action)
            edge.append(nxt)
            if nxt not in reached:
                reached.add(nxt)
                frontier.append(p + action)
        edges[identify(p)] = tuple(edge)
    if len(edges) != len(keys):
        raise Abstain("unreachable")
    return Machine(tuple(edges[i] for i in range(len(keys))), tuple(r[0] for r in keys))


def repair(old, alert, measure):
    evidence = EvidenceTable(measure)
    try:
        new = revise(old, alert, evidence.sign)
        if any(new.output(p) != v for p, v in evidence.labels.items()):
            raise Abstain("inconsistent")
        return new, "revised", evidence
    except Abstain as exc:
        return old, str(exc), evidence
