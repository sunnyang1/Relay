"""A portable decision rule, and the strictly separate fitter that produces it."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from .cases import DESKS, SIZE, digest

MIX = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
MODEL = len(MIX)
N_OPTIONS = MODEL + 1
CLASSES = tuple(range(SIZE))
Features = tuple[str, ...]
Weights = tuple[int, ...]


def features(text: str) -> Features:
    words = re.findall("[a-z0-9]+", text.lower())
    keys = {"w/" + word for word in words}
    keys.update(f"b/{a}/{b}" for a, b in zip(words, words[1:], strict=False))
    for word in words:
        padded = f"^{word}$"
        keys.update("c/" + padded[i : i + 3] for i in range(len(word)))
    return tuple(sorted(digest(key)[:16] for key in keys))


@dataclass(frozen=True)
class Signal:
    uid: str
    desk: int
    wave: int
    keys: Features
    choice: int
    scores: tuple[float, ...]

    @cached_property
    def probabilities(self) -> tuple[float, ...]:
        values = tuple(math.exp(score) for score in self.scores)
        z = math.fsum(values)
        return tuple(v / z for v in values)


@dataclass(frozen=True)
class Feedback:
    signal: Signal
    truth: int


@dataclass(frozen=True)
class Book:
    """Label-conditioned document counts. Contains no individual requests or judgments."""

    counts: tuple[tuple[tuple[str, int], ...], ...] = ((),) * SIZE

    def learn(self, events: Iterable[Feedback]) -> Book:
        rows = [Counter(dict(row)) for row in self.counts]
        for event in events:
            rows[event.truth].update(event.signal.keys)
        return Book(tuple(tuple(sorted(row.items())) for row in rows))

    @cached_property
    def vectors(self) -> tuple[dict[str, float], tuple[dict[str, float], ...]]:
        freq = Counter(k for row in self.counts for k, _ in row)
        idf = {k: 1 + math.log((1 + SIZE) / (1 + f)) for k, f in freq.items()}
        rows = []
        for row in self.counts:
            raw = {k: n * idf[k] for k, n in row}
            norm = math.sqrt(math.fsum(v * v for v in raw.values())) or 1.0
            rows.append({k: v / norm for k, v in raw.items()})
        return idf, tuple(rows)

    def cosine(self, keys: Features) -> tuple[float, ...]:
        idf, rows = self.vectors
        known = [(k, idf[k]) for k in keys if k in idf]
        length = math.sqrt(math.fsum(v * v for _, v in known)) or 1.0
        return tuple(math.fsum(row.get(k, 0.0) * v for k, v in known) / length for row in rows)

    def options(self, x: Signal) -> tuple[int, ...]:
        t = self.cosine(x.keys)
        m = x.probabilities

        def best(w: float) -> int:
            return max(CLASSES, key=lambda j: t[j] + w * m[j])

        votes = tuple(best(w) for w in MIX)
        return (*votes, x.choice)


Books = tuple[Book, ...]
EMPTY = tuple(Book() for _ in DESKS)


def restored(data: list[Any]) -> Books:
    if len(data) != len(DESKS) or any(len(rows) != SIZE for rows in data):
        raise ValueError("Invalid method dimensions")
    return tuple(Book(tuple(tuple((k, n) for k, n in row) for row in rows)) for rows in data)


@dataclass(frozen=True)
class Method:
    books: Books
    weights: Weights

    def __post_init__(self) -> None:
        if (
            len(self.books) != len(DESKS)
            or len(self.weights) != len(DESKS)
            or not all(type(i) is int and 0 <= i < N_OPTIONS for i in self.weights)
        ):
            raise ValueError("Invalid method descriptor")

    def predict(self, x: Signal) -> int:
        index = self.weights[x.desk]
        if index == MODEL:
            return x.choice
        if index == 0:
            values = self.books[x.desk].cosine(x.keys)
            return values.index(max(values))
        return self.books[x.desk].options(x)[index]


@dataclass(frozen=True)
class Trial:
    uid: str
    desk: int
    wave: int
    mask: int

    @classmethod
    def review(cls, book: Book, event: Feedback) -> Trial:
        x = event.signal
        mask = sum((v == event.truth) << i for i, v in enumerate(book.options(x)))
        return cls(x.uid, x.desk, x.wave, mask)


@dataclass(frozen=True)
class Evidence:
    n: int
    hits: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if (
            self.n <= 0
            or len(self.hits) != len(DESKS)
            or any(
                len(row) != N_OPTIONS or any(n < 0 or n > self.n for n in row) for row in self.hits
            )
        ):
            raise ValueError("Invalid performance table")

    @classmethod
    def reduce(cls, trials: Sequence[Trial]) -> Evidence:
        rows = [[0] * N_OPTIONS for _ in DESKS]
        if len({event.uid for event in trials}) != len(trials):
            raise ValueError("Repeated evidence")
        sizes = Counter(event.desk for event in trials)
        if set(sizes) != set(DESKS) or len(set(sizes.values())) != 1:
            raise ValueError("Missing or unbalanced desk evidence")
        for event in trials:
            if not 0 <= event.mask < (1 << N_OPTIONS):
                raise ValueError("Invalid candidate mask")
            for j in range(N_OPTIONS):
                rows[event.desk][j] += (event.mask >> j) & 1
        return cls(sizes[0], tuple(tuple(row) for row in rows))

    def domain(self, desk: int, option: int) -> int:
        start = desk // 3 * 3
        return sum(self.hits[d][option] for d in range(start, start + 3))


def select(
    current: Evidence,
    inherited: Weights | None = None,
    *,
    rule: str = "D",
    history: Evidence | None = None,
) -> Weights:
    if rule not in ("D", "G", "E", "P", "S") or (rule in ("E", "P", "S")) != (history is not None):
        raise ValueError("History not allowed or required for this rule")

    def score(d: int, j: int) -> int:
        # Common denominator 3 * current.n * history.n keeps ties exact.
        group = current.domain(d, j)
        if rule == "G":
            return group
        base = 3 * current.n * current.hits[d][j] + 10 * group
        if history is None:
            return base
        other = d // 3 * 3 + (d + 1) % 3 if rule == "S" else d
        residual = 3 * history.hits[other][j]
        if rule != "P":
            residual -= history.domain(d, j)
        return base * history.n + 10 * residual * current.n

    result = []
    for d in DESKS:
        values = tuple(score(d, j) for j in range(N_OPTIONS))
        winner = values.index(max(values))
        if inherited is not None and values[inherited[d]] == values[winner]:
            winner = inherited[d]
        result.append(winner)
    return tuple(result)


@dataclass(frozen=True)
class Fit:
    books: Books
    trials: tuple[Trial, ...]

    @cached_property
    def table(self) -> Evidence:
        return Evidence.reduce(self.trials)

    def release(
        self, origin: Method | None = None, *, rule: str = "D", history: Evidence | None = None
    ) -> Method:
        weights = select(self.table, origin.weights if origin else None, rule=rule, history=history)
        return Method(self.books, weights)


def fit(start: Books, feedback: Sequence[Feedback]) -> Fit:
    """Score every candidate without training on its own verified event."""
    if len(start) != len(DESKS) or len({e.signal.uid for e in feedback}) != len(feedback):
        raise ValueError("Invalid source or duplicated feedback")
    by_desk: dict[int, dict[int, list[Feedback]]] = defaultdict(lambda: defaultdict(list))
    for e in feedback:
        by_desk[e.signal.desk][e.signal.wave].append(e)
    if set(by_desk) != set(DESKS):
        raise ValueError("Incomplete desk set")
    waves = sorted(by_desk[0])
    books = []
    traces: list[Trial] = []
    for d in DESKS:
        groups = by_desk[d]
        if sorted(groups) != waves or any(
            tuple(sorted(e.truth for e in v)) != CLASSES for v in groups.values()
        ):
            raise ValueError("Missing or unbalanced feedback")
        for w in waves:
            outside = (e for i in waves if i != w for e in groups[i])
            book = start[d].learn(outside)
            traces.extend(Trial.review(book, e) for e in groups[w])
        books.append(start[d].learn(e for w in waves for e in groups[w]))
    return Fit(tuple(books), tuple(traces))
