from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEPTH = 6
N_WORDS = (2 << DEPTH) - 1
CHECKPOINTS = (127, 191, 254, 318, 381)
SIGMA = 0.85
VAR = SIGMA**2
HORIZONS = (9, 10, 11)
Edges = tuple[tuple[int, int], ...]


def word(index: int) -> str:
    return bin(index + 1)[3:].translate(str.maketrans("01", "AB"))


def encoded(keys: str) -> int:
    v = 0
    for key in keys:
        v = 2 * v + 1 + "AB".index(key)
    return v


def paths(edges: Edges, depth: int) -> np.ndarray:
    table = np.asarray(edges, dtype=np.int32)
    states = np.zeros((2 << depth) - 1, dtype=np.int32)
    for length in range(depth):
        low = (1 << length) - 1
        mid = (2 << length) - 1
        high = (4 << length) - 1
        states[mid:high] = table[states[low:mid]].ravel()
    return states


@dataclass(frozen=True)
class Machine:
    edges: Edges
    levels: tuple[float, ...]

    def __post_init__(self):
        if not self.edges or len(self.edges) != len(self.levels):
            raise ValueError("one output per state")
        if (
            any(
                len(row) != 2 or any(not 0 <= j < len(self.edges) for j in row)
                for row in self.edges
            )
            or not np.isfinite(self.levels).all()
        ):
            raise ValueError("invalid machine")

    def output(self, keys: str) -> float:
        state = 0
        for key in keys:
            state = self.edges[state]["AB".index(key)]
        return self.levels[state]

    def values(self, depth: int) -> np.ndarray:
        return np.asarray(self.levels)[paths(self.edges, depth)]


@dataclass(frozen=True)
class Read:
    index: int
    y: float

    def __post_init__(self):
        if not 0 <= self.index < N_WORDS or not np.isfinite(self.y):
            raise ValueError("invalid probe")
