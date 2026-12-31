from __future__ import annotations

from functools import cache
from itertools import product

import numpy as np

from domain import HORIZONS, N_WORDS, Machine
from evidence import Evidence, log_prior


def canonical(n):
    for entries in product(range(n), repeat=2 * n):
        known = 1
        for i, q in enumerate(entries):
            if i >= 2 * known or q > known:
                break
            known += q == known
        else:
            if known == n:
                yield tuple(zip(entries[::2], entries[1::2]))


class Library:
    def __init__(self, cap: int):
        self.topologies = tuple(g for k in range(1, cap + 1) for g in canonical(k))
        self.prior = np.asarray([log_prior(len(g)) for g in self.topologies])
        self.offset = np.cumsum([0] + [len(g) for g in self.topologies])
        edges = np.asarray(
            [
                (a + start, b + start)
                for g, start in zip(self.topologies, self.offset)
                for a, b in g
            ],
            dtype=np.int32,
        )
        self.routing = np.empty(
            (len(self.topologies), (2 << max(HORIZONS)) - 1), dtype=np.int32
        )
        self.routing[:, 0] = self.offset[:-1]
        for i in range(self.routing.shape[1] // 2):
            self.routing[:, 2 * i + 1 : 2 * i + 3] = edges[self.routing[:, i]]
        self.pool = self.routing[:, :N_WORDS].copy().ravel()

    def posterior(self, data: Evidence) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.topologies)
        pooled = Evidence(
            np.bincount(self.pool, np.tile(data.count, n), minlength=self.offset[-1]),
            np.bincount(self.pool, np.tile(data.total, n), minlength=self.offset[-1]),
        )
        scores = np.add.reduceat(pooled.log_factor(), self.offset[:-1]) + self.prior
        return scores, pooled.means()

    def best(self, scores: np.ndarray, levels: np.ndarray) -> Machine:
        j = int(np.argmax(scores))
        values = levels[self.offset[j] : self.offset[j + 1]]
        return Machine(self.topologies[j], tuple(values.tolist()))

    def average(self, scores: np.ndarray, levels: np.ndarray) -> np.ndarray:
        masses = np.exp(scores - scores.max())
        weighted = levels * np.repeat(masses / masses.sum(), np.diff(self.offset))
        prediction = np.zeros(self.routing.shape[1])
        for i in range(0, len(scores), 64):
            if np.any(masses[i : i + 64]):
                prediction += weighted[self.routing[i : i + 64]].sum(axis=0)
        return prediction


@cache
def library() -> Library:
    return Library(4)
