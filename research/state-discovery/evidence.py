from __future__ import annotations

from dataclasses import dataclass
from math import lgamma, log

import numpy as np

from domain import DEPTH, HORIZONS, N_WORDS, VAR, Edges, Machine, Read, paths

Log = tuple[Read, ...]
SINGLE: Edges = ((0, 0),)


@dataclass(frozen=True)
class Evidence:
    count: np.ndarray
    total: np.ndarray

    @classmethod
    def from_log(cls, observations: Log) -> Evidence:
        idx = np.fromiter((e.index for e in observations), dtype=int)
        y = np.fromiter((e.y for e in observations), dtype=float)
        return cls(
            np.bincount(idx, minlength=N_WORDS), np.bincount(idx, y, minlength=N_WORDS)
        )

    def z(self) -> np.ndarray:
        return self.total / np.sqrt(VAR * (VAR + self.count))

    def pooled(self, states: np.ndarray, k: int) -> Evidence:
        return Evidence(
            np.bincount(states, self.count, minlength=k),
            np.bincount(states, self.total, minlength=k),
        )

    def means(self):
        return self.total / (VAR + self.count)

    def log_factor(self):
        return 0.5 * (self.total * self.means() / VAR - np.log1p(self.count / VAR))


def ask(observations: Log) -> int:
    return int(np.argmin(np.abs(Evidence.from_log(observations).z())))


def log_prior(k: int) -> float:
    return lgamma(k) - k * log(2) - 2 * k * log(k)


def estimate(edges: Edges, data: Evidence) -> tuple[float, Machine]:
    pooled = data.pooled(paths(edges, DEPTH), len(edges))
    score = log_prior(len(edges)) + pooled.log_factor().sum()
    return float(score), Machine(edges, tuple(pooled.means().tolist()))


def suffix_average(data: Evidence) -> np.ndarray:
    local = data.log_factor()
    stop = []
    for d in range(DEPTH, -1, -1):
        sl = slice((1 << d) - 1, (2 << d) - 1)
        if d == DEPTH:
            sub = Evidence(data.count[sl], data.total[sl])
            log_z = local[sl]
            weight = np.ones_like(log_z)
        else:
            sub = Evidence(
                data.count[sl] + sub.count.reshape(2, -1).sum(axis=0),
                data.total[sl] + sub.total.reshape(2, -1).sum(axis=0),
            )
            merged = sub.log_factor()
            split = local[sl] + log_z.reshape(2, -1).sum(axis=0)
            norm = np.logaddexp(merged, split)
            weight = np.exp(merged - norm)
            log_z = norm - log(2)
        stop.append((weight, sub.means()))
    values = data.means().copy()
    long = np.zeros(1 << DEPTH)
    for d in range(DEPTH, -1, -1):
        w, mu = stop[DEPTH - d]
        for depth in range(d, DEPTH + 1):
            sl = slice((1 << depth) - 1, (2 << depth) - 1)
            block = values[sl].reshape(-1, 1 << d)
            block[:] = w * mu + (1 - w) * block
        view = long.reshape(-1, 1 << d)
        view[:] = w * mu + (1 - w) * view
    return np.concatenate(
        [
            values,
            *(
                np.tile(long, 1 << (d - DEPTH))
                for d in range(DEPTH + 1, max(HORIZONS) + 1)
            ),
        ]
    )
