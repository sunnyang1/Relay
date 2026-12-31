from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from domain import CHECKPOINTS, DEPTH, HORIZONS, N_WORDS, SIGMA, Machine, Read, word

GROUPS = {"n2": 64, "n3": 64, "n4": 64, "flat": 96, "drift": 96, "n5": 32, "n6": 32}
ROOTS = {"pilot": 117, "primary": 730241, "replica": 902713}


def minimal(machine: Machine) -> bool:
    reach = {0}
    for _ in machine.edges:
        reach |= {v for q in reach for v in machine.edges[q]}
    if len(reach) != len(machine.edges):
        return False
    colors = [int(y > 0) for y in machine.levels]
    for _ in machine.edges:
        codes = [
            (colors[q], colors[a], colors[b]) for q, (a, b) in enumerate(machine.edges)
        ]
        unique = dict.fromkeys(codes)
        if len(unique) == len(colors):
            return True
        if len(unique) == len(set(colors)):
            return False
        index = {c: i for i, c in enumerate(unique)}
        colors = [index[v] for v in codes]
    return False


def draw(n: int, rng: np.random.Generator) -> Machine:
    while True:
        edges = tuple(map(tuple, rng.integers(n, size=(n, 2)).tolist()))
        levels = tuple(rng.choice([-1.0, 1.0], size=n).tolist())
        device = Machine(edges, levels)
        if minimal(device):
            return device


def mismatch(a: Machine, b: Machine) -> str | None:
    queue = deque([(0, 0, "")])
    seen = {(0, 0)}
    while queue:
        x, y, keys = queue.popleft()
        if (a.levels[x] > 0) != (b.levels[y] > 0):
            return keys
        for i, letter in enumerate("AB"):
            pair = a.edges[x][i], b.edges[y][i]
            if pair not in seen:
                seen.add(pair)
                queue.append((*pair, keys + letter))
    return None


@dataclass(frozen=True)
class Trial:
    truth: Machine
    noise: np.ndarray
    order: np.ndarray
    drifting: bool

    @classmethod
    def sample(cls, root: int, group: str, number: int) -> Trial:
        seed = np.random.SeedSequence((root, tuple(GROUPS).index(group), number))
        device_rng, noise_rng, policy_rng = map(np.random.default_rng, seed.spawn(3))
        n = int(group[1]) if group.startswith("n") else 1
        device = draw(n, device_rng)
        noise = noise_rng.standard_normal((N_WORDS, CHECKPOINTS[-1]))
        order = np.stack([policy_rng.permutation(N_WORDS) for _ in range(3)])
        return cls(device, noise, order, group == "drift")

    def collect(self, choose=None) -> tuple[Read, ...]:
        means = self.truth.values(DEPTH)
        seen = np.zeros(N_WORDS, dtype=int)
        log = []
        for t, scheduled in enumerate(self.order.ravel()):
            idx = (
                int(scheduled) if t < N_WORDS or choose is None else choose(tuple(log))
            )
            if not isinstance(idx, int) or not 0 <= idx < N_WORDS:
                raise ValueError("probe outside menu")
            sd = (0.55 if t < N_WORDS else 1.30) if self.drifting else SIGMA
            y = means[idx] + sd * self.noise[idx, seen[idx]]
            seen[idx] += 1
            log.append(Read(idx, float(y)))
        return tuple(log)


def score(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    if truth.shape != prediction.shape or truth.shape != ((2 << max(HORIZONS)) - 1,):
        raise ValueError("one prediction per intervention")
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite forecast")
    measured = []
    for d in HORIZONS:
        portion = slice((1 << d) - 1, (2 << d) - 1)
        y = truth[portion].reshape(-1, 4)
        p = prediction[portion].reshape(-1, 4)
        chosen = p >= p.max(axis=1, keepdims=True) - 1e-12
        earned = (y * chosen).sum(axis=1) / chosen.sum(axis=1)
        measured.append((np.mean((p - y) ** 2), np.mean(y.max(axis=1) - earned)))
    mse, regret = np.mean(measured, axis=0)
    return {"mse": float(mse), "regret": float(regret)}


def conflict(truth: np.ndarray) -> tuple[str, str] | None:
    for depth in HORIZONS:
        seen = {}
        for index in range((1 << (depth - 2)) - 1, (2 << (depth - 2)) - 1):
            prefix = word(index)
            labels = truth[4 * index + 3 : 4 * index + 7]
            good = frozenset(np.flatnonzero(labels == labels.max()))
            key = prefix[-DEPTH:], truth[index]
            bucket = seen.setdefault(key, {})
            for choices, prior in bucket.items():
                if choices.isdisjoint(good):
                    return prior, prefix
            bucket[good] = prefix
    return None
