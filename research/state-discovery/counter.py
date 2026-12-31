from collections import deque
from dataclasses import dataclass
from itertools import product

import numpy as np

from domain import Machine


@dataclass(frozen=True)
class Repeat:
    start: str
    loop: str
    end: str

    def keys(self, count):
        return self.start + self.loop * count + self.end


@dataclass(frozen=True)
class CounterRule:
    base: Machine
    weights: tuple[tuple[int, int], ...]
    limit: int

    def accepts(self, keys: str) -> bool:
        state = total = 0
        for key in keys:
            j = key == "B"
            total += self.weights[state][j]
            state = self.base.edges[state][j]
        return self.base.levels[state] > 0 and total <= self.limit


def shortest(base, start, targets):
    q = deque([(start, "")])
    reached = {start}
    while q:
        s, p = q.popleft()
        if s in targets:
            return p
        for key, t in zip("AB", base.edges[s]):
            if t not in reached:
                reached.add(t)
                q.append((t, p + key))
    return None


def cycles(base, start):
    pending = [(start, "", {start})]
    while pending:
        s, p, seen = pending.pop()
        for key, t in zip("AB", base.edges[s]):
            if t == start:
                yield p + key
            elif t not in seen:
                pending.append((t, p + key, seen | {t}))


def interventions(base):
    final = {i for i, x in enumerate(base.levels) if x > 0}
    probes = []
    productive = set()
    for q in range(len(base.edges)):
        start = shortest(base, 0, {q})
        end = shortest(base, q, final)
        if start is not None and end is not None:
            productive.add(q)
            probes.extend(Repeat(start, loop, end) for loop in cycles(base, q))
    edges = [
        (q, a)
        for q in sorted(productive)
        for a, t in enumerate(base.edges[q])
        if t in productive
    ]
    return probes, edges


def visits(base, edges, keys):
    q = 0
    counts = {}
    for key in keys:
        a = int(key == "B")
        counts[(q, a)] = counts.get((q, a), 0) + 1
        q = base.edges[q][a]
    return np.array([counts.get(e, 0) for e in edges], dtype=np.int64)


def infer(base, read):
    probes, edges = interventions(base)
    if len(edges) > 16:
        raise ValueError("edge search exceeds this experiment")
    patterns = np.array(list(product((0, 1), repeat=len(edges))), dtype=np.int64)
    lower = np.zeros(len(patterns), dtype=np.int64)
    upper = np.full(len(patterns), np.iinfo(np.int64).max, dtype=np.int64)
    history = []
    cache = {}
    for probe in probes:
        fixed = visits(base, edges, probe.keys(0))
        unit = visits(base, edges, probe.keys(1)) - fixed

        def observe(n, probe=probe, fixed=fixed, unit=unit):
            keys = probe.keys(n)
            if keys in cache:
                return cache[keys]
            answer = read(keys)
            cache[keys] = answer
            history.append([probe.start, probe.loop, probe.end, n, answer])
            values = patterns @ (fixed + n * unit)
            if answer:
                np.maximum(lower, values, out=lower)
            else:
                np.minimum(upper, values - 1, out=upper)
            return answer

        if not observe(0):
            continue
        lo, hi = 0, 1
        while hi <= 262144 and observe(hi):
            lo, hi = hi, hi * 2
        if hi <= 262144:
            while hi - lo > 1:
                mid = (hi + lo) // 2
                if observe(mid):
                    lo = mid
                else:
                    hi = mid
    valid = np.flatnonzero(lower <= upper)
    stats = {
        "histories": history,
        "tested_masks": len(patterns),
        "feasible_masks": len(valid),
    }
    if len(valid) != 1 or lower[valid[0]] != upper[valid[0]]:
        return None, stats
    selected = int(valid[0])
    table = [[0, 0] for _ in base.edges]
    for (state, a), v in zip(edges, patterns[selected]):
        table[state][a] = int(v)
    return CounterRule(base, tuple(map(tuple, table)), int(lower[selected])), stats
