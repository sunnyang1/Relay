import json
from collections import Counter
from itertools import product

from catalog import canonical
from domain import DEPTH, Machine
from induce import ideal
from world import minimal, mismatch


def exhaust():
    summary = []
    for k in range(1, 5):
        totals = Counter()
        for graph in canonical(k):
            totals["graphs"] += 1
            for levels in product((-1.0, 1.0), repeat=k):
                true = Machine(graph, levels)
                if not minimal(true):
                    continue
                totals["minimal"] += 1
                observations = (true.values(DEPTH) > 0).astype("u1").tobytes()
                result = ideal(observations)
                if (
                    result is None
                    or len(result.edges) != k
                    or mismatch(true, result) is not None
                ):
                    raise AssertionError((true, result))
                totals["recovered"] += 1
        summary.append({"states": k, **totals})
    return summary


if __name__ == "__main__":
    print(json.dumps(exhaust(), indent=2))
