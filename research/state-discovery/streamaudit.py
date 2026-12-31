from functools import lru_cache
from math import log

import numpy as np

from audit import check, compare_graphs, output, same, separating_string, trans


def cutoffs():
    counts = np.full((60, 60), 61, dtype=np.int16)
    for begin in range(60):
        for end in range(begin, 60):
            n = end - begin + 1
            bound = 15000 * (begin + 1) * (begin + 2) * 10**n
            counts[begin, end] = next((w for w in range(n + 1) if 19**w >= bound), 61)
    return counts


MINIMUM = cutoffs()


@lru_cache(maxsize=2048)
def exact_alarm(hex_bits, length):
    raw = np.unpackbits(np.frombuffer(bytes.fromhex(hex_bits), dtype="u1"))
    check(
        len(raw) == (length + 7) // 8 * 8 and not raw[length:].any(),
        "comparison padding",
    )
    matrix = np.zeros(4500, dtype=np.int16)
    matrix[:length] = raw[:length]
    c = np.zeros((61, 75), dtype=np.int16)
    c[1:] = matrix.reshape(60, 75).cumsum(axis=0)
    wins = c[None, 1:, :] - c[:-1, None, :]
    visits = (
        np.arange(1, 61, dtype=np.int16)[None, :]
        - np.arange(60, dtype=np.int16)[:, None]
    )
    total = np.maximum(wins, visits[:, :, None] - wins)
    hit = (total >= MINIMUM[:, :, None]).any(axis=0)
    occurred = np.flatnonzero(hit.ravel()[:length])
    return int(occurred[0] + 1) if len(occurred) else None


def check_sensor(data, menu, old):
    n = data["alarm"] or 4500
    check(exact_alarm(data["comparisons"], n) == data["alarm"], "first passage")
    check(
        all(
            a != b and max(len(a), len(b)) <= 7 and trans(old, 0, a) == trans(old, 0, b)
            for a, b in menu
        ),
        "bad equivalence",
    )
    return n


def manual_menu(old):
    words = [bin(i + 1)[3:].replace("0", "A").replace("1", "B") for i in range(15)]
    shortest = {}
    for w in words:
        shortest.setdefault(trans(old, 0, w), w)
    pairs = []
    for x in shortest.values():
        for a in "AB":
            y = shortest[trans(old, 0, x + a)]
            if y != x + a:
                pairs.extend((x + a + z, y + z) for z in words)
    check(len(pairs) == 75, "menu size")
    return pairs


def audit(rows):
    totals = {"streams": 0, "timings": 0, "alarms": 0, "revisions": 0, "reads": 0}
    for i, r in enumerate(rows):
        check(r["id"] == i and 225 <= r["before"] < 1125, "case")
        old = r["old"]
        menu = manual_menu(old)
        others = r["random_pair_list"]
        check(len(others) == len(set(map(tuple, others))) == 75, "random menu")
        for name in ("stable", "noise", "gain", "split", "jump"):
            s = r[name]
            truth, model = s["truth"], s["model"]
            totals["streams"] += 1
            totals["timings"] += 1
            n = check_sensor(s, menu, old)
            alternatives = sum(output(truth, a) != output(truth, b) for a, b in menu)
            check(alternatives == s["contrasts"], "contrasts")
            check((alternatives > 0) == (name in ("jump", "split")), "coverage")
            if "random" in s:
                check_sensor(s["random"], others, old)
                check(
                    sum(output(truth, a) != output(truth, b) for a, b in others)
                    == s["random"]["contrasts"],
                    "random contrasts",
                )
                totals["timings"] += 1
            logs = s["reads"]
            check(bool(logs) == bool(s["alarm"]), "unprompted queries")
            totals["alarms"] += int(s["alarm"] is not None)
            used = sum(map(len, logs.values()))
            check(used <= 1800, "budget")
            totals["reads"] += used
            revised = s["action"] == "revised"
            if revised:
                totals["revisions"] += 1
                left, right = menu[(n - 1) % 75]
                check(
                    left in logs
                    and right in logs
                    and output(model, left) != output(model, right),
                    "witness",
                )
                check(len(model["edges"]) <= 5, "size")
            else:
                check(model == old, "fallback")
            for p, observations in logs.items():
                check(len(p) <= 8 and len(observations) <= 40, "measurement")
                values = np.cumsum(observations) * 2 / (0.85**2)
                check(np.all(abs(values[:-1]) < log(51100)), "late stop")
                if revised:
                    check(
                        len(values) > 0
                        and abs(values[-1]) >= log(51100)
                        and output(model, p) * values[-1] > 0,
                        "wrong cached answer",
                    )
            wrong = separating_string(truth, model)
            check(
                wrong == s["wrong"]
                and s["exact"]
                == (wrong is None and len(truth["levels"]) == len(model["levels"])),
                "all lengths",
            )
            loss, cost = compare_graphs(truth, model)
            same(s["mse"], loss)
            same(s["regret"], cost)
            same(s["old_regret"], compare_graphs(truth, old)[1])
    return totals
