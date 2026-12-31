import csv
import gzip
import hashlib
import json
from collections import Counter, deque
from math import isclose, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "evidence"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def same(a, b):
    check(isclose(a, b, abs_tol=1e-10, rel_tol=1e-10), (a, b))


def trans(machine, start, keys):
    s = start
    for key in keys:
        s = machine["edges"][s][key == "B"]
    return s


def output(machine, keys):
    return machine["levels"][trans(machine, 0, keys)]


def compare_graphs(truth, model):
    pairs = Counter({(0, 0): 1})
    cost = loss = 0.0
    actions = ("AA", "AB", "BA", "BB")
    for depth in range(10):
        if depth >= 7:
            for (s, t), weight in pairs.items():
                means = [truth["levels"][trans(truth, s, k)] for k in actions]
                pred = [model["levels"][trans(model, t, k)] for k in actions]
                reward = [a for a, b in zip(means, pred) if b >= max(pred) - 1e-12]
                prob = weight / (3 * 2**depth)
                cost += prob * (max(means) - sum(reward) / len(reward))
                loss += prob * sum((a - b) ** 2 for a, b in zip(means, pred)) / 4
        next_pairs = Counter()
        for (s, t), weight in pairs.items():
            for i in (0, 1):
                next_pairs[truth["edges"][s][i], model["edges"][t][i]] += weight
        pairs = next_pairs
    return loss, cost


def separating_string(truth, model):
    waiting = deque([""])
    tested = set()
    while waiting:
        x = waiting.popleft()
        key = trans(truth, 0, x), trans(model, 0, x)
        if key in tested:
            continue
        tested.add(key)
        if (output(truth, x) > 0) != (output(model, x) > 0):
            return x
        waiting.extend([x + "A", x + "B"])
    return None


def options(machine, prefix):
    moves = ("AA", "AB", "BA", "BB")
    vals = [output(machine, prefix + s) for s in moves]
    return {m for m, v in zip(moves, vals) if v >= max(vals) - 1e-12}


def check_row(row):
    active = row["active"]
    uniform = row["balanced"]
    check(
        len(active) == len(uniform) == 381 and active[:127] == uniform[:127], "budget"
    )
    for offset in range(0, 381, 127):
        check(
            sorted(r[0] for r in uniform[offset : offset + 127]) == list(range(127)),
            "menu",
        )
    word = [bin(i + 1)[3:].replace("0", "A").replace("1", "B") for i in range(127)]
    mean = [0.0] * 127
    var = [1.0] * 127
    noise = 0.85**2
    stats = Counter()
    for t, (idx, y) in enumerate(active):
        if t >= 127:
            z = [abs(a) / sqrt(b) for a, b in zip(mean, var)]
            same(z[idx], min(z))
        gain = var[idx] / (var[idx] + noise)
        mean[idx] += gain * (y - mean[idx])
        var[idx] *= 1 - gain
    for key, snap in row["snapshots"].items():
        model = snap["explanation"]
        truth = row["device"]
        target = snap["metrics"]["grown"]
        wrong = separating_string(truth, model)
        n = len(model["levels"])
        check(wrong == target["wrong"], "wrong witness")
        check(
            target["exact"] == (wrong is None and len(truth["levels"]) == n), "recovery"
        )
        check(
            [trans(model, 0, s) for s in model["representatives"]] == list(range(n)),
            "access",
        )
        check(len(model["witnesses"]) == n * (n - 1) // 2, "missing pair")
        pairs = set()
        for x in model["witnesses"]:
            a, b = x["left"], x["right"]
            pairs.add((a, b))
            check(
                output(model, a + x["suffix"]) * output(model, b + x["suffix"]) < 0,
                "sign",
            )
        check(len(pairs) == n * (n - 1) // 2, "duplicate pair")
        state_mean = [0.0] * n
        state_var = [1.0] * n
        for idx, y in active[: int(key)]:
            j = trans(model, 0, word[idx])
            gain = state_var[j] / (state_var[j] + noise)
            state_mean[j] += gain * (y - state_mean[j])
            state_var[j] *= 1 - gain
        for expected, reported in zip(state_mean, model["levels"]):
            same(expected, reported)
        mse, regret = compare_graphs(truth, model)
        same(mse, target["mse"])
        same(regret, target["regret"])
        stats["snapshots"] += 1
        stats["witnesses"] += len(pairs)
        if key == "381" and row["group"] in ("n2", "n3", "n4"):
            stats["exact_main"] += target["exact"]
            if row["conflict"]:
                a, b = row["conflict"]
                check(a[-6:] == b[-6:] and output(truth, a) == output(truth, b), "pair")
                check(not (options(truth, a) & options(truth, b)), "incompatible")
                stats["hard_pairs"] += 1
                stats["both_right"] += all(
                    options(model, x) <= options(truth, x) for x in (a, b)
                )
    return stats


def verify(stage):
    raw = OUT / (stage + ".jsonl.gz")
    summary = json.loads((OUT / (stage + ".json")).read_text(encoding="utf8"))
    check(
        hashlib.sha256(raw.read_bytes()).hexdigest() == summary["input_sha256"],
        "source hash",
    )
    stats = Counter()
    counts = Counter()
    with (
        gzip.open(raw, "rt", encoding="utf8") as source,
        (OUT / (stage + ".csv")).open(encoding="utf8") as table,
    ):
        rows = csv.DictReader(table)
        for line in source:
            record = json.loads(line)
            stats.update(check_row(record))
            counts[record["group"]] += 1
            for k, block in record["snapshots"].items():
                for name, entry in block["metrics"].items():
                    row = next(rows)
                    check(
                        (row["group"], int(row["id"]), row["step"], row["method"])
                        == (record["group"], record["id"], k, name),
                        "CSV order",
                    )
                    for field in ("mse", "regret"):
                        same(entry[field], float(row[field]))
                    check(row["exact"] == str(entry.get("exact", "")), "CSV exact")
                    check(row["states"] == str(entry.get("states", "")), "CSV size")
                    bad = entry.get("wrong")
                    check(
                        row["counterexample"] == ("empty" if bad == "" else bad or ""),
                        "CSV witness",
                    )
                    stats["csv_lines"] += 1
        check(next(rows, None) is None, "extra rows")
    check(
        counts
        == {"n2": 64, "n3": 64, "n4": 64, "n5": 32, "n6": 32, "flat": 96, "drift": 96},
        "counts",
    )
    return dict(stats)


if __name__ == "__main__":
    for filename, digest in json.loads(
        (OUT / "protocol.json").read_text(encoding="utf8")
    ).items():
        check(
            hashlib.sha256((HERE / filename).read_bytes()).hexdigest() == digest,
            filename,
        )
    print(json.dumps({s: verify(s) for s in ["primary", "replica"]}, indent=2))
