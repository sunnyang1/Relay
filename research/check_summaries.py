"""Cross-check the public research tables with Python's standard library."""

import csv
from math import isclose
from pathlib import Path
from statistics import mean


def records(name, count):
    with (Path(__file__).parent / "evidence" / name).open(
        encoding="utf-8", newline=""
    ) as source:
        rows = list(csv.DictReader(source))
    if len(rows) != count:
        raise ValueError(f"{name}: expected {count} rows, found {len(rows)}")
    return rows


def check(actual, expected):
    if not isclose(actual, expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"expected {expected}, found {actual}")


def references():
    costs = {}
    for row in records("reference-costs.csv", 4):
        billed = float(row["cost"]) + int(row["fixed_milli"]) / 1000 / 256
        check(billed, float(row["billed"]))
        costs[row["arm"]] = billed
    gains = []
    for index, row in enumerate(records("reference-chains.csv", 96)):
        check(int(row["chain"]), index)
        delta = (float(row["saturate"]) + float(row["diverse"])) / 2
        check(delta, float(row["delta"]))
        gains.append(delta)
    check(mean(gains), costs["none"] - costs["all"])
    check(mean(gains), 0.008338317871093757)
    check(sum(gain > 0 for gain in gains), 69)
    penalty = costs["mispaired"] - costs["none"]
    check(penalty, 0.03769195556640623)
    print(f"Matched gain {mean(gains):.5f} | mismatched penalty {penalty:.5f}")


def diagnosis():
    methods = {row["method"]: row for row in records("diagnosis.csv", 7)}
    active = methods["reach"]
    fixed = methods["fixed_reach"]
    check(float(fixed["role_forced"]), 0.5)
    check(float(active["probe_changed_route"]) * 64, 8)
    forced = float(active["role_forced"])
    unresolved = 1 - float(active["role_correct"]) - float(active["role_wrong"])
    check(forced, 0.8642578125)
    check(unresolved, 0.3955078125)
    print(f"Forced accuracy {forced:.1%} | unresolved when allowed {unresolved:.1%}")


def accumulation():
    scores = {
        (r["path"], r["method"]): float(r["mse"])
        for r in records("handover-scores.csv", 22)
    }
    tests = {r["key"]: r for r in records("handover-tests.csv", 64)}
    for path in ("contrast", "uncertain"):
        for method in ("once", "repeated", "same", "eight"):
            row = tests[f"{path}.pool_vs_{method}"]
            difference = scores[path, method] - scores[path, "pooled"]
            check(difference, float(row["estimate"]))
            check(int(row["chains"]), 64)
            if method in ("same", "eight"):
                if not float(row["lower"]) <= 0 <= float(row["upper"]):
                    raise ValueError(f"interval excludes zero for {row['key']}")
                print(f"{path} | 16 environments vs {method}: {difference:.6f}")


def sharing():
    rows = records("sharing.csv", 10)
    local = next(row for row in rows if row["method"] == "local")
    aligned = next(row for row in rows if row["method"] == "aligned")
    for row in rows:
        check(int(row["n"]), 96)
        check(
            float(row["tail_mse"]) - float(aligned["tail_mse"]),
            float(row["aligned_gain"]),
        )
    check(min(float(row["all_mse"]) for row in rows), float(local["all_mse"]))
    check(round(float(local["all_mse"]), 6), 0.687055)
    check(round(float(aligned["all_mse"]), 6), 0.687620)
    if not float(aligned["tail_mse"]) < float(local["tail_mse"]):
        raise ValueError("expected the local and aligned methods to reverse rank")
    print("Lower error | full window: local | 128 after split: aligned vs local")


def teaching():
    data = records("teaching.csv", 8)
    for model, target in (("qwen", 26), ("pythia", 0)):
        for arm, expected in (("ordered", 0), ("varied", target)):
            rows = [r for r in data if r["base"] == model and r["arm"] == arm]
            check(len({r["seed"] for r in rows}), 2)
            check(sum(16 * float(r["assisted_all_both"]) for r in rows), expected)
            if arm == "varied":
                check(sum(64 * float(r["plain_exact"]) for r in rows), 0)
        print(f"{model} | varied order: {target}/32 assisted, 0/128 unassisted")


if __name__ == "__main__":
    references()
    diagnosis()
    accumulation()
    sharing()
    teaching()
