from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math

import numpy as np

from domain import CHECKPOINTS, word
from study import OUT, cases, frozen, lines
from world import GROUPS, ROOTS

BASELINES = ("single", "immediate", "suffix")
METHODS = (*BASELINES, "grown", "balanced", "fixed", "average")
PRIMARY = ("n2", "n3", "n4")
OUTSIDE = ("n5", "n6")
REPS = 20000


def wilson(hits, n):
    z = 1.959963984540054
    center = (hits + z * z / 2) / (n + z * z)
    half = z * math.sqrt(hits * (n - hits) / n + z * z / 4) / (n + z * z)
    return {
        "hits": hits,
        "n": n,
        "fraction": hits / n,
        "low": max(center - half, 0),
        "high": min(center + half, 1),
    }


def read_data(stage):
    path = OUT / f"{stage}.jsonl.gz"
    data = list(lines(path))
    if [(stage, r["group"], r["id"]) for r in data] != cases(stage):
        raise ValueError("wrong cohort, ordering or duplicates")
    return data


def vectors(data, method, metric, when):
    steps = CHECKPOINTS if when == "mean5" else [when]
    return np.array(
        [
            np.mean([r["snapshots"][str(t)]["metrics"][method][metric] for t in steps])
            for r in data
        ]
    )


def select(raw, groups):
    return [r for r in raw if r["group"] in groups]


def compare(raw, groups, seed):
    rows = select(raw, groups)
    sizes = [len(select(raw, [g])) for g in groups]
    if len(set(sizes)) != 1:
        raise ValueError("expected balanced strata")
    rng = np.random.default_rng(seed)
    size = sizes[0]
    idx = np.hstack(
        [
            rng.integers(size, size=(REPS, size), dtype=np.int32) + size * i
            for i in range(len(groups))
        ]
    )
    contrasts = []
    for when in ("mean5", CHECKPOINTS[-1]):
        for metric in ("mse", "regret"):
            a = vectors(rows, "grown", metric, when)
            for opponent in METHODS:
                if opponent == "grown" or (opponent == "average" and when == "mean5"):
                    continue
                baseline = vectors(rows, opponent, metric, when)
                delta = baseline - a
                boot = delta[idx].mean(axis=1)
                low, high = np.quantile(boot, [0.025, 0.975])
                main = opponent in BASELINES and groups == PRIMARY
                lower = float(np.quantile(boot, 0.05 / 12)) if main else None
                contrasts.append(
                    {
                        "when": str(when),
                        "metric": metric,
                        "opponent": opponent,
                        "grown": float(a.mean()),
                        "reference": float(baseline.mean()),
                        "gain": float(delta.mean()),
                        "ci95": [float(low), float(high)],
                        "wins": int((delta > 1e-12).sum()),
                        "losses": int((delta < -1e-12).sum()),
                        "n": len(rows),
                        "primary_lower": lower,
                        "pass": None if lower is None else lower > 0.01,
                    }
                )
    return contrasts


def describe(rows):
    sched = {}
    for step in CHECKPOINTS:
        block = [r["snapshots"][str(step)] for r in rows]
        means = {}
        for name in block[0]["metrics"]:
            metrics = [r["metrics"][name] for r in block]
            stats = {
                m: float(np.mean([x[m] for x in metrics])) for m in ("mse", "regret")
            }
            if "exact" in metrics[0]:
                stats["exact"] = wilson(sum(x["exact"] for x in metrics), len(rows))
                stats["multiple"] = wilson(
                    sum(x["states"] > 1 for x in metrics), len(rows)
                )
            means[name] = stats
        sched[str(step)] = means
    anytime = sum(
        any(s["metrics"]["grown"]["states"] > 1 for s in r["snapshots"].values())
        for r in rows
    )
    final = [r["snapshots"][str(CHECKPOINTS[-1])]["explanation"] for r in rows]
    cost = {
        k: float(np.mean([sum(len(word(i)) for i, _ in r[k]) for r in rows]))
        for k in ("active", "balanced")
    }
    return {
        "n": len(rows),
        "steps": sched,
        "ever_split": wilson(anytime, len(rows)),
        "mean_keys": cost,
        "matched_pairs_available": sum(r["conflict"] is not None for r in rows),
        "mean_tested_graphs": float(np.mean([r["tested"] for r in final])),
        "one_sign_corrected": sum(x["flip"] is not None for x in final),
    }


def summarize(stage, data):
    summary = {g: describe(select(data, [g])) for g in GROUPS}
    for name, groups in [("main", PRIMARY), ("external", OUTSIDE)]:
        summary[name] = describe(select(data, groups))
    primary = compare(data, PRIMARY, [ROOTS[stage], 781])
    external = compare(data, OUTSIDE, [ROOTS[stage], 782])
    gates = [c for c in primary if c["pass"] is not None]
    if len(gates) != 12:
        raise ValueError("expected 12 primary contrasts")
    final = str(CHECKPOINTS[-1])
    restored = summary["main"]["steps"][final]["grown"]["exact"]
    passed = {
        "paired": all(c["pass"] for c in gates),
        "recovery": restored["low"] > 0.50,
    }
    for group in ("flat", "drift"):
        passed[group] = (
            summary[group]["steps"][final]["grown"]["multiple"]["high"] < 0.08
        )
    return {
        "stage": stage,
        "checks": passed,
        "min_primary_lower": min(c["primary_lower"] for c in gates),
        "primary": primary,
        "external": external,
        "summary": summary,
    }


def output(stage, verify=False):
    if stage != "pilot":
        frozen()
    data = read_data(stage)
    report = summarize(stage, data)
    report["input_sha256"] = hashlib.sha256(
        (OUT / (stage + ".jsonl.gz")).read_bytes()
    ).hexdigest()
    path = OUT / (stage + ".json")
    if verify:
        if json.loads(path.read_text(encoding="utf8")) != report:
            raise ValueError("report differs")
    else:
        with path.open("w" if stage == "pilot" else "x", encoding="utf8") as dest:
            json.dump(report, dest, indent=2, allow_nan=False)
        with path.with_suffix(".csv").open(
            "w" if stage == "pilot" else "x", encoding="utf8", newline=""
        ) as dest:
            writer = csv.writer(dest)
            writer.writerow(
                [
                    "group",
                    "id",
                    "step",
                    "method",
                    "mse",
                    "regret",
                    "states",
                    "exact",
                    "counterexample",
                ]
            )
            for row in data:
                for step, snapshot in row["snapshots"].items():
                    for name, perf in snapshot["metrics"].items():
                        writer.writerow(
                            [
                                row["group"],
                                row["id"],
                                step,
                                name,
                                perf["mse"],
                                perf["regret"],
                                perf.get("states"),
                                perf.get("exact"),
                                "empty"
                                if perf.get("wrong") == ""
                                else perf.get("wrong"),
                            ]
                        )
    print(stage, report["checks"], report["min_primary_lower"])
    for g in ("main", *GROUPS, "external"):
        m = report["summary"][g]["steps"][str(CHECKPOINTS[-1])]["grown"]
        print(
            g,
            m["exact"]["hits"],
            "/",
            m["exact"]["n"],
            round(m["mse"], 5),
            round(m["regret"], 5),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=ROOTS)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    output(args.stage, args.verify)
