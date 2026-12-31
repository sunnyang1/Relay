"""Post-hoc sensitivity of the verification policy, keeping target scores fixed."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

from .backoff import BASE, RULES
from .calendar import UNIT
from .selection import Panel, choose, review
from .transfer import FROZEN, TRAFFIC, run

ARCHIVE = TRAFFIC / "diagnostic.json"


def sensitivity(panel: Panel, target: dict[str, dict[str, int]]) -> dict[str, Any]:
    ratings = {k: review(panel, k) for k in RULES}
    uniform = Counter(RULES.keys())
    one = Counter(choose((k,), ratings) for k in RULES)
    triple = Counter(choose(c, ratings) for c in combinations(RULES, 3))
    by_mean = Counter(
        min(c, key=lambda k: (-ratings[k][1], RULES[k])) for c in combinations(RULES, 3)
    )

    def summarize(weights: Counter[str]) -> dict[str, Any]:
        total = weights.total() * len(target)
        loss = worse = downside = 0
        for row in target.values():
            for method, weight in weights.items():
                extra = row[method] - row[BASE]
                loss += weight * row[method]
                worse += weight * int(extra > 0)
                downside += weight * max(0, extra)
        return {
            "choices": dict(weights),
            "pairs": total,
            "worse": worse,
            "mean_brier": round(loss / (UNIT * total), 12),
            "mean_excess_above_original": round(downside / (UNIT * total), 12),
        }

    return {
        "scope": "post_hoc_counterfactual",
        "rules": {
            rule: {
                "accepted": ratings[rule][0],
                "gain_over_original": round(
                    sum(r[BASE] - r[rule] for r in target.values()) / (len(target) * UNIT), 12
                ),
                "months_worse": sum(r[rule] > r[BASE] for r in target.values()),
            }
            for rule in RULES
        },
        "single_direct": summarize(uniform),
        "single_verified": summarize(one),
        "three_mean_only": summarize(by_mean),
        "three_verified": summarize(triple),
    }


def crosscheck(gzip_file: Path) -> None:
    reference = json.loads((FROZEN / "selection.json").read_text("utf8"))["handoff_ref"]
    script = Path(__file__).with_name("receiver.cjs")
    raw = subprocess.check_output(
        ["node", str(script), str(FROZEN / "handoff.json"), reference, str(gzip_file)], timeout=60
    )
    rows = json.loads(raw)
    with (TRAFFIC / "monthly.csv").open(encoding="utf8", newline="") as fp:
        expected = list(csv.DictReader(fp))
    maximum = 0.0
    for actual, saved in zip(rows, expected, strict=True):
        if actual["month"] != saved["month"] or any(
            actual[k] != int(saved[k]) for k in ("hours", "triggered_hours")
        ):
            raise ValueError("Receiver exposure differs")
        for measure in ("original", "combo"):
            error = abs(actual[measure] - float(saved[measure]))
            if not 0 <= error < 1 / UNIT:
                raise ValueError("Receiver score differs")
            maximum = max(maximum, error)
    print(f"Node verified {len(expected)} months, maximum absolute difference {maximum:.3g}")


def record() -> dict[str, Any]:
    run("verify")
    panel = json.loads((FROZEN / "validation.json").read_text("utf8"))
    target = json.loads((TRAFFIC / "traffic.json").read_text("utf8"))
    return sensitivity(panel, target["scores"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-source", type=Path, help="Also check the independent Node reader")
    args = parser.parse_args()
    results = record()
    if results != json.loads(ARCHIVE.read_text("utf-8")):
        raise ValueError("Post-hoc diagnostic drift")
    for name in ("single_direct", "single_verified", "three_mean_only", "three_verified"):
        r = results[name]
        print(f"{name} {r['mean_brier']:.6f}, worse {r['worse']}/{r['pairs']}")
    if args.node_source:
        crosscheck(args.node_source)


if __name__ == "__main__":
    main()
