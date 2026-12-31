"""Two stages: fix the selected rule, then measure it without adapting to I-94."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any

from .backoff import BASE, RULES, forum, traffic, validation
from .calendar import UNIT
from .compose import TRANSFER, read_proposals
from .offers import canonical
from .selection import read_handoff, select, verify_measurement
from .study import RESULTS, check

FROZEN = RESULTS / "freeze"
TRAFFIC = RESULTS / "traffic"
COMPARISONS = ("original", "fixed", "random")


def _json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def freeze(archives: Path | None, folder: Path, captures: Path, rust: bool) -> dict[str, str]:
    if archives is not None:
        if forum(archives) != json.loads((captures / "posts.json").read_text("utf8")):
            raise ValueError("Source evidence mismatch")
        panel = validation(archives)
    else:
        panel = json.loads((folder / "validation.json").read_text("utf8"))
    chosen, events = select(read_proposals(captures), panel, rust=rust)
    return {
        "validation.json": canonical(panel) + "\n",
        "events.jsonl": events,
        "selection.json": _json(chosen),
        "handoff.json": _json(chosen["handoff"]),
    }


def evaluate_target(
    data: dict[str, Any], selection: dict[str, Any], handoff: dict[str, Any]
) -> dict[str, str]:
    selected = read_handoff(handoff, selection["handoff_ref"])
    policy = {
        "original": BASE,
        "direct": selection["direct"],
        "combo": selected,
        "fixed": selection["fixed"],
        "all": selection["all"],
        "pooled": "2h-any",
        "self": "self",
    }
    counts = selection["random_counts"]
    if sum(counts.values()) != 84 or any(type(v) is not int or v <= 0 for v in counts.values()):
        raise ValueError("Expected all 84 combinations")
    test = data["scores"]
    if not test:
        raise ValueError("No qualifying traffic observations")
    seen = set()
    for month, coverage in data["coverage"].items():
        eligible = coverage["practice"] >= 66 and coverage["test"] * 10 >= 9 * coverage["possible"]
        if eligible != coverage["included"]:
            raise ValueError("Inconsistent eligibility")
        if eligible:
            seen.add(month)
    if seen != set(test):
        raise ValueError("Unevaluated months or leakage")
    values = []
    table = []
    triggered = []
    limit = RULES[selected][0] if selected in RULES else -1
    for month, row in sorted(test.items()):
        verify_measurement(row, {BASE, "self", "2h-any", *RULES})
        coverage = data["coverage"][month]
        sizes = coverage["support"]
        if sum(sizes.values()) != coverage["test"]:
            raise ValueError("Invalid support counts")
        hours = sum(n for k, n in sizes.items() if int(k) <= limit)
        if hours:
            triggered.append(row[BASE] - row[selected])
        losses = {arm: 84 * row[rule] for arm, rule in policy.items()}
        losses["random"] = sum(row[r] * n for r, n in counts.items())
        values.append(losses)
        table.append(
            {
                "month": month,
                "triggered_hours": hours,
                "hours": data["coverage"][month]["test"],
                **{a: round(loss / (84 * UNIT), 12) for a, loss in losses.items()},
            }
        )
    n = len(values)
    summary = {}
    for arm in values[0]:
        differences = [v[arm] - v["combo"] for v in values]
        wins = sum(d > 0 for d in differences)
        ties = differences.count(0)
        summary[arm] = {
            "method": policy.get(arm, "all 84 triples, equally weighted"),
            "mean_brier": round(sum(v[arm] for v in values) / (84 * n * UNIT), 12),
            "combo_gain": round(sum(differences) / (84 * n * UNIT), 12),
            "combo_wins": wins,
            "ties": ties,
            "combo_losses": n - wins - ties,
        }
    passed = n >= 24 and all(
        summary[arm]["combo_gain"] > 0 and 3 * summary[arm]["combo_wins"] >= 2 * n
        for arm in COMPARISONS
    )
    report = {
        "months": n,
        "excluded": len(data["coverage"]) - n,
        "scored_hours": sum(r["hours"] for r in table),
        "methods": summary,
        "passed": passed,
        "reference": selection["handoff_ref"],
        "exposure": {
            "months": len(triggered),
            "hours": sum(r["triggered_hours"] for r in table),
            "wins": sum(d > 0 for d in triggered),
            "ties": triggered.count(0),
            "losses": sum(d < 0 for d in triggered),
            "gain_in_triggered_months": round(sum(triggered) / (len(triggered) * UNIT), 12)
            if triggered
            else None,
        },
    }
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return {
        "traffic.json": canonical(data) + "\n",
        "monthly.csv": stream.getvalue(),
        "report.json": _json(report),
    }


def run(
    stage: str,
    *,
    archives: Path | None = None,
    frozen: Path = FROZEN,
    captures: Path = TRANSFER,
    measured: Path = TRAFFIC,
    rust: bool = False,
) -> dict[str, str]:
    locked = freeze(archives, frozen, captures, rust)
    if stage == "freeze":
        return locked
    check(locked, frozen)
    decision = json.loads(locked["selection.json"])
    handoff = json.loads((frozen / "handoff.json").read_text("utf-8"))
    data = (
        traffic(archives)
        if archives is not None
        else json.loads((measured / "traffic.json").read_text("utf-8"))
    )
    results = evaluate_target(data, decision, handoff)
    if stage == "verify":
        check(results, measured)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score", "verify"], nargs="?", default="verify")
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--captures", type=Path, default=TRANSFER)
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--measured", type=Path, default=TRAFFIC)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rust", action="store_true")
    args = parser.parse_args()
    if args.stage != "verify" and (not args.archives or not args.output):
        parser.error("For a new result supply --archives and a fresh --output")
    results = run(
        args.stage,
        archives=args.archives,
        frozen=args.frozen,
        captures=args.captures,
        measured=args.measured,
        rust=args.rust,
    )
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, contents in results.items():
            (args.output / name).write_text(contents, encoding="utf8", newline="\n")
    if args.stage == "freeze":
        print(results["handoff.json"])
    else:
        report = json.loads(results["report.json"])
        print(canonical({k: report[k] for k in ("months", "scored_hours", "passed")}))
        for key, arm in report["methods"].items():
            print(key, arm["method"], arm["mean_brier"], arm["combo_wins"], arm["ties"])


if __name__ == "__main__":
    main()
