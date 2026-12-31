"""Score the separate holdout. Keep all four answers to each query inside its domain."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .cases import EXAM, REPLICAS, RESERVE, digest, make_cases, read_source
from .deliver import ACTORS, RECEIVERS, read_book, read_manifest, save_predictions
from .method import N_OPTIONS
from .receipts import PANEL, encoding, load, record_bytes, replica
from .score import DOMAINS, interval, pct, resamples, write_csv
from .switch import derive

FIXED = tuple(f"w{i}" for i in range(N_OPTIONS))
OPTIONS = ("gate", "previous", "frozen", "by_desk", *FIXED)
EXTRA = tuple((RESERVE, ACTORS[actor]) for actor in RECEIVERS)


def indices(rule: dict[str, Any], desk: int) -> dict[str, int]:
    return {
        "gate": rule["gate"]["option"],
        "previous": rule["previous"]["option"],
        "frozen": rule["frozen"][desk],
        "by_desk": rule["by_desk"][desk],
        **{k: j for j, k in enumerate(FIXED)},
    }


def against_best(group: list[tuple[int, ...]], n: int) -> dict[str, float]:
    """Differences against the best *single* fixed weight, reselected on every draw."""
    if len(group) != N_OPTIONS or any(len(row) != len(DOMAINS) for row in group):
        raise ValueError("Missing fixed options")
    ranks = sorted(min(sum(row[d] for d in draw) for row in group) for draw in resamples())
    return {
        "delta": pct(min(sum(row) for row in group), n),
        "low": pct(ranks[499], n),
        "high": pct(ranks[19499], n),
    }


def evaluate_switch(
    source: Path, records: Path, panel: Path, plan: Path, seal: str, output: Path
) -> dict[str, Any]:
    data = plan.read_bytes().decode()
    if digest(data) != seal:
        raise ValueError("Unexpected pooled rule")
    spec = json.loads(data)
    if derive(panel, spec["panel"]) != data:
        raise ValueError("Proposed rule is not reproducible from the old panel")
    original = read_manifest(panel, spec["panel"], PANEL)
    cases = make_cases(source, RESERVE)
    ids = {c.query.uid for c in cases}
    answers: dict[str, dict[str, int]] = {c.query.uid: {} for c in cases}
    calls: dict[tuple[str, str], int] = defaultdict(int)
    observations = {}
    books = {}
    for receiver in RECEIVERS:
        model = ACTORS[receiver]
        prev = record_bytes(records, EXAM, model)
        if ids.intersection(json.loads(line)["id"] for line in prev.splitlines()[1:]):
            raise ValueError("Reserve overlaps the previous examination")
        batch = load(records, RESERVE, model, cases)
        if batch.summary["server"] != original["stats"][f"calibration-{model}"]["server"]:
            raise ValueError("Different executor backend")
        observations[model] = batch.summary
        for x in batch.signals:
            r = replica(RESERVE, x.wave)
            rule = spec["rules"][f"{r}/{receiver}"]
            key = rule["book"]
            if key not in books:
                books[key] = read_book(panel, key)
            options = books[key][x.desk].options(x)
            for name, i in indices(rule, x.desk).items():
                answers[x.uid][f"{receiver}/{name}"] = options[i]
                calls[receiver, name] += int(i != 0)
    output.mkdir(parents=True, exist_ok=False)
    delivery = save_predictions(answers, output / "predictions.csv.gz")
    (output / "delivery.json").write_bytes(
        (
            encoding(
                {
                    "freeze": seal,
                    "inputs": observations,
                    "deliveries": delivery,
                    "unique": len(ids),
                }
            )
            + "\n"
        ).encode()
    )
    domains = list(read_source(source)[0])
    splits = [(replica(RESERVE, c.query.wave), c.query.desk // 3) for c in cases]
    results = {
        tag: [int(answers[c.query.uid][tag] == c.truth) for c in cases]
        for tag in next(iter(answers.values()))
    }
    per_domain: list[dict[str, Any]] = []
    for stage in RECEIVERS:
        for r in REPLICAS:
            for d in DOMAINS:
                indexes = [i for i, b in enumerate(splits) if b == (r, d)]
                if len(indexes) != 60:
                    raise ValueError("Expected equal numbers per version and area")
                per_domain.append(
                    {
                        "stage": stage,
                        "history": r,
                        "domain": domains[d],
                        "n": len(indexes),
                        **{k: sum(results[f"{stage}/{k}"][i] for i in indexes) for k in OPTIONS},
                    }
                )
    rates: list[dict[str, Any]] = []
    effects: list[dict[str, Any]] = []
    verdict = {}
    for stage in (*RECEIVERS, "all"):
        active = RECEIVERS if stage == "all" else (stage,)
        rows = [v for v in per_domain if v["stage"] in active]
        n = len(cases) * len(active)
        totals = {name: sum(int(row[name]) for row in rows) for name in OPTIONS}
        comparator = max(FIXED, key=lambda name: totals[name])
        diffs = {}
        for name in OPTIONS:
            use = sum(calls[k, name] for k in active)
            startup = len(active) * 600 if name in ("gate", "by_desk") else 0
            rates.append(
                {
                    "stage": stage,
                    "rule": name,
                    "correct": totals[name],
                    "n": n,
                    "accuracy": pct(totals[name], n),
                    "startup": startup,
                    "delivery": use,
                    "total_calls": use + startup,
                }
            )
            if name == "gate":
                continue
            gaps = tuple(
                sum(int(row["gate"]) - int(row[name]) for row in rows if row["domain"] == domain)
                for domain in domains
            )
            diffs[name] = gaps
            gains = [
                a - b
                for actor in active
                for a, b in zip(results[f"{actor}/gate"], results[f"{actor}/{name}"], strict=True)
            ]
            if sum(gains) != sum(gaps):
                raise ValueError("Group totals disagree")
            effects.append(
                {
                    "stage": stage,
                    "against": name,
                    "wins": gains.count(1),
                    "losses": gains.count(-1),
                    **interval(gaps, n),
                }
            )
        best = against_best([diffs[k] for k in FIXED], n)
        by_desk = next(
            row for row in effects if row["stage"] == stage and row["against"] == "by_desk"
        )
        vs_facts = next(row for row in effects if row["stage"] == stage and row["against"] == "w0")
        planned = next(
            row["total_calls"] for row in rates if row["stage"] == stage and row["rule"] == "gate"
        )
        verdict[stage] = {
            "gain_over_facts": float(vs_facts["low"]) > 1,
            "saving_candidate": min(float(by_desk["low"]), best["low"]) > -1 and planned < n,
            "vs_best_fixed": best,
            "best_fixed": comparator,
            "calls": planned,
            "n": n,
            "replica_deltas": [
                pct(
                    sum(int(row["gate"]) - int(row["w0"]) for row in rows if row["history"] == r),
                    n // 2,
                )
                for r in REPLICAS
            ],
        }
    write_csv(output / "comparisons.csv", effects)
    write_csv(output / "rates.csv", rates)
    write_csv(output / "domains.csv", per_domain)
    (output / "decision.json").write_bytes((encoding(verdict) + "\n").encode())
    return verdict


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "records", "panel", "plan", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--seal", required=True)
    a = p.parse_args()
    print(encoding(evaluate_switch(a.source, a.records, a.panel, a.plan, a.seal, a.output)))


if __name__ == "__main__":
    main()
