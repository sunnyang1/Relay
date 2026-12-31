"""Compose a fallback for sparse bins, then test the frozen decision on road traffic."""

from __future__ import annotations

import csv
import gzip
import io
from calendar import monthrange
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import mean
from typing import Any
from zipfile import ZipFile

from .calendar import UNIT, prepare, read_hours

BASE = "2h-weekend"
BACKUPS = ("1h-any", "2h-any", "4h-any")
RULES = {f"pool_if_sparse({t},{b[0]})": (t, b) for t in (0, 2, 4) for b in BACKUPS}
TRAFFIC = "0b3679ac15173f79c6dc6c5ef8a0798d806fa5c5d7f05c84a5fa711bd1b05f07"
OBJECTIVES = {
    "empty": "Recover when an entire day type was absent in practice.",
    "sparse": "Reduce uncertainty when a few observations are available for a day type.",
    "peak": "Preserve hour-specific demand peaks while borrowing observations across day types.",
}


def prompt(goal: str) -> str:
    return (
        "Forecast high hourly demand after 3 days of local observations. Our current estimator "
        "splits 2-hour blocks by weekend and falls back to the overall mean if a bin is empty. "
        "Propose ONE change for independent evaluation, not a claim of verified performance. "
        "pool_if_sparse(t,w) replaces the estimate only for bins with support n <= t. "
        "The replacement pools weekdays and weekends for the corresponding w-hour time block. "
        "For text use one literal operation from " + " ".join(RULES) + ". "
        "Cite one post and copy its sentence verbatim. Use its ID in evidence_post_ids. "
        "Report applicability and a failure condition. Lower Brier scores are preferable. "
        + OBJECTIVES[goal]
    )


def forum(archives: Path) -> list[str]:
    bins = ("n=0", "n=1..2", "n>=3")
    samples: dict[str, dict[str, list[float]]] = {
        k: {m: [] for m in (BASE, *BACKUPS)} for k in bins
    }
    for hours in read_hours(archives, "capital").values():
        methods, _, _, test = prepare(hours, 3, 300)
        for at, outcome in test.items():
            n = methods[BASE].support(at)
            key = bins[0 if not n else 1 if n <= 2 else 2]
            for method, errors in samples[key].items():
                errors.append((methods[method].predict(at) - outcome) ** 2)
    return [
        f"At {key} ({len(series[BASE])} scored hours), mean Brier was "
        + ", ".join(f"{mean(errors):.6f} for {m}" for m, errors in series.items())
        + "."
        for key, series in samples.items()
    ]


def score_rules(hours: dict[datetime, int], threshold: int) -> dict[str, int]:
    methods, local, _, test = prepare(hours, 3, threshold)
    errors: dict[str, list[float]] = defaultdict(list)
    for at, outcome in test.items():
        support = methods[BASE].support(at)
        error = {m: (model.predict(at) - outcome) ** 2 for m, model in methods.items()}
        for method in (BASE, "2h-any"):
            errors[method].append(error[method])
        errors["self"].append(error[local])
        for name, (minimum, backup) in RULES.items():
            errors[name].append(error[backup if support <= minimum else BASE])
    return {m: round(mean(values) * UNIT) for m, values in errors.items()}


def validation(archives: Path) -> dict[str, dict[str, dict[str, int]]]:
    return {
        site: {
            month: score_rules(hours, 300) for month, hours in read_hours(archives, site).items()
        }
        for site in ("seoul", "london")
    }


def traffic(archives: Path) -> dict[str, Any]:
    with ZipFile(archives / "traffic.zip") as z:
        raw = z.read("Metro_Interstate_Traffic_Volume.csv.gz")
    if sha256(raw).hexdigest() != TRAFFIC:
        raise ValueError("Unexpected I-94 traffic archive")
    observations: dict[datetime, set[int]] = defaultdict(set)
    count = 0
    for row in csv.DictReader(io.StringIO(gzip.decompress(raw).decode("utf-8-sig"))):
        at = datetime.fromisoformat(row["date_time"])
        observations[at].add(int(row["traffic_volume"]))
        count += 1
    grouped: dict[str, dict[datetime, int]] = defaultdict(dict)
    for at, values in observations.items():
        if len(values) == 1:
            grouped[at.strftime("%Y-%m")][at] = next(iter(values))
    start, end = min(observations), max(observations)
    coverage: dict[str, dict[str, Any]] = {}
    scores = {}
    for index in range(start.year * 12 + start.month - 1, end.year * 12 + end.month):
        year, month0 = divmod(index, 12)
        month = f"{year}-{month0 + 1:02}"
        hours = grouped[month]
        possible = 24 * (monthrange(year, month0 + 1)[1] - 7)
        practice = sum(h.day <= 3 for h in hours)
        test = sum(h.day >= 8 for h in hours)
        include = practice >= 66 and 10 * test >= 9 * possible
        coverage[month] = {
            "practice": practice,
            "test": test,
            "possible": possible,
            "included": include,
        }
        if include:
            models, _, _, targets = prepare(hours, 3, 3000)
            sizes = Counter(models[BASE].support(h) for h in targets)
            coverage[month]["support"] = {str(k): v for k, v in sizes.items()}
            scores[month] = score_rules(hours, 3000)
    return {
        "rows": count,
        "distinct_hours": len(observations),
        "conflicts": sum(len(s) > 1 for s in observations.values()),
        "coverage": coverage,
        "scores": scores,
    }
