"""Independent, paired judgments after every handoff has delivered its answers."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from .cases import DESKS, EXAM, REPLICAS, SIZE, Case, make_cases, read_source
from .deliver import Predictions, issue
from .receipts import encoding, replica

DOMAINS = tuple(range(len(DESKS) // 3))
DRAWS = 20_000
PRIMARY = "B/2/E-D"
REFERENCE = "A/0/F"


def pct(num: int, n: int) -> float:
    return round(100 * num / n, 6)


@lru_cache(maxsize=1)
def resamples() -> tuple[tuple[int, ...], ...]:
    rng = random.Random(20261226)
    return tuple(tuple(rng.randrange(len(DOMAINS)) for _ in DOMAINS) for _ in range(DRAWS))


def interval(sums: Sequence[int], total: int) -> dict[str, float]:
    if len(sums) != len(DOMAINS) or total <= 0 or total % len(DOMAINS):
        raise ValueError("Expected equal domain sizes")
    ordered = sorted(sum(sums[d] for d in draw) for draw in resamples())
    drop_n = total - total // len(DOMAINS)
    return {
        "delta": pct(sum(sums), total),
        "low": pct(ordered[499], total),
        "high": pct(ordered[19499], total),
        "drop_min": pct(sum(sums) - max(sums), drop_n),
        "drop_max": pct(sum(sums) - min(sums), drop_n),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def contrasts() -> Iterable[tuple[str, str, str]]:
    for actor in ("A", "B"):
        for n in (0, 1, 2, 4):
            prefix = f"{actor}/{n}/"
            for other in ("D", "F", "N", "T", "S", "P", "K", "G", "M"):
                yield prefix + "E-" + other, prefix + "E", prefix + other
            for a, b in (("D", "N"), ("D", "F"), ("T", "T0"), ("F", "M")):
                yield prefix + a + "-" + b, prefix + a, prefix + b
    for actor in ("restore", "C"):
        pairs = (
            ("E", "H"),
            ("E", "D"),
            ("E", "facts"),
            ("E", "N"),
            ("E", "AA"),
            ("facts", "H"),
            ("trust", "H"),
            ("E", "trust"),
            ("D", "H"),
            ("E", "T"),
            ("E", "M"),
            ("H", "M"),
            ("T", "T0"),
            ("T", "H"),
            ("AA", "H"),
            ("E", "K"),
        )
        for a, b in pairs:
            yield f"{actor}/0/{a}-{b}", f"{actor}/0/{a}", f"{actor}/0/{b}"
    for n in (1, 2):
        for a, b in (
            ("E_B", "E_A"),
            ("D_B", "D_A"),
            ("E_B", "D_B"),
            ("E_A", "D_A"),
            ("E_B", "N"),
            ("E_B", "T_B"),
            ("E_B", "B"),
            ("T_B", "T_A"),
            ("E_B", "H"),
        ):
            yield f"C/{n}/{a}-{b}", f"C/{n}/{a}", f"C/{n}/{b}"
    for a, b in (
        ("B/0/M", "A/0/M"),
        ("C/0/M", "B/0/M"),
        ("B/0/F", REFERENCE),
        ("B/2/E", REFERENCE),
        ("B/4/E", REFERENCE),
    ):
        yield f"{a} vs {b}", a, b


class Judge:
    def __init__(self, cases: list[Case], answers: Predictions) -> None:
        self.total = len(cases)
        if (
            self.total != len(answers)
            or self.total == 0
            or set(answers) != {c.query.uid for c in cases}
        ):
            raise ValueError("Mismatched examination")
        keys = set(next(iter(answers.values())))
        if any(
            set(r) != keys or any(type(x) is not int or x not in range(SIZE) for x in r.values())
            for r in answers.values()
        ):
            raise ValueError("Missing candidate or unknown class")
        self.blocks: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, c in enumerate(cases):
            self.blocks[replica(EXAM, c.query.wave), c.query.desk].append(i)
        if (
            set(self.blocks) != {(r, d) for r in REPLICAS for d in DESKS}
            or len({len(v) for v in self.blocks.values()}) != 1
        ):
            raise ValueError("Need equal, paired groups")
        self.right = {
            k: tuple(int(answers[c.query.uid][k] == c.truth) for c in cases) for k in sorted(keys)
        }
        self.domains: dict[tuple[int, int], list[int]] = defaultdict(list)
        for (rep, d), indices in self.blocks.items():
            self.domains[rep, d // 3].extend(indices)

    def rates(self) -> list[dict[str, Any]]:
        base = self.right[REFERENCE]
        before = sum(base)
        rows = []
        for key, right in self.right.items():
            actor, n, name = key.split("/")
            retained = sum(a * b for a, b in zip(base, right, strict=True))
            correct = sum(right)
            rows.append(
                {
                    "stage": actor,
                    "n": int(n),
                    "arm": name,
                    "correct": correct,
                    "total": self.total,
                    "accuracy": pct(correct, self.total),
                    "retained": retained,
                    "retention": pct(retained, before) if before else None,
                    "lost": before - retained,
                    "gained": correct - retained,
                    "vs_origin": pct(correct - before, self.total),
                    "within_one_point": 100 * (correct - before) >= -self.total,
                }
            )
        return rows

    def gap(self, a: str, b: str) -> tuple[int, ...]:
        return tuple(x - y for x, y in zip(self.right[a], self.right[b], strict=True))

    def compare(self, label: str, diffs: Sequence[int], *, paired: bool = True) -> dict[str, Any]:
        blocks = {
            (r, d): sum(diffs[i] for i in indices) for (r, d), indices in self.domains.items()
        }
        ds = tuple(sum(blocks[r, d] for r in REPLICAS) for d in DOMAINS)
        reps = [sum(blocks[r, d] for d in DOMAINS) for r in REPLICAS]
        return {
            "contrast": label,
            "wins": diffs.count(1) if paired else None,
            "losses": diffs.count(-1) if paired else None,
            **interval(ds, self.total),
            "first": pct(reps[0], self.total // 2),
            "second": pct(reps[1], self.total // 2),
            "positive_domains": sum(x > 0 for x in ds),
            "negative_domains": sum(x < 0 for x in ds),
        }

    def comparisons(self) -> list[dict[str, Any]]:
        rows = [self.compare(name, self.gap(a, b)) for name, a, b in contrasts()]
        for n in (0, 1, 2, 4):
            b = self.gap(f"B/{n}/E", f"B/{n}/D")
            a = self.gap(f"A/{n}/E", f"A/{n}/D")
            delta = tuple(x - y for x, y in zip(b, a, strict=True))
            rows.append(self.compare(f"switch/{n}", delta, paired=False))
        for actor in ("C", "restore"):
            e = self.gap(f"{actor}/0/E", f"{actor}/0/facts")
            w = self.gap(f"{actor}/0/trust", f"{actor}/0/H")
            rows.append(
                self.compare(
                    f"{actor}/interaction",
                    tuple(x - y for x, y in zip(e, w, strict=True)),
                    paired=False,
                )
            )
        return rows

    def breakdown(self, names: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "replica": r,
                "domain": names[d // 3],
                "desk": d,
                "total": len(ids),
                **{name: sum(right[i] for i in ids) for name, right in self.right.items()},
            }
            for (r, d), ids in sorted(self.blocks.items())
        ]

    def write(self, path: Path, domain_names: list[str]) -> dict[str, Any]:
        rates = self.rates()
        gaps = self.comparisons()
        write_csv(path / "rates.csv", rates)
        write_csv(path / "comparisons.csv", gaps)
        write_csv(path / "desks.csv", self.breakdown(domain_names))
        table = {row["contrast"]: row for row in gaps}
        primary = table[PRIMARY]
        reached: dict[str, int | None] = {}
        for row in rates:
            if row["stage"] not in ("A", "B"):
                continue
            tag = f"{row['stage']}/{row['arm']}"
            reached.setdefault(tag, None)
            if row["within_one_point"] and reached[tag] is None:
                reached[tag] = row["n"]
        summary = {
            "n": self.total,
            "primary": primary,
            "process_gain_supported": primary["low"] > 1
            and min(primary["first"], primary["second"]) > 0,
            "recovery": table["restore/0/E-H"],
            "recovery_noninferiority": table["restore/0/E-H"]["low"] > -1,
            "next": table["C/0/E-H"],
            "next_beyond_labels": table["C/0/E-facts"],
            "first_within_point": reached,
        }
        (path / "decision.json").write_bytes((encoding(summary) + "\n").encode())
        return summary


def evaluate(root: Path, records: Path, frozen: Path, seal: str, target: Path) -> dict[str, Any]:
    cases = make_cases(root, EXAM)
    answers = issue(frozen, seal, records, [r.query for r in cases], target)
    names = list(read_source(root)[0])
    return Judge(cases, answers).write(target, names)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "records", "frozen", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--seal", required=True)
    a = p.parse_args()
    print(encoding(evaluate(a.source, a.records, a.frozen, a.seal, a.output)))


if __name__ == "__main__":
    main()
