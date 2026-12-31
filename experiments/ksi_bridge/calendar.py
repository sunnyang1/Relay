"""Score a frozen menu of calendar rules and retain only monthly aggregates."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
from math import comb, prod
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

BUDGETS = (1, 3, 7)
METHODS = tuple(f"{h}h-{kind}" for h in (1, 2, 4) for kind in ("any", "weekend"))
SOURCES = {
    "capital": (
        "bike-sharing.zip",
        "hour.csv",
        "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f",
    ),
    "seoul": (
        "seoul.zip",
        "SeoulBikeData.csv",
        "373339b71a8935d69e9af0abf26a70744632119862eeb3919efb389a7b749c60",
    ),
    "london": (
        "london.zip",
        "london_merged.csv",
        "db881c26314329377f81265480856f2fe4fb049fc1e79bd5f548813c99c4c446",
    ),
}
MONTHS = {
    "capital": tuple(f"{y}-{m:02}" for y in (2011, 2012) for m in range(1, 13)),
    "seoul": ("2017-12", *(f"2018-{m:02}" for m in range(1, 12))),
    "london": tuple(f"2015-{m:02}" for m in range(2, 13)),
}
UNIT = 10**12


@dataclass(frozen=True)
class Month:
    site: str
    month: str
    days: int
    practice: int
    test: int
    local: str
    loss: dict[str, int]

    def __post_init__(self) -> None:
        if (
            self.month not in MONTHS.get(self.site, ())
            or type(self.days) is not int
            or self.days not in BUDGETS
            or self.local not in METHODS
            or type(self.practice) is not int
            or not 0 < self.practice <= self.days * 24
            or type(self.test) is not int
            or not 0 < self.test <= 24 * 24
            or set(self.loss) != set(METHODS)
            or any(type(v) is not int or not 0 <= v <= UNIT for v in self.loss.values())
        ):
            raise ValueError("Invalid monthly observation")

    def baseline(self, receiver: str) -> str:
        if receiver == "self":
            return self.local
        if receiver == "clock":
            return "1h-any"
        raise ValueError("Unknown receiver")


def preference(method: str) -> tuple[int, int, str]:
    width = int(method[0])
    return 24 // width * (2 if method.endswith("weekend") else 1), -width, method


def rank(rows: list[Month]) -> str:
    if not rows or len({r.days for r in rows}) != 1:
        raise ValueError("Rank a single budget with completed months")
    return min(METHODS, key=lambda m: (sum(r.loss[m] for r in rows), preference(m)))


def read_hours(archives: Path, site: str) -> dict[str, dict[datetime, int]]:
    archive, member, digest = SOURCES[site]
    with ZipFile(archives / archive) as z:
        raw = z.read(member)
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected contents of {member}")
    groups: dict[str, dict[datetime, int]] = defaultdict(dict)
    for row in csv.DictReader(
        io.StringIO(raw.decode("latin1" if site == "seoul" else "utf-8-sig"))
    ):
        if site == "capital":
            at = datetime.fromisoformat(row["dteday"]).replace(hour=int(row["hr"]))
            count = int(row["cnt"])
        elif site == "seoul":
            at = datetime.strptime(row["Date"], "%d/%m/%Y").replace(hour=int(row["Hour"]))
            count = int(row["Rented Bike Count"])
        else:
            at = datetime.fromisoformat(row["timestamp"])
            if at.strftime("%Y-%m") not in MONTHS[site]:
                continue
            if not float(row["cnt"]).is_integer():
                raise ValueError("Nonintegral count")
            count = int(float(row["cnt"]))
        month = at.strftime("%Y-%m")
        if at.minute or at.second or count < 0:
            raise ValueError("Invalid hourly counter")
        groups[month][at] = groups[month].get(at, 0) + count
    if tuple(sorted(groups)) != MONTHS[site]:
        raise ValueError(f"Incomplete study period for {site}")
    return groups


def _key(at: datetime, method: str) -> int:
    weekend = method.endswith("weekend") and at.weekday() >= 5
    return at.hour // int(method[0]) + 24 * int(weekend)


@dataclass(frozen=True)
class Forecast:
    method: str
    sizes: Counter[int]
    probabilities: dict[int, float]
    fallback: float
    denominator: int

    def predict(self, at: datetime) -> float:
        return self.probabilities.get(_key(at, self.method), self.fallback)

    def support(self, at: datetime) -> int:
        return self.sizes[_key(at, self.method)]


def prepare(
    hours: dict[datetime, int], days: int, threshold: int
) -> tuple[dict[str, Forecast], str, int, dict[datetime, bool]]:
    fit = {h: count >= threshold for h, count in hours.items() if h.day <= days}
    test = {h: count >= threshold for h, count in hours.items() if h.day >= 8}
    if not fit or not test:
        raise ValueError("Empty partition")
    fallback = (sum(fit.values()) + 1) / (len(fit) + 2)
    methods = {}
    for method in METHODS:
        sizes = Counter(_key(h, method) for h in fit)
        hits = Counter(_key(h, method) for h in fit if fit[h])
        denominator = prod((n + 1) * comb(n, hits[k]) for k, n in sizes.items())
        prob = {k: (hits[k] + 1) / (n + 2) for k, n in sizes.items()}
        methods[method] = Forecast(method, sizes, prob, fallback, denominator)
    local = min(METHODS, key=lambda m: (methods[m].denominator, preference(m)))
    return methods, local, len(fit), test


def score(site: str, month: str, days: int, hours: dict[datetime, int]) -> Month:
    methods, local, count, test = prepare(hours, days, 300)
    loss = {
        m: round(mean((f.predict(h) - y) ** 2 for h, y in test.items()) * UNIT)
        for m, f in methods.items()
    }
    return Month(site, month, days, count, len(test), local, loss)


def build(archives: Path, site: str) -> list[Month]:
    groups = read_hours(archives, site)
    return [score(site, month, days, groups[month]) for days in BUDGETS for month in MONTHS[site]]


def dump(rows: list[Month]) -> str:
    return "".join(
        json.dumps(asdict(r), sort_keys=True, separators=(",", ":")) + "\n" for r in rows
    )


def load(path: Path, site: str) -> list[Month]:
    rows = [Month(**json.loads(x)) for x in path.read_text("utf-8").splitlines()]
    expected = [(site, d, m) for d in BUDGETS for m in MONTHS[site]]
    if [(r.site, r.days, r.month) for r in rows] != expected:
        raise ValueError("Missing, reordered or duplicated observations")
    return rows
