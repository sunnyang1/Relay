"""Pinned M4 input, deterministic groups and independent forecast losses.

The exercise considers an entire series as one case. The only label reader
parses the requested IDs. The selector receives eight labeled cases per group.
No untrusted archive contents are written to disk or executed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import shutil
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .source import checked

HORIZON = {"Monthly": 18, "Quarterly": 8, "Yearly": 6}
FREQUENCY_SIZE = {"Monthly": 48_000, "Quarterly": 24_000, "Yearly": 23_000}
EXECUTOR = {"A": "ETS", "B": "RNN", "C": "Theta"}
TARGETS = ("executor", "combination", "equal")
EDITS = ("keep", "executor", "combination", "naive2", "equal", "median", "half_median")
SUPPORT = 8
TEST = 16
WIDTH = SUPPORT + TEST


@dataclass(frozen=True)
class Episode:
    category: str
    number: int
    cases: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.cases[0][0]}/{self.category}/{self.number}"

    def ids(self, feedback: bool) -> tuple[str, ...]:
        return self.cases[:SUPPORT] if feedback else self.cases[SUPPORT:]


def split(ids: dict[str, list[str]]) -> tuple[tuple[Episode, ...], dict[str, int]]:
    seen: set[str] = set()
    groups = []
    unused = {}
    for category, members in sorted(ids.items()):
        if len(set(members)) != len(members) or seen.intersection(members):
            raise ValueError("Repeated series")
        seen.update(members)
        ordered = sorted(
            members,
            key=lambda uid: (hashlib.sha256(f"relay-rsi-01/{uid}".encode()).digest(), uid),
        )
        batches, unused[category] = divmod(len(ordered), WIDTH)
        for i in range(batches):
            groups.append(Episode(category, i, tuple(ordered[i * WIDTH : (i + 1) * WIDTH])))
    return tuple(groups), unused


def groups(root: Path, frequency: str) -> tuple[tuple[Episode, ...], dict[str, int]]:
    raw = checked("M4-info.csv", (root / "M4-info.csv").read_bytes())
    by_category: dict[str, list[str]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        if row["SP"] == frequency:
            if int(row["Horizon"]) != HORIZON[frequency] or row["M4id"][0] != frequency[0]:
                raise ValueError("M4 metadata mismatch")
            by_category[row["category"]].append(row["M4id"])
    if sum(map(len, by_category.values())) != FREQUENCY_SIZE[frequency]:
        raise ValueError("Unexpected series count")
    return split(by_category)


def phases(episodes: tuple[Episode, ...], phase: int) -> tuple[Episode, ...]:
    if phase not in range(4) or any(e.cases[0][0] != "M" for e in episodes):
        raise ValueError("Phases apply to monthly series only")
    return tuple(g for g in episodes if g.number % 4 == phase)


def extract(path: Path) -> bytes:
    """Read only from a checked, pinned archive into stdout."""
    checked(path.name, path.read_bytes())
    last = ""
    for tool in ("bsdtar", "tar", "7zz", "7z"):
        exe = shutil.which(tool)
        if exe is None:
            continue
        opts = ["-xOf"] if "tar" in tool else ["x", "-so"]
        run = subprocess.run(
            [exe, *opts, str(path.resolve())], capture_output=True, timeout=90, check=False
        )
        if not run.returncode and run.stdout:
            return run.stdout
        last = run.stderr[:250].decode(errors="replace")
    raise RuntimeError(f"Use a RAR-capable bsdtar or 7-Zip for {path.name}. {last}")


def read_rows(raw: bytes, ids: tuple[str, ...], steps: int) -> np.ndarray:
    if len(ids) != len(set(ids)) or not ids or steps < 1:
        raise ValueError("Expected a distinct, nonempty group of cases")
    index = {uid: i for i, uid in enumerate(ids)}
    result = np.empty((len(ids), steps), dtype=np.float64)
    seen = set()
    reader = csv.reader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig"))
    next(reader)
    for row in reader:
        if not row or row[0] not in index:
            continue
        uid = row[0]
        if uid in seen or len(row) < steps + 1:
            raise ValueError(f"Invalid or duplicate forecast for {uid}")
        seen.add(uid)
        result[index[uid]] = [float(v) for v in row[1 : steps + 1]]
    if len(seen) != len(ids) or not np.isfinite(result).all():
        raise ValueError("Missing or non-finite M4 values")
    return result


def smape(truth: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    if truth.shape != forecast.shape or not (
        np.isfinite(truth).all() and np.isfinite(forecast).all()
    ):
        raise ValueError("Mismatched actuals and predictions")
    den = np.abs(truth) + np.abs(forecast)
    terms = np.divide(
        200 * np.abs(truth - forecast), den, out=np.zeros_like(den, dtype=float), where=den > 0
    )
    return np.asarray(terms.mean(axis=-1).clip(0, 200))


def losses(truth: np.ndarray, model: np.ndarray, com: np.ndarray, naive: np.ndarray) -> np.ndarray:
    """[episode, target, case, operation]. Every scenario gets the same truth."""
    equal = (model + com) / 2
    median = np.median(np.stack((model, com, naive)), axis=0)
    raw = (model, com, naive, equal, median)
    shared = [smape(truth, forecast) for forecast in raw]
    return np.stack(
        [
            np.stack([shared[i], *shared, smape(truth, (raw[i] + median) / 2)], axis=-1)
            for i in (0, 1, 3)
        ],
        axis=1,
    )


def panel(
    root: Path,
    frequency: str,
    batch: tuple[Episode, ...],
    actors: tuple[str, ...],
    *,
    feedback: bool,
) -> dict[str, np.ndarray]:
    """Read only the chosen partition. Group membership comes from metadata."""
    ids = tuple(uid for e in batch for uid in e.ids(feedback))
    steps = HORIZON[frequency]
    width = SUPPORT if feedback else TEST
    if any(uid[0] != frequency[0] for uid in ids) or len(ids) != width * len(batch):
        raise ValueError("Unexpected case partition")

    def read(data: bytes) -> np.ndarray:
        return read_rows(data, ids, steps).reshape(len(batch), width, steps)

    actual = f"{frequency}-test.csv"
    truth = read(checked(actual, (root / actual).read_bytes()))
    com = read(extract(root / "submission-Com.rar"))
    naive = read(extract(root / "submission-Naive2.rar"))
    out = {}
    for actor in actors:
        model = read(extract(root / f"submission-{EXECUTOR[actor]}.rar"))
        out[actor] = losses(truth, model, com, naive)
    return out
