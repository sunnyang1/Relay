"""Seal every audit choice from support only. A second process does the scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from adl_lite.experience.records import fingerprint

from .archive import Record, historical, recover, require, save
from .editor import GRID, HALF, HISTORICAL
from .m4 import EDITS, EXECUTOR, HORIZON, SUPPORT, TARGETS, TEST, Episode, groups, panel, phases

ARMS = (
    "G0",
    "G1",
    "G2",
    "fixed_selector",
    "pooled",
    "fixed_half",
    "history_only",
    "unchanged",
    "Com",
    "G2_no_archive",
    "G2_A_archive",
    "G1_A_archive",
)


def audit_groups(root: Path, frequency: str) -> tuple[tuple[Episode, ...], Record]:
    all_groups, unused = groups(root, frequency)
    batch = phases(all_groups, 3) if frequency == "Monthly" else all_groups
    return batch, {
        "groups": len(batch),
        "visible_series": len(batch) * SUPPORT,
        "withheld_series": len(batch) * TEST,
        "metadata_tail": unused,
        "target_edits_per_arm": len(batch) * len(TARGETS),
        "feedback_scores_available_per_arm": len(batch) * SUPPORT * len(TARGETS) * len(EDITS),
        "assignment": fingerprint([e.cases for e in batch]),
    }


def choose_all(
    support: np.ndarray, batch: tuple[Episode, ...], indices: Record, books: list[Record]
) -> dict[str, np.ndarray]:
    require(
        support.shape == (len(batch), len(TARGETS), SUPPORT, len(EDITS)),
        "Support budget exceeded or incomplete",
    )
    require(len(books) == 3, "Wrong training archive")
    history = historical(batch, books)
    earlier = historical(batch, books[:2])
    choices = {k: GRID[i].choose(support, history) for k, i in indices.items()}
    choices.update(
        fixed_half=HALF.choose(support, history),
        history_only=HISTORICAL.choose(support, history),
        unchanged=np.zeros(support.shape[:2], dtype=int),
        Com=np.full(support.shape[:2], EDITS.index("combination"), dtype=int),
        G2_no_archive=GRID[indices["G2"]].choose(support, np.zeros_like(history)),
        G2_A_archive=GRID[indices["G2"]].choose(support, earlier),
        G1_A_archive=GRID[indices["G1"]].choose(support, earlier),
    )
    require(set(choices) == set(ARMS), "Incomplete comparison")
    return choices


def encode(actions: dict[str, np.ndarray]) -> dict[str, str]:
    return {k: "".join(map(str, x.ravel().tolist())) for k, x in actions.items()}


def decode(actions: dict[str, str], count: int) -> dict[str, np.ndarray]:
    require(set(actions) == set(ARMS), "Missing comparison arm")
    allowed = {str(i) for i in range(len(EDITS))}
    require(
        all(len(x) == count * len(TARGETS) and set(x) <= allowed for x in actions.values()),
        "Ineligible revision",
    )
    return {
        k: np.array(list(map(int, x)), dtype=int).reshape(count, len(TARGETS))
        for k, x in actions.items()
    }


def commit_choices(root: Path, folder: Path, expected: str, destination: Path) -> str:
    locked, books = recover(folder, expected)
    package: Record = {"freeze": expected, "panels": {}}
    for freq in HORIZON:
        batch, info = audit_groups(root, freq)
        visible = panel(root, freq, batch, tuple(EXECUTOR), feedback=True)
        sealed = {
            k: encode(choose_all(values, batch, locked["selected"], books))
            for k, values in visible.items()
        }
        package["panels"][freq] = {"info": info, "actions": sealed}
    digest = fingerprint(package)
    save(destination, package)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--expect", required=True)
    args = parser.parse_args()
    print(commit_choices(args.data, args.folder, args.expect, args.destination))
