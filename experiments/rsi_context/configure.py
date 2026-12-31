"""Select a successor per M4 category from already sealed development outcomes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from adl_lite.experience import ExperienceLedger
from adl_lite.experience.records import fingerprint
from experiments.rsi.archive import SPEC, Record, load, reconstruct, recover, require, save
from experiments.rsi.editor import GRID, HALF, evolution
from experiments.rsi.m4 import groups, phases

BUDGETS = ("2", "8", "32", "all")
METHODS = ("G1", "G2", "fixed_selector", "pooled", "equal_selector")


def mark() -> str:
    path = Path(__file__).parent
    return fingerprint(
        {
            f.name: f.read_text(encoding="utf-8")
            for f in [*sorted(path.glob("*.py")), path / "PROTOCOL.zh-CN.md"]
        }
    )


def branch(first: np.ndarray, second: np.ndarray, budget: str) -> Record:
    require(budget in BUDGETS, "Invalid budget")
    visible = second if budget == "all" else second[: int(budget)]
    ids = evolution(first, visible)
    one = ids["G1"]
    prior = (first[:, one, None] - first).mean(axis=0)
    ids["equal_selector"] = int(HALF.choose(visible, prior, one))
    return {"A": len(first), "B": len(visible), "selectors": {k: ids[k] for k in METHODS}}


def contextual(root: Path, original: Path, expected: str) -> Record:
    lock, _ = recover(original, expected)
    ledger = ExperienceLedger.read(
        original / "journal.json", expected_head=lock["head"], expected_spec=SPEC
    )
    data = load(original / "development.json.gz")
    require(fingerprint(data) == lock["development_digest"], "Changed development records")
    trials = data["trials"]
    all_groups, _ = groups(root, "Monthly")
    table = {}
    for step, actor in enumerate(("A", "B"), start=1):
        pool = phases(all_groups, step)
        assignment = fingerprint([e.cases for e in pool])
        require(
            all(trials[f"plan/{actor}/{i}"]["cases"] == assignment for i in range(len(GRID))),
            "Unexpected cases",
        )
        matrix = reconstruct(ledger, trials, actor)
        require(len(matrix) == len(pool), "Wrong number of episodes")
        table[actor] = {
            key: matrix[[e.category == key for e in pool]]
            for key in sorted({e.category for e in pool})
        }
    require(table["A"].keys() == table["B"].keys(), "Mismatch in categories")
    return {
        "original": expected,
        "executable_inputs": mark(),
        "grid": [e.name for e in GRID],
        "settings": {
            budget: {key: branch(table["A"][key], table["B"][key], budget) for key in table["A"]}
            for budget in BUDGETS
        },
        "diagnostic_only": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--expect", required=True)
    args = p.parse_args()
    result = contextual(args.data, args.original, args.expect)
    save(args.destination, result)
    print(fingerprint(result))
