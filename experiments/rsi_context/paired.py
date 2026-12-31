"""Lock contextual proposals and independently evaluate them after the main panel."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from adl_lite.experience.records import fingerprint
from experiments.rsi.archive import Record, historical, load, recover, require, save, selected
from experiments.rsi.audit import audit_groups, decode
from experiments.rsi.editor import GRID
from experiments.rsi.judge import PRIMARY, difference, number
from experiments.rsi.m4 import EDITS, EXECUTOR, HORIZON, SUPPORT, TARGETS, Episode, panel

from .configure import BUDGETS, METHODS, contextual


def graded_plans(support: np.ndarray, history: np.ndarray) -> np.ndarray:
    require(support.shape[1:] == (len(TARGETS), SUPPORT, len(EDITS)), "Excess feedback")
    return np.stack([rule.choose(support, history) for rule in GRID], axis=1)


def plans_for(
    table: Record, batch: tuple[Episode, ...], actions: np.ndarray
) -> dict[str, np.ndarray]:
    require(actions.shape == (len(batch), len(GRID), len(TARGETS)), "Unexpected choice table")
    rows = np.arange(len(batch))
    return {
        name: actions[rows, [table[e.category]["selectors"][name] for e in batch], :]
        for name in METHODS
    }


def seal(data: Path, frozen: Path, cfg: Record, main: Record) -> Record:
    lock, books = recover(frozen, cfg["original"])
    result: Record = {"configuration": fingerprint(cfg), "main": fingerprint(main), "choices": {}}
    for freq in HORIZON:
        batch, info = audit_groups(data, freq)
        parent = main["panels"][freq]
        require(info == parent["info"], "Unexpected groups")
        support = panel(data, freq, batch, tuple(EXECUTOR), feedback=True)
        history = historical(batch, books)
        for actor, values in support.items():
            table = graded_plans(values, history)
            control = decode(parent["actions"][actor], len(batch))
            for key, index in lock["selected"].items():
                require(
                    np.array_equal(table[:, index], control[key]), "Original editing path differs"
                )
            result["choices"][f"{freq}/{actor}"] = "".join(map(str, table.ravel().tolist()))
    return result


def summary(
    batch: tuple[Episode, ...], actions: dict[str, np.ndarray], held: np.ndarray, primary: bool
) -> Record:
    errors = {k: selected(held, x) for k, x in actions.items()}
    g2 = errors["G2"]
    outcome: Record = {
        "mean_smape": {k: number(x.mean()) for k, x in errors.items()},
        "above_five": {k: int((x - held[..., 0] > 5).sum()) for k, x in errors.items()},
        "G2_reduction": {k: number((x - g2).mean()) for k, x in errors.items() if k != "G2"},
        "changed_vs_fixed": int((actions["G2"] != actions["fixed_selector"]).sum()),
    }
    other = errors["fixed_selector"]
    if primary:
        outcome["G2_vs_fixed"] = difference(other, g2)
        outcome["by_category"] = {}
        for key in sorted({e.category for e in batch}):
            take = np.array([e.category == key for e in batch])
            outcome["by_category"][key] = {
                "groups": int(take.sum()),
                "changed": int((actions["G2"][take] != actions["fixed_selector"][take]).sum()),
                "G2_reduction": number((other[take] - g2[take]).mean()),
                "fixed_above_five": int((other[take] - held[take, ..., 0] > 5).sum()),
                "G2_above_five": int((g2[take] - held[take, ..., 0] > 5).sum()),
            }
    return outcome


def score(data: Path, cfg: Record, main: Record, sealed: Record) -> Record:
    require(
        sealed["main"] == fingerprint(main) and sealed["configuration"] == fingerprint(cfg),
        "Unmatched protocols",
    )
    result: Record = {"choices": fingerprint(sealed), "primary_diagnostic": PRIMARY, "panels": {}}
    for freq in ("Quarterly", "Yearly", "Monthly"):
        batch, info = audit_groups(data, freq)
        require(info == main["panels"][freq]["info"], "Assignments changed")
        audit = panel(data, freq, batch, tuple(EXECUTOR), feedback=False)
        for actor, held in audit.items():
            tag = f"{freq}/{actor}"
            full = sealed["choices"][tag]
            require(set(full) <= {str(i) for i in range(len(EDITS))}, "Invalid edit")
            table = np.array(list(map(int, full))).reshape(len(batch), len(GRID), len(TARGETS))
            original = decode(main["panels"][freq]["actions"][actor], len(batch))
            sheet = {}
            for budget in BUDGETS:
                choices = plans_for(cfg["settings"][budget], batch, table)
                choices.update(uniform_G2=original["G2"], Com=original["Com"])
                sheet[budget] = summary(batch, choices, held, tag == PRIMARY)
            result["panels"][tag] = sheet
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("main", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--expect", required=True)
    parser.add_argument("--actions", required=True)
    parser.add_argument("--sealed", type=Path)
    parser.add_argument("--digest")
    opts = parser.parse_args()
    configuration, base = load(opts.config), load(opts.main)
    require(
        fingerprint(configuration) == opts.expect and fingerprint(base) == opts.actions,
        "Unexpected panels",
    )
    require(
        configuration["original"] == base["freeze"]
        and configuration == contextual(opts.data, opts.frozen, base["freeze"]),
        "Changes to rule or history",
    )
    if opts.sealed is None:
        require(not opts.digest, "Supply the choice file to score")
        output = seal(opts.data, opts.frozen, configuration, base)
    else:
        locked = load(opts.sealed)
        require(fingerprint(locked) == opts.digest, "Missing or changed commitments")
        output = score(opts.data, configuration, base, locked)
    save(opts.destination, output)
    print(fingerprint(output))
