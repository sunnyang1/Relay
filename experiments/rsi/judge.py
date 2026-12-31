"""Fixed out-of-sample judge. All plans must be frozen before evaluating losses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from adl_lite.experience.records import fingerprint

from .archive import Record, load, recover, require, save, selected
from .audit import ARMS, audit_groups, decode
from .m4 import EDITS, EXECUTOR, HORIZON, TARGETS, TEST, Episode, panel

SEED = 20261226
REPLICATES = 10_000
PRIMARY = "Quarterly/C"
RIVALS = ("G0", "G1", "pooled", "fixed_half", "history_only", "Com", "unchanged")


def number(value: float) -> float:
    return round(float(value), 9)


def interval(batch: tuple[Episode, ...], change: np.ndarray) -> Record:
    """Keep all targets and all test series together in a resampled group."""
    require(change.shape == (len(batch),), "Unexpected unit of resampling")
    categories = sorted({e.category for e in batch})
    rng = np.random.default_rng(SEED)
    draws = np.zeros(REPLICATES)
    by_category = {}
    for category in categories:
        take = np.array([e.category == category for e in batch])
        values = change[take]
        by_category[category] = {"n": len(values), "mean": number(values.mean())}
        for first in range(0, REPLICATES, 250):
            indices = rng.integers(len(values), size=(250, len(values)))
            draws[first : first + 250] += values[indices].sum(axis=1)
    lo, hi = np.percentile(draws / len(batch), [2.5, 97.5])
    return {"low": number(lo), "high": number(hi), "categories": by_category}


def difference(control: np.ndarray, proposed: np.ndarray) -> Record:
    change = control - proposed
    # Ignore sub-nanopoint arithmetic noise in counts of better/worse cases.
    fixed, broken = int((change > 1e-9).sum()), int((change < -1e-9).sum())
    return {
        "mean_reduction": number(change.mean()),
        "by_target": {name: number(change[:, i, :].mean()) for i, name in enumerate(TARGETS)},
        "improved": fixed,
        "worsened": broken,
        "unchanged": int(change.size - fixed - broken),
        "double_loss": number((change + np.minimum(0, change)).mean()),
    }


def evaluate(
    batch: tuple[Episode, ...], actions: dict[str, np.ndarray], losses: np.ndarray, primary: bool
) -> Record:
    require(set(actions) == set(ARMS), "Panel is incomplete")
    require(losses.shape == (len(batch), len(TARGETS), TEST, len(EDITS)), "Incomplete scores")
    require(
        bool(np.isfinite(losses).all()) and bool(((0 <= losses) & (losses <= 200)).all()),
        "Invalid loss",
    )
    require(
        bool((actions["unchanged"] == 0).all()) and bool((actions["Com"] == 2).all()),
        "Fixed control changed",
    )
    scores = {k: selected(losses, actions[k]) for k in ARMS}
    start = scores["unchanged"]
    tab: Record = {}
    for k, value in scores.items():
        tab[k] = {
            "smape": number(value.mean()),
            "harm_above_5": int((value - start > 5).sum()),
            "harm_percent": number((value - start > 5).mean() * 100),
            "operations": dict(
                zip(
                    EDITS,
                    np.bincount(actions[k].ravel(), minlength=len(EDITS)).tolist(),
                    strict=True,
                )
            ),
            "vs_start": difference(start, value),
        }
    compared = {
        k: {
            **difference(scores[k], scores["G2"]),
            "different_operations": int((actions[k] != actions["G2"]).sum()),
        }
        for k in ARMS
        if k != "G2"
    }
    result = {
        "groups": len(batch),
        "unique_test_series": len(batch) * TEST,
        "paired_positions": int(start.size),
        "methods": tab,
        "G2_vs": compared,
        "joint_history_and_rule_change": difference(scores["G1_A_archive"], scores["G2"]),
        "archive_only_at_G1": difference(scores["G1_A_archive"], scores["G1"]),
        "rule_only_at_A_archive": difference(scores["G1_A_archive"], scores["G2_A_archive"]),
    }
    if primary:
        delta = (scores["fixed_selector"] - scores["G2"]).mean(axis=(1, 2))
        ci = interval(batch, delta)
        checks = {
            "recursive_margin_at_least_0.05": bool(delta.mean() >= 0.05),
            "interval_above_zero": ci["low"] > 0,
            "no_more_harm_above_5": tab["G2"]["harm_above_5"]
            <= tab["fixed_selector"]["harm_above_5"],
            **{f"ahead_of_{k}": compared[k]["mean_reduction"] > 0 for k in RIVALS},
        }
        result["primary"] = {
            "interval": ci,
            "checks": checks,
            "prioritize_pilot": all(checks.values()),
            "same_choices": compared["fixed_selector"]["different_operations"] == 0,
        }
    return result


def run(data: Path, folder: Path, expected: str, plans: Path, expected_choices: str) -> Record:
    locked, _ = recover(folder, expected)
    package = load(plans)
    require(
        fingerprint(package) == expected_choices and package["freeze"] == expected,
        "Unrecognized proposals",
    )
    require(set(package["panels"]) == set(HORIZON), "Wrong holdout")
    result: Record = {
        "schema": "relay-rsi-01/results/1",
        "freeze": expected,
        "actions": expected_choices,
        "editors": locked["names"],
        "primary": PRIMARY,
        "seed": SEED,
        "draws": REPLICATES,
        "panels": {},
        "budget": {},
        "automatic_activation": False,
        "new_model_calls": 0,
        "net_savings": None,
    }
    for freq in ("Quarterly", "Yearly", "Monthly"):
        batch, info = audit_groups(data, freq)
        proposed = package["panels"][freq]
        require(
            info == proposed["info"] and set(proposed["actions"]) == set(EXECUTOR),
            "Different series or actors",
        )
        result["budget"][freq] = info
        actions = {key: decode(choice, len(batch)) for key, choice in proposed["actions"].items()}
        audit = panel(data, freq, batch, tuple(EXECUTOR), feedback=False)
        for actor, values in audit.items():
            tag = f"{freq}/{actor}"
            result["panels"][tag] = evaluate(batch, actions[actor], values, tag == PRIMARY)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("plans", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--expect", required=True)
    parser.add_argument("--choices", required=True)
    args = parser.parse_args()
    results = run(args.data, args.folder, args.expect, args.plans, args.choices)
    save(args.destination, results)
    first = results["panels"][PRIMARY]
    print(first["G2_vs"]["fixed_selector"])
    print(first["primary"])
