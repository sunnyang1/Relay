"""The recipient reads aggregate evidence only. Identity and future labels stay outside routing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from adl_lite.experience.records import fingerprint
from experiments.rsi.archive import Record, historical, load, require, save, selected
from experiments.rsi.editor import G0, Editor
from experiments.rsi.judge import difference, interval, number
from experiments.rsi.m4 import EDITS, SUPPORT, TARGETS, TEST, Episode

from .inputs import RANGES, ROLES, batches, values
from .issue import RULE, stamp

BASELINES = ("latest", "old", "current_only", "keep", "Com", "equal", "direct")
POLICY = Editor(0.9, 0)


def read_books(file: Path, expected: str) -> list[Record]:
    packet = load(file)
    require(
        fingerprint(packet) == expected and packet["code"] == stamp(),
        "Unrecognized profile or code",
    )
    require(
        packet["activation"] is False and packet["format"] == "relay-rsi-profiles/1", "Invalid use"
    )
    layers = packet["records"]
    require(len(layers) == 2 and POLICY.name == RULE, "Expected two revisions")
    for gen, row in enumerate(layers, 1):
        require(
            row["deploy"] is False
            and row["generation"] == gen
            and row["rule"] == RULE
            and row["source"]["generation"] == gen
            and len(row["sums"]) == 3 - gen,
            "Wrong generation",
        )
    return [book for row in layers for book in row["sums"]]


def propose(
    local: np.ndarray, batch: tuple[Episode, ...], books: list[Record]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    require(
        local.shape == (len(batch), len(TARGETS), SUPPORT, len(EDITS)),
        "Only eight feedback cases allowed",
    )
    require(
        len(books) == 3 and all(e.category in book for e in batch for book in books),
        "Missing history",
    )
    old = historical(batch, books[:2])
    extra = historical(batch, books[2:])
    latest = historical(batch, books)
    # Estimate the gap to Com on reference cases. Both sides are measured
    # on exactly the same actuals. No name, ranking or executor ID is available.
    gap = (local[:, 0, :, 0] - local[:, 0, :, 2]).mean(axis=1)
    use_new = np.abs(gap - extra[:, 0, 2]) < np.abs(gap - old[:, 0, 2])
    snapshots = POLICY.choose(local, old)
    combined = POLICY.choose(local, latest)
    newer = selected(local, combined).mean(axis=2) < selected(local, snapshots).mean(axis=2)
    shape = local.shape[:2]
    return {
        "profile": np.where(use_new[:, None], combined, snapshots),
        "old": snapshots,
        "latest": combined,
        "current_only": G0.choose(local, latest),
        "keep": np.zeros(shape, dtype=int),
        "Com": np.full(shape, 2, dtype=int),
        "equal": np.full(shape, 4, dtype=int),
        "direct": np.where(newer, combined, snapshots),
    }, use_new


def plan(root: Path, package: Path, expected: str) -> Record:
    books = read_books(package, expected)
    result: Record = {"input": expected, "frequency": {}}
    for freq in RANGES:
        batch, tail = batches(root, freq)
        actions = {}
        for actor, feedback in values(root, freq, batch, feedback=True).items():
            choices, version = propose(feedback, batch, books)
            actions[actor] = {
                "use_latest": version.tolist(),
                "choices": {k: v.tolist() for k, v in choices.items()},
            }
        result["frequency"][freq] = {
            "assignment": fingerprint([e.cases for e in batch]),
            "tail": tail,
            "actors": actions,
        }
    return result


def evaluate(root: Path, planned: Record, expected: str) -> Record:
    require(planned["input"] == expected, "Profiles differ")
    output: Record = {
        "plans": fingerprint(planned),
        "results": {},
        "primary": "Daily",
        "deploy": False,
        "model_calls": 0,
    }
    for freq in RANGES:
        batch, _ = batches(root, freq)
        proposals = planned["frequency"][freq]
        require(
            proposals["assignment"] == fingerprint([e.cases for e in batch])
            and set(proposals["actors"]) == set(ROLES),
            "Wrong panel",
        )
        data = values(root, freq, batch, feedback=False)
        sheets: Record = {}
        group_losses: dict[str, list[np.ndarray]] = {key: [] for key in ("profile", *BASELINES)}
        for actor, losses in data.items():
            row = proposals["actors"][actor]
            actions = {k: np.asarray(v) for k, v in row["choices"].items()}
            require(
                set(actions) == set(group_losses) and len(row["use_latest"]) == len(batch),
                "Missing controls",
            )
            scored = {k: selected(losses, v) for k, v in actions.items()}
            for k, v in scored.items():
                group_losses[k].append(v)
            sheets[actor] = {
                "groups_latest": sum(row["use_latest"]),
                "changed_operations_vs_latest": int(
                    (actions["profile"] != actions["latest"]).sum()
                ),
                "loss": {k: number(v.mean()) for k, v in scored.items()},
                "reduction_vs_latest": difference(scored["latest"], scored["profile"]),
                "severe": {k: int((v - scored["keep"] > 5).sum()) for k, v in scored.items()},
            }
        combined = {k: np.stack(v, axis=1) for k, v in group_losses.items()}
        means = {k: number(v.mean()) for k, v in combined.items()}
        change = (combined["latest"] - combined["profile"]).mean(axis=(1, 2, 3))
        severe = {k: int((v - combined["keep"] > 5).sum()) for k, v in combined.items()}
        result = {
            "groups": len(batch),
            "feedback": len(batch) * SUPPORT,
            "test": len(batch) * TEST,
            "actors": sheets,
            "loss": means,
            "reduction_vs_latest": number(change.mean()),
            "above_five": severe,
            "positions": int(combined["keep"].size),
        }
        if freq == "Daily":
            ci = interval(batch, change)
            checks = {
                "margin_0.05": bool(change.mean() >= 0.05),
                "interval_positive": ci["low"] > 0,
                "both_nonworse": all(
                    s["reduction_vs_latest"]["mean_reduction"] >= 0 for s in sheets.values()
                ),
                "tail": severe["profile"] <= severe["latest"],
                **{f"beat_{k}": means["profile"] < means[k] for k in BASELINES},
            }
            result.update({"interval": ci, "checks": checks, "pilot": all(checks.values())})
        output["results"][freq] = result
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("package", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--expect", required=True)
    cli.add_argument("--plans", type=Path)
    cli.add_argument("--digest")
    args = cli.parse_args()
    if args.plans is None:
        require(not args.digest, "Missing plan file")
        output = plan(args.data, args.package, args.expect)
    else:
        read_books(args.package, args.expect)
        frozen = load(args.plans)
        require(fingerprint(frozen) == args.digest, "Mismatched decisions")
        output = evaluate(args.data, frozen, args.expect)
    save(args.destination, output)
    print(fingerprint(output))
