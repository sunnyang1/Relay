"""Independent outcome arithmetic for sealed RSI choices. Does not fit or rank editors.

Rebuild groups from source IDs. Reuse the checked archive decoders only, then
calculate the seven loss curves directly and compare each recorded arm. The
reported frequencies and contrasts stay fixed even when error increases.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.rsi.m4 import extract
from experiments.rsi.source import checked
from experiments.rsi_transfer.inputs import read_archive, verify

BASE = Path(__file__).parent
ORIGINAL = {"A": "ETS", "B": "RNN", "C": "Theta"}
NEW = {"D": "ARIMA", "E": "MLP"}
STEPS = {"Monthly": 18, "Quarterly": 8, "Yearly": 6, "Daily": 14, "Weekly": 13, "Hourly": 48}


def record(which: str, name: str):
    p = BASE / ("rsi" + which) / "results" / name
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def evaluation_ids(root: Path, freq: str) -> list[str]:
    source = checked("M4-info.csv", (root / "M4-info.csv").read_bytes())
    ids: dict[str, list[str]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(source.decode("utf-8-sig"))):
        if row["SP"] == freq:
            ids[row["category"]].append(row["M4id"])
    result = []
    for name in sorted(ids):
        ordered = sorted(
            ids[name], key=lambda i: hashlib.sha256(("relay-rsi-01/" + i).encode()).hexdigest()
        )
        # Final 16 rows from a complete block. Monthly audit is every fourth block.
        first, step = (80, 96) if freq == "Monthly" else (8, 24)
        for start in range(first, len(ordered) - 15, step):
            result.extend(ordered[start : start + 16])
    if len(set(result)) != len(result):
        raise ValueError("Duplicate source")
    return result


def matrix(raw: bytes, ids: list[str], steps: int) -> np.ndarray:
    wanted = set(ids)
    rows = {}
    for row in csv.reader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig")):
        if row and row[0] in wanted:
            if row[0] in rows:
                raise ValueError("Duplicate prediction")
            rows[row[0]] = row[1 : steps + 1]
    x = np.array([rows[key] for key in ids], dtype=np.float64)
    if not np.isfinite(x).all() or x.shape != (len(ids), steps):
        raise ValueError("Incomplete forecast or actual")
    return x


def curves(y: np.ndarray, m: np.ndarray, c: np.ndarray, n: np.ndarray) -> np.ndarray:
    half = m * 0.5 + c * 0.5
    middle = np.sort(np.stack((m, n, c)), axis=0)[1]

    def loss(v):
        base = 0.5 * np.abs(y) + 0.5 * np.abs(v)
        ratio = np.abs(y - v) / np.where(base == 0, 1, base)
        return 100 * ratio.mean(axis=1)

    common = [loss(v) for v in (m, c, n, half, middle)]
    return np.stack(
        [
            np.column_stack([loss(x), *common, loss((x + middle) * 0.5)]).reshape(-1, 16, 7)
            for x in (m, c, half)
        ],
        axis=1,
    )


def select(rows: np.ndarray, actions: np.ndarray) -> np.ndarray:
    order = np.arange(len(rows))[:, None]
    return np.asarray(rows.transpose(0, 1, 3, 2)[order, np.arange(3), actions])


def digits(text: str, shape: tuple[int, ...]) -> np.ndarray:
    actions = np.frombuffer(text.encode("ascii"), dtype=np.uint8) - ord("0")
    if (actions > 6).any():
        raise ValueError("Unknown instruction")
    return actions.reshape(shape)


def review(root: Path) -> dict:
    plans = record("", "actions.json.gz")["panels"]
    scores = record("", "scores.json")["panels"]
    contextual = record("_context", "actions.json.gz")["choices"]
    settings = record("_context", "config.json")["settings"]
    alternate = record("_context", "scores.json")["panels"]
    portable = record("_transfer", "plans.json.gz")["frequency"]
    after = record("_transfer", "scores.json")["results"]
    total = 0
    compared = 0
    peak = 0.0
    all_ids: set[str] = set()
    sizes = {}
    gap = {}
    metadata = checked("M4-info.csv", (root / "M4-info.csv").read_bytes())
    lookup = {
        r["M4id"]: r["category"] for r in csv.DictReader(io.StringIO(metadata.decode("utf-8-sig")))
    }

    def check(actual: np.ndarray, expected: float, count: int):
        nonlocal compared, peak
        diff = abs(float(actual.mean()) - expected)
        if diff > 1e-8 or int((actual - initial > 5).sum()) != count:
            raise ValueError(f"Mismatch in {freq}/{actor}, margin {diff}")
        peak = max(peak, diff)
        compared += 1

    for freq, steps in STEPS.items():
        ids = evaluation_ids(root, freq)
        if all_ids.intersection(ids):
            raise ValueError("Overlapping frequency panels")
        all_ids.update(ids)
        sizes[freq] = len(ids)
        main = freq in plans
        name = freq + "-test.csv"
        raw = (checked if main else verify)(name, (root / name).read_bytes())
        y = matrix(raw, ids, steps)
        c = matrix(extract(root / "submission-Com.rar"), ids, steps)
        n = matrix(extract(root / "submission-Naive2.rar"), ids, steps)
        for actor, source in (ORIGINAL if main else NEW).items():
            raw = (extract if main else read_archive)(root / f"submission-{source}.rar")
            rows = curves(y, matrix(raw, ids, steps), c, n)
            initial = rows[..., 0]
            total += rows.shape[0] * 3 * 16
            tag = f"{freq}/{actor}"
            if main:
                observations = {}
                for arm, string in plans[freq]["actions"][actor].items():
                    observed = select(rows, digits(string, (-1, 3)))
                    ref = scores[tag]["methods"][arm]
                    check(observed, ref["smape"], ref["harm_above_5"])
                    observations[arm] = observed
                gap[tag] = round(
                    float((observations["G2_A_archive"] - observations["G2"]).mean()), 9
                )
                lib = digits(contextual[tag], (-1, 15, 3))
                for budget, by_category in settings.items():
                    result = alternate[tag][budget]
                    for arm in result["mean_smape"]:
                        if arm in ("Com", "uniform_G2"):
                            observed = observations["Com" if arm == "Com" else "G2"]
                        else:
                            methods = [
                                by_category[lookup[key]]["selectors"][arm] for key in ids[::16]
                            ]
                            observed = select(rows, lib[np.arange(len(lib)), methods, :])
                        check(observed, result["mean_smape"][arm], result["above_five"][arm])
            else:
                ref = after[freq]["actors"][actor]
                for arm, actions in portable[freq]["actors"][actor]["choices"].items():
                    check(select(rows, np.array(actions)), ref["loss"][arm], ref["severe"][arm])
        print(freq, len(ids), compared, flush=True)
    if compared != 408 or len(all_ids) != 42432:
        raise ValueError(f"Unexpected coverage {compared}, {len(all_ids)}")
    return {
        "scored_arms": compared,
        "unique_held_series": len(all_ids),
        "per_frequency": sizes,
        "positions_before_arm_reuse": total,
        "max_absolute_error": round(peak, 14),
        "harm_counts_match": True,
        "change_from_adding_B": gap,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("result", type=Path)
    opts = cli.parse_args()
    result = review(opts.root)
    with opts.result.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, sort_keys=True, indent=2)
        out.write("\n")
