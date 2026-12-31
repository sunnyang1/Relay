from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from change import locked, paired
from domain import DEPTH, HORIZONS, N_WORDS, SIGMA, Machine, Read, encoded, paths
from evidence import Evidence, estimate
from study import BASE, OUT, inspect
from world import score

SEEDS = {"choice1": 311047, "choice2": 487123}
NAMES = ("direct", "eligible", "spread", "random")
LOCK = OUT / "pairs-lock.json"


def machine(obj):
    return Machine(tuple(map(tuple, obj["edges"])), tuple(obj["levels"]))


def menu(old, proposal, rng):
    same = paths(old.edges, DEPTH)
    means = proposal.values(DEPTH)
    i, j = np.triu_indices(N_WORDS, 1)
    keep = (same[i] == same[j]) & ((means[i] > 0) != (means[j] > 0))
    i, j = i[keep], j[keep]
    if not len(i):
        return 0, {}
    pairs = np.column_stack(
        [np.where(means[i] > 0, i, j), np.where(means[i] > 0, j, i)]
    )
    ix = rng.integers(len(i), size=17)
    return len(i), {
        "eligible": np.repeat(pairs[ix[:1]], 16, axis=0),
        "spread": pairs[ix[1:]],
    }


def measure(key):
    root, number = key
    r = paired(key)
    old = machine(r["old"])
    s = r["split"]
    prop = machine(s["proposal"])
    options, choices = menu(old, prop, np.random.default_rng([root, number, 942]))
    direction = s["direct"]
    direct = np.tile([encoded(direction["high"]), encoded(direction["low"])], (16, 1))
    choices["direct"] = direct
    truth = machine(s["truth"])
    vals = truth.values(max(HORIZONS))
    errors = np.asarray(direction["readings"]) - vals[direct]
    noise = np.random.default_rng(np.random.SeedSequence([root, number]).spawn(6)[4])
    np.testing.assert_allclose(
        errors, noise.standard_normal((16, 2)) * SIGMA, rtol=0, atol=1e-14
    )
    observed = tuple(Read(i, y) for i, y in s["log"])
    decisions = {}
    for method in NAMES:
        if method == "random":
            q = s["random"]
            pairs = np.tile([encoded(q["high"]), encoded(q["low"])], (16, 1))
            eligible = q["eligible"]
        else:
            pairs = choices.get(method, direct)
            eligible = bool(options)
        readings = vals[pairs] + errors
        wins = int(np.count_nonzero(readings[:, 0] > readings[:, 1]))
        accept = eligible and wins >= 14
        extra = tuple(
            Read(int(idx), float(y)) for idx, y in zip(pairs.ravel(), readings.ravel())
        )
        _, new = estimate(
            prop.edges if accept else old.edges, Evidence.from_log(observed + extra)
        )
        check = inspect(truth, new)
        decision = {
            "wins": wins,
            "accept": accept,
            "bad": accept and not check["exact"],
            "pairs": pairs.tolist(),
            **check,
            **score(vals, new.values(max(HORIZONS))),
        }
        if method in ("direct", "random") and (wins, accept, check["exact"]) != (
            s[method]["wins"],
            s[method]["accept"],
            s["outcomes"][method]["exact"],
        ):
            raise ValueError("inconsistent shared record")
        decisions[method] = decision
    correct = inspect(truth, prop)["exact"]
    if correct and options and len({decisions[k]["wins"] for k in NAMES[:3]}) != 1:
        raise ValueError("equal power prediction violated")
    return {
        "id": number,
        "old": r["old"],
        "truth": s["truth"],
        "initial": s["proposal"],
        "log": s["log"],
        "errors": errors.tolist(),
        "correct": correct,
        "eligible_pairs": options,
        "decisions": decisions,
    }


def summarize(rows, root):
    correct = [r for r in rows if r["correct"]]
    result = {
        "n": len(rows),
        "initially_correct": len(correct),
        "correct_no_pair": sum(not r["eligible_pairs"] for r in correct),
        "no_pair": sum(not r["eligible_pairs"] for r in rows),
    }
    idx = np.random.default_rng([root, 790]).integers(
        len(rows), size=(20000, len(rows))
    )
    for key in NAMES:
        methods = {}
        for metric in ("accept", "exact", "bad", "mse", "regret"):
            vals = np.array([r["decisions"][key][metric] for r in rows], dtype=float)
            diff = vals - np.array(
                [r["decisions"]["direct"][metric] for r in rows], dtype=float
            )
            methods[metric] = {
                "value": float(vals.mean())
                if metric in ("mse", "regret")
                else int(vals.sum()),
                "diff": float(diff.mean()),
                "diff_ci": np.quantile(diff[idx].mean(axis=1), [0.025, 0.975]).tolist(),
            }
        result[key] = methods
    return result


def pin():
    locked()
    return {
        k: hashlib.sha256((BASE / k).read_bytes()).hexdigest()
        for k in ("evidence/change-lock.json", "PAIR-PLAN.zh-CN.md", "pairing.py")
    }


def run(key, jobs, verify):
    if json.loads(LOCK.read_text(encoding="utf8")) != pin():
        raise ValueError("paired analysis was changed")
    path = OUT / (key + ".jsonl.gz")
    report = OUT / (key + ".json")
    if not verify and (path.exists() or report.exists()):
        raise FileExistsError("use --verify to reproduce")
    root = SEEDS[key]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(measure, ((root, i) for i in range(128))))
    raw = "".join(
        json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows
    ).encode("utf8")
    stats = summarize(rows, root)
    stats["raw_digest"] = hashlib.sha256(raw).hexdigest()
    if verify:
        if raw != gzip.decompress(path.read_bytes()) or stats != json.loads(
            report.read_text(encoding="utf8")
        ):
            raise ValueError("replay mismatch")
        print("verified", key)
    else:
        path.write_bytes(gzip.compress(raw, compresslevel=5, mtime=0))
        report.write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf8")
    print(key, stats["initially_correct"], stats["correct_no_pair"], stats["no_pair"])
    for m in NAMES:
        print(
            m,
            *[round(v["value"], 5) for v in stats[m].values()],
            stats[m]["bad"]["diff_ci"],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=(*SEEDS, "lock"))
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--jobs", type=int, default=4)
    flags = cli.parse_args()
    if flags.stage == "lock":
        with LOCK.open("x", encoding="utf8") as dest:
            json.dump(pin(), dest, indent=2)
    else:
        run(flags.stage, flags.jobs, flags.verify)
