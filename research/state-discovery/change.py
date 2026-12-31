from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from time import perf_counter

import numpy as np

from analysis import wilson
from catalog import library
from domain import DEPTH, HORIZONS, N_WORDS, SIGMA, Machine, Read, paths, word
from evidence import Evidence, ask, estimate
from induce import discover, ideal
from study import BASE, OUT, explain, frozen, inspect
from world import Trial, draw, minimal, score

CASES = ("stable", "noise", "gain", "split")
BATCHES = {"dev": (523, 3), "switch1": (630817, 128), "switch2": (942137, 128)}
CHECK = OUT / "change-lock.json"


def splits(old):
    n = len(old.edges)
    for i, row in enumerate(old.edges):
        for a, q in enumerate(row):
            for b in range(2):
                for target in range(n + 1):
                    if target == old.edges[q][b]:
                        continue
                    edges = list(map(list, old.edges))
                    edges.append(list(old.edges[q]))
                    edges[i][a] = n
                    edges[n][b] = target
                    new = Machine(
                        tuple(map(tuple, edges)), (*old.levels, old.levels[q])
                    )
                    if minimal(new):
                        yield new


@dataclass(frozen=True)
class Question:
    high: int
    low: int
    eligible: bool

    def confirm(self, readings):
        if len(readings) != 16:
            raise ValueError("exactly 16 fresh pairs required")
        wins = sum(high > low for high, low in readings)
        return {
            "high": word(self.high),
            "low": word(self.low),
            "eligible": self.eligible,
            "readings": readings,
            "wins": wins,
            "accept": bool(self.eligible and wins >= 14),
        }


def questions(old, model, rng):
    states = paths(old.edges, DEPTH)
    predicted = model.values(DEPTH)
    i, j = np.triu_indices(N_WORDS, k=1)
    same = states[i] == states[j]
    i, j = i[same], j[same]
    delta = predicted[i] - predicted[j]
    eligible = (predicted[i] > 0) != (predicted[j] > 0)

    def at(idx):
        a, b = int(i[idx]), int(j[idx])
        if delta[idx] < 0:
            a, b = b, a
        return Question(a, b, bool(eligible[idx]))

    direct = int(np.argmax(np.where(eligible, np.abs(delta), -1.0)))
    return at(direct), at(int(rng.integers(len(i))))


def probe(question, signal, noise):
    i, j = question.high, question.low
    readings = (signal[[i, j]] + noise).tolist()
    extra = tuple(Read(k, y) for pair in readings for k, y in zip([i, j], pair))
    return question.confirm(readings), extra


def branch(old, trial, additional, selector):
    log = trial.collect(ask)
    guess = discover(log)
    catalog = library()
    best = catalog.best(*catalog.posterior(Evidence.from_log(log)))
    q1, q2 = questions(old, guess.model, selector)
    truth = trial.truth
    values = truth.values(max(HORIZONS))
    directed, more = probe(q1, values, additional)
    random, other = probe(q2, values, additional)
    common = Evidence.from_log(log + more)
    control = Evidence.from_log(log + other)
    methods = {
        "old": old.edges,
        "unconditional": guess.model.edges,
        "fixed": best.edges,
        "direct": guess.model.edges if directed["accept"] else old.edges,
        "random": guess.model.edges if random["accept"] else old.edges,
    }
    outcomes = {}
    for name, edges in methods.items():
        _, fit = estimate(edges, control if name == "random" else common)
        result = score(values, fit.values(max(HORIZONS)))
        outcomes[name] = {**result, **inspect(truth, fit), "model": asdict(fit)}
    return {
        "truth": asdict(truth),
        "log": [[r.index, r.y] for r in log],
        "proposal": explain(guess),
        "direct": directed,
        "random": random,
        "outcomes": outcomes,
    }


def paired(key):
    root, i = key
    seeds = np.random.SeedSequence([root, i]).spawn(6)
    machines, edit, sensor, order, extra = map(np.random.default_rng, seeds[:5])
    rejected = 0
    while True:
        original = draw(4, machines)
        old = ideal((original.values(DEPTH) > 0).astype("u1").tobytes())
        if old is None or len(old.edges) != 4:
            raise ValueError("invalid initial model")
        choices = list(splits(old))
        if choices:
            break
        rejected += 1
    changed = choices[int(edit.integers(len(choices)))]
    gain = edit.permutation([0.45, 0.45, 1.55, 1.55])
    scaled = replace(old, levels=tuple((np.asarray(old.levels) * gain).tolist()))
    schedule = np.stack([order.permutation(N_WORDS) for _ in range(3)])
    errors = sensor.standard_normal((N_WORDS, 381))
    validation = extra.standard_normal((16, 2))
    record = {"id": i, "redraws": rejected, "old": asdict(old)}
    for name, truth in zip(CASES, (old, old, scaled, changed)):
        sd = 1.35 if name == "noise" else SIGMA
        trial = Trial(truth, errors * (sd / SIGMA), schedule, False)
        record[name] = branch(
            old, trial, validation * sd, np.random.default_rng(seeds[5])
        )
    return record


def summarize(records, root):
    def rate(flags):
        return wilson(sum(flags), len(records))

    detail = {}
    for case in CASES:
        rows = [r[case] for r in records]
        info = {}
        for m in ("direct", "random", "old", "unconditional", "fixed"):
            results = [r["outcomes"][m] for r in rows]
            info[m] = {
                "exact": rate([s["exact"] for s in results]),
                "mse": float(np.mean([s["mse"] for s in results])),
                "regret": float(np.mean([s["regret"] for s in results])),
            }
            if m in ("direct", "random"):
                info[m]["accepted"] = rate([r[m]["accept"] for r in rows])
                info[m]["asked"] = sum(r[m]["eligible"] for r in rows)
                info[m]["accepted_exact"] = rate(
                    [r[m]["accept"] and r["outcomes"][m]["exact"] for r in rows]
                )
        detail[case] = info
    split = [r["split"]["outcomes"] for r in records]
    idx = np.random.default_rng([root, 4567]).integers(
        len(split), size=(20000, len(split))
    )
    tests = []
    for control, metric in (
        ("old", "mse"),
        ("old", "regret"),
        ("fixed", "mse"),
        ("fixed", "regret"),
        ("random", "exact"),
    ):
        sign = -1 if metric == "exact" else 1
        difference = np.array(
            [sign * (r[control][metric] - r["direct"][metric]) for r in split]
        )
        boot = difference[idx].mean(axis=1)
        lower = float(np.quantile(boot, 0.01))
        tests.append(
            {
                "control": control,
                "metric": metric,
                "gain": float(difference.mean()),
                "lower": lower,
                "pass": lower > (0.10 if metric == "exact" else 0.01),
            }
        )
    checks = {
        "paired": all(t["pass"] for t in tests),
        "exact": detail["split"]["direct"]["accepted_exact"]["low"] > 0.5,
    }
    for case in CASES[:-1]:
        checks[case] = detail[case]["direct"]["accepted"]["high"] < 0.06
    return {
        "n": len(records),
        "redraws": sum(row["redraws"] for row in records),
        "branches": detail,
        "tests": tests,
        "checks": checks,
    }


def fingerprint():
    frozen()
    return {
        file: hashlib.sha256((BASE / file).read_bytes()).hexdigest()
        for file in (
            "evidence/protocol.json",
            "CHANGE-PLAN.zh-CN.md",
            "change.py",
            "test_change.py",
        )
    }


def locked():
    if (
        not CHECK.exists()
        or json.loads(CHECK.read_text(encoding="utf8")) != fingerprint()
    ):
        raise ValueError("extension not locked")


def run(stage, jobs, verify):
    if stage != "dev":
        locked()
    path = OUT / (stage + ".jsonl.gz")
    report = OUT / (stage + ".json")
    if not verify and stage != "dev" and (path.exists() or report.exists()):
        raise FileExistsError("use --verify to reproduce")
    root, n = BATCHES[stage]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        data = list(pool.map(paired, ((root, i) for i in range(n))))
    raw = "".join(
        json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in data
    ).encode("utf8")
    results = summarize(data, root)
    results["raw_digest"] = hashlib.sha256(raw).hexdigest()
    if stage != "dev":
        locked()
    if verify:
        if raw != gzip.decompress(path.read_bytes()) or results != json.loads(
            report.read_text(encoding="utf8")
        ):
            raise ValueError("extension replay mismatch")
        print("Reproduced both ledgers and statistics")
    else:
        path.write_bytes(gzip.compress(raw, compresslevel=5, mtime=0))
        report.write_text(
            json.dumps(results, indent=2, allow_nan=False), encoding="utf8"
        )
    print(stage, round(perf_counter() - start, 2), results["checks"])
    for case in CASES:
        direct = results["branches"][case]["direct"]
        print(
            case,
            direct["asked"],
            direct["accepted"]["hits"],
            direct["accepted_exact"]["hits"],
        )
    print(results["tests"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=(*BATCHES, "lock"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.stage == "lock":
        with CHECK.open("x", encoding="utf8") as f:
            json.dump(fingerprint(), f, indent=2)
    else:
        run(args.stage, args.jobs, args.verify)
