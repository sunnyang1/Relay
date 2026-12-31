from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from statistics import mean, median

import numpy as np

from analysis import wilson
from change import locked, splits
from domain import DEPTH, HORIZONS, SIGMA, encoded, paths, word
from induce import ideal
from study import BASE, OUT, inspect
from watch import BUDGET, Contrast, first_crossing, questions, repair
from world import draw, score

SPAN = 4500
RUNS = {"debug": (1783, 3), "online1": (214723, 128), "online2": (581609, 128)}
NULL = ("stable", "noise", "gain")
CHANGED = ("split", "jump")
LOCK = OUT / "watch-lock.json"


def random_pairs(old, gen):
    left, right = np.triu_indices(255, k=1)
    states = paths(old.edges, 7)
    indices = np.flatnonzero(states[left] == states[right])
    return [
        Contrast(word(int(left[i])), word(int(right[i])), "")
        for i in gen.choice(indices, 75, replace=False)
    ]


def monitor(menu, before, after, elapsed, sd, noise):
    indices = np.array([[encoded(s) for s in q.pair()] for q in menu])
    old, new = before.values(7), after.values(7)
    scheduled = indices[np.arange(SPAN) % len(menu)]
    y = np.empty_like(noise)
    y[:elapsed] = old[scheduled[:elapsed]] + SIGMA * noise[:elapsed]
    y[elapsed:] = new[scheduled[elapsed:]] + sd * noise[elapsed:]
    bits = y[:, 0] > y[:, 1]
    trigger = first_crossing(iter(bits), len(menu))
    consumed = trigger or SPAN
    return {
        "alarm": trigger,
        "comparisons": np.packbits(bits[:consumed]).tobytes().hex(),
        "digest": hashlib.sha256(y[:consumed].astype("<f8").tobytes()).hexdigest(),
        "contrasts": int(sum(new[i] != new[j] for i, j in indices)),
    }


def evaluate(old, new, elapsed, sd, menu, random_menu, pair_noise, keep_noise):
    run = monitor(menu, old, new, elapsed, sd, pair_noise)
    alarm = run["alarm"]
    model = old
    reason = "silent"
    reads = {}
    if alarm:
        live, scale = (new, sd) if alarm > elapsed else (old, SIGMA)
        stream = iter(keep_noise)

        def measure(s):
            return float(live.output(s) + scale * next(stream))

        model, reason, table = repair(old, menu[(alarm - 1) % len(menu)], measure)
        reads = table.reads
    truth = new.values(max(HORIZONS))
    if random_menu:
        run["random"] = monitor(random_menu, old, new, elapsed, sd, pair_noise)
    return {
        **run,
        "truth": asdict(new),
        "action": reason,
        "reads": reads,
        "model": asdict(model),
        **inspect(new, model),
        **score(truth, model.values(max(HORIZONS))),
        "old_regret": score(truth, old.values(max(HORIZONS)))["regret"],
    }


def sample(job):
    root, i = job
    seeds = np.random.SeedSequence([root, i]).spawn(7)
    machines, edit, jump, switch, pick, sensor, extra = map(
        np.random.default_rng, seeds
    )
    while True:
        start = draw(4, machines)
        old = ideal((start.values(DEPTH) > 0).astype("u1").tobytes())
        choices = list(splits(old))
        if choices:
            break
    mutation = choices[int(edit.integers(len(choices)))]
    gain = edit.permutation([0.45, 0.45, 1.55, 1.55])
    scaled = replace(old, levels=tuple((np.asarray(old.levels) * gain).tolist()))
    elapsed = int(switch.integers(225, 1125))
    menu = questions(old)
    others = random_pairs(old, pick)
    pairs = sensor.standard_normal((SPAN, 2))
    check = extra.standard_normal(BUDGET)
    result = {
        "id": i,
        "old": asdict(old),
        "before": elapsed,
        "random_pair_list": [q.pair() for q in others],
    }
    for name, new in zip(NULL + CHANGED, (old, old, scaled, mutation, draw(5, jump))):
        result[name] = evaluate(
            old,
            new,
            elapsed,
            1.35 if name == "noise" else SIGMA,
            menu,
            others if name in CHANGED else None,
            pairs,
            check,
        )
    return result


def detection(rows, name, random):
    data = [r[name]["random"] if random else r[name] for r in rows]
    delay = [
        v["alarm"] - row["before"]
        for v, row in zip(data, rows)
        if v["alarm"] is not None and v["alarm"] > row["before"]
    ]
    return {
        "early": sum(
            (v["alarm"] or SPAN + 1) <= row["before"] for v, row in zip(data, rows)
        ),
        "silent": sum(v["alarm"] is None for v in data),
        "timely": len(delay),
        "delay_median_pairs": median(delay) if delay else None,
        "without_contrast": sum(v["contrasts"] == 0 for v in data),
        "mean_monitor_readings": mean(2 * (v["alarm"] or SPAN) for v in data),
    }


def summarize(rows):
    report = {}
    for name in NULL + CHANGED:
        samples = [r[name] for r in rows]
        timely = [
            s for s, r in zip(samples, rows) if s["alarm"] and s["alarm"] > r["before"]
        ]
        changed = [s for s in timely if s["action"] == "revised"]
        passed = sum(s["exact"] for s in changed)
        alarms = sum(s["alarm"] is not None for s in samples)
        costs = [sum(map(len, s["reads"].values())) for s in samples]
        rate = wilson(passed if name in CHANGED else alarms, len(rows))
        part = {
            **detection(rows, name, False),
            "alarms": alarms,
            "all_revisions": sum(s["action"] == "revised" for s in samples),
            "post_abstain": len(timely) - len(changed),
            "post_wrong": len(changed) - passed,
            "success": passed,
            "criterion": rate,
            "pass": rate["low"] > 0.8 if name in CHANGED else rate["high"] < 0.08,
            "mean_recheck": mean(costs),
            "mean_if_triggered": sum(costs) / alarms if alarms else None,
            "max_recheck": max(costs),
            "mean_old_regret": mean(s["old_regret"] for s in samples),
            "mean_final_regret": mean(s["regret"] for s in samples),
        }
        if name in CHANGED:
            part["random"] = detection(rows, name, True)
        report[name] = part
    return report


def fingerprint():
    locked()
    return {
        name: hashlib.sha256((BASE / name).read_bytes()).hexdigest()
        for name in (
            "evidence/change-lock.json",
            "WATCH-PLAN.zh-CN.md",
            "watch.py",
            "streams.py",
            "test_watch.py",
            "streamaudit.py",
        )
    }


def check_lock():
    if fingerprint() != json.loads(LOCK.read_bytes()):
        raise ValueError("monitor protocol mismatch")


def run(label, jobs, verify):
    from streamaudit import audit

    if label != "debug":
        check_lock()
    root, n = RUNS[label]
    path = OUT / (label + ".jsonl.gz")
    result = OUT / (label + ".json")
    if not verify and label != "debug" and (path.exists() or result.exists()):
        raise FileExistsError("use --verify")
    tasks = [(root, i) for i in range(n)]
    if jobs == 1:
        records = list(map(sample, tasks))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            records = list(pool.map(sample, tasks))
    raw = b"".join(
        (json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n").encode()
        for rec in records
    )
    summary = {"digest": hashlib.sha256(raw).hexdigest(), "results": summarize(records)}
    audit(list(map(json.loads, raw.splitlines())))
    if label != "debug":
        check_lock()
    if verify:
        if gzip.decompress(path.read_bytes()) != raw or summary != json.loads(
            result.read_bytes()
        ):
            raise ValueError("stream replay differs")
    else:
        path.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
        result.write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf8"
        )
    for name, v in summary["results"].items():
        print(
            label,
            name,
            "alarms",
            v["alarms"],
            "correct",
            v["success"],
            "pass",
            v["pass"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=(*RUNS, "lock"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "lock":
        with LOCK.open("x", encoding="utf8") as f:
            json.dump(fingerprint(), f, indent=2)
    else:
        run(args.stage, args.jobs, args.verify)
