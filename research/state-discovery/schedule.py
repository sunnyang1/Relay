from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import log
from statistics import mean, median

import numpy as np

from analysis import wilson
from change import splits
from domain import DEPTH, SIGMA, encoded
from induce import ideal
from streams import SPAN, check_lock
from study import BASE, OUT, inspect
from watch import ALPHA, BUDGET, questions, repair
from world import draw

METHODS = ("cycle", "block", "active")
KINDS = ("stable", "split", "jump")
RUNS = {"trial": (6493, 3), "schedule1": (429167, 128), "schedule2": (781199, 128)}
LOCK = OUT / "schedule-lock.json"


class Selector:
    def __init__(self, method, size):
        if method not in METHODS:
            raise ValueError("unknown schedule")
        self.method = method
        self.size = size
        self.next = 0
        self.length = self.positive = 0

    def update(self, bit):
        self.length += 1
        self.positive += int(bit)
        if self.method == "block" and self.length < 32:
            return
        if self.method == "active" and self.length < 50:
            larger = max(self.positive, self.length - self.positive)
            if 19**larger > 10**self.length:
                return
        self.next = (self.next + 1) % self.size
        self.length = self.positive = 0


def monitor(method, size, compare):
    plan = Selector(method, size)
    win, miss = log(1.9), log(0.1)
    limit = log(2 * size / ALPHA)
    up = [float("-inf")] * size
    down = up.copy()
    counts = [0] * size
    logbook = bytearray()
    for t in range(SPAN):
        k = plan.next
        bit = bool(compare(k))
        logbook.append(2 * k + bit)
        counts[k] += 1
        start = -log(counts[k] * (counts[k] + 1))
        up[k] = max(up[k], start) + (win if bit else miss)
        down[k] = max(down[k], start) + (miss if bit else win)
        if max(up[k], down[k]) >= limit:
            return t + 1, logbook.hex()
        plan.update(bit)
    return None, logbook.hex()


def evaluate(method, old, new, elapsed, menu, noise, independent):
    keys = np.array([[encoded(s) for s in q.pair()] for q in menu])
    before = old.values(7)[keys]
    after = new.values(7)[keys]
    tape = iter(enumerate(noise))

    def compare(k):
        t, error = next(tape)
        pair = before[k] if t < elapsed else after[k]
        return pair[0] + error[0] > pair[1] + error[1]

    alarm, trace = monitor(method, len(menu), compare)
    model, status, reads = old, "silent", {}
    if alarm:
        live = new if alarm > elapsed else old
        extra = iter(independent)

        def read(s):
            return float(live.output(s) + next(extra))

        model, status, table = repair(old, menu[int(trace[-2:], 16) // 2], read)
        reads = table.reads
    return {
        "alarm": alarm,
        "trace": trace,
        "model": asdict(model),
        "reads": reads,
        "action": status,
        **inspect(new, model),
    }


def sample(arg):
    root, i = arg
    machines, edit, new, time, sensor, extra = map(
        np.random.default_rng, np.random.SeedSequence([root, i]).spawn(6)
    )
    while True:
        old = ideal((draw(4, machines).values(DEPTH) > 0).astype("u1").tobytes())
        choices = list(splits(old))
        if choices:
            break
    mutation = choices[int(edit.integers(len(choices)))]
    elapsed = int(time.integers(225, 1125))
    menu = questions(old)
    noise = SIGMA * sensor.standard_normal((SPAN, 2))
    independent = SIGMA * extra.standard_normal(BUDGET)
    record = {"id": i, "old": asdict(old), "before": elapsed}
    for name, device in zip(KINDS, (old, mutation, draw(5, new))):
        record[name] = {"truth": asdict(device)}
        for method in METHODS:
            record[name][method] = evaluate(
                method, old, device, elapsed, menu, noise, independent
            )
    return record


def timing(s, before):
    when = s["alarm"]
    n = sum(map(len, s["reads"].values()))
    total = 2 * (when or SPAN) + n
    timely = bool(when and when > before)
    event = timely and s["action"] == "revised" and s["exact"]
    return {
        "delay": when - before if timely else None,
        "recheck": n,
        "total": total,
        "done": total - 2 * before if event else None,
    }


def outcomes(samples):
    summary = {}
    wins = {}
    for mode in KINDS:
        summary[mode] = {}
        for method in METHODS:
            rows = [r[mode][method] for r in samples]
            values = [timing(s, r["before"]) for s, r in zip(rows, samples)]
            costs = [v["done"] for v in values if v["done"] is not None]
            alarms = [v["delay"] for v in values if v["delay"] is not None]
            n = len(values)
            summary[mode][method] = {
                "alert": wilson(sum(s["alarm"] is not None for s in rows), n),
                "timely": len(alarms),
                "all_revisions": sum(s["action"] == "revised" for s in rows),
                "wrong": sum(s["action"] == "revised" and not s["exact"] for s in rows),
                "correct": len(costs),
                "by_limit": {
                    str(k): sum(c <= k for c in costs) for k in (413, 600, 1000, 3000)
                },
                "mean_total": mean(v["total"] for v in values),
                "mean_repair": mean(v["recheck"] for v in values),
                "median_delay": median(alarms) if alarms else None,
                "median_cost": median(costs) if costs else None,
            }
            if mode == "split":
                wins[method] = np.array(
                    [int(v["done"] is not None and v["done"] <= 1000) for v in values]
                )
    return summary, wins


def summarize(samples, root):
    summary, wins = outcomes(samples)
    n = len(samples)
    index = np.random.default_rng([root, 120021]).integers(n, size=(20000, n))
    diff = {}
    for baseline in METHODS[:2]:
        delta = wins["active"] - wins[baseline]
        diff[baseline] = {
            "gain": float(delta.mean()),
            "lower": float(np.quantile(delta[index].mean(axis=1), 0.025)),
        }
    rate = wilson(int(wins["active"].sum()), n)
    ok = (
        rate["low"] > 0.7
        and summary["stable"]["active"]["alert"]["high"] < 0.08
        and all(d["lower"] > 0.1 for d in diff.values())
    )
    return {"results": summary, "split_1000": rate, "paired": diff, "pass": ok}


def fingerprint():
    check_lock()
    return {
        k: hashlib.sha256((BASE / k).read_bytes()).hexdigest()
        for k in (
            "evidence/watch-lock.json",
            "SCHEDULE-PLAN.zh-CN.md",
            "schedule.py",
            "scheduleaudit.py",
            "risk.py",
            "test_schedule.py",
        )
    }


def check_frozen():
    if fingerprint() != json.loads(LOCK.read_bytes()):
        raise ValueError("schedule lock")


def run(stage, jobs, verify):
    from scheduleaudit import audit

    if stage != "trial":
        check_frozen()
    root, n = RUNS[stage]
    dest = OUT / (stage + ".jsonl.gz")
    report = OUT / (stage + ".json")
    if stage != "trial" and not verify and (dest.exists() or report.exists()):
        raise FileExistsError("use --verify")
    tasks = [(root, i) for i in range(n)]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            samples = list(pool.map(sample, tasks))
    else:
        samples = list(map(sample, tasks))
    raw = b"".join(
        (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
        for row in samples
    )
    result = summarize(samples, root)
    result["audit"] = audit(list(map(json.loads, raw.splitlines())))
    result["digest"] = hashlib.sha256(raw).hexdigest()
    if stage != "trial":
        check_frozen()
    if verify:
        if raw != gzip.decompress(dest.read_bytes()) or result != json.loads(
            report.read_bytes()
        ):
            raise ValueError("schedule replay mismatch")
    else:
        dest.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
        report.write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
        )
    print(stage, result["split_1000"], result["paired"], result["pass"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=(*RUNS, "lock"))
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.stage == "lock":
        with LOCK.open("x", encoding="utf8") as f:
            json.dump(fingerprint(), f, indent=2)
    else:
        run(args.stage, args.jobs, args.verify)
