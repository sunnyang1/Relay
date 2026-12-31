import argparse
import csv
import hashlib
import json
from random import Random

from blackbox import REPORT, run_parser
from counter import infer
from domain import Machine
from study import BASE, OUT, frozen

LOCK = OUT / "counter-lock.json"
RESULT = OUT / "counter-result.json"


def holdout(cap, seed, repeats):
    rng = Random(seed)
    yield "matched_plain", "B" + "AAAA" + "B" * (cap - 4)
    yield "matched_quoted", "A" + "B" * (cap - 4) + "AA" + "BA"
    for delta in (-3, -1, 0, 1, 2, 3):
        n = cap + delta
        for _ in range(repeats):
            plain = "B" + "".join(rng.choices(("A", "B"), k=n - 1))
            quoted = "A" + "".join(rng.choices(("AA", "B"), k=n)) + "A"
            yield "plain", plain
            yield "quoted", quoted
    yield "unexpected", "AAB" + "B" * cap
    yield "unfinished", "A" + "B" * (cap - 1) + "AA" + "B"


def accepts(keys):
    return run_parser(keys, True) > 0


def exercise(model, cap, seed, repeats):
    rule, stats = infer(model, accepts)
    known = {p + u * k + s for p, u, s, k, _ in stats["histories"]}
    training = len(known)
    examples = {}
    misses = []
    old_misses = []
    digest = hashlib.sha256()
    for kind, keys in holdout(cap, seed, repeats):
        if keys in known:
            raise ValueError(("overlapping test", kind, cap, seed))
        known.add(keys)
        answer = accepts(keys)
        digest.update(keys.encode() + bytes([answer]))
        if kind.startswith("matched"):
            examples[kind] = [len(keys), keys.count("A"), keys.count("B"), answer]
        if (model.output(keys) > 0) != answer:
            old_misses.append(kind)
        if rule is None or rule.accepts(keys) != answer:
            misses.append(kind)
    a, b = examples.values()
    if a[:3] != b[:3] or a[3] == b[3]:
        raise ValueError("matched contrast failed")
    return {
        **stats,
        "true_limit": cap,
        "estimated": rule.limit if rule else None,
        "weights": rule.weights if rule else None,
        "queries": training,
        "test": len(known) - training,
        "old_errors": len(old_misses),
        "errors": misses,
        "matched": examples,
        "test_digest": digest.hexdigest(),
    }


def run():
    selected = json.loads(REPORT.read_bytes())["after"]["learned"]
    model = Machine(tuple(map(tuple, selected["edges"])), tuple(selected["levels"]))
    default = csv.field_size_limit()
    if default < 24 or default > 262143:
        raise ValueError("unsupported default field size")
    data = {"default": [exercise(model, default, 6079, 2)]}
    try:
        for seed in (10453, 90347):
            data[str(seed)] = []
            for i, limit in enumerate(Random(seed).sample(range(24, 513), 32)):
                csv.field_size_limit(limit)
                data[str(seed)].append(exercise(model, limit, seed * 100 + i, 8))
    finally:
        csv.field_size_limit(default)
    for group, rows in data.items():
        print(
            group,
            len(rows),
            sum(r["estimated"] == r["true_limit"] for r in rows),
            sum(r["test"] for r in rows),
            sum(r["old_errors"] for r in rows),
            sum(len(r["errors"]) for r in rows),
            [min(r["queries"] for r in rows), max(r["queries"] for r in rows)],
        )
    return data


def fingerprints():
    frozen()
    return {
        k: hashlib.sha256((BASE / k).read_bytes()).hexdigest()
        for k in (
            "COUNT-PLAN.zh-CN.md",
            "counter.py",
            "countertest.py",
            "blackbox.py",
            "evidence/csv-result.json",
        )
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("lock", "run", "verify"))
    mode = p.parse_args().mode
    if mode == "lock":
        with LOCK.open("x", encoding="utf8") as f:
            json.dump(fingerprints(), f, indent=2)
    else:
        if json.loads(LOCK.read_bytes()) != fingerprints():
            raise ValueError("test or base model changed")
        result = json.loads(json.dumps(run()))
        if mode == "run":
            with RESULT.open("x", encoding="utf8") as f:
                json.dump(result, f, indent=2)
        elif result != json.loads(RESULT.read_bytes()):
            raise ValueError("different counter or evidence")
        print(
            "default",
            result["default"][0]["estimated"],
            result["default"][0]["weights"],
        )
