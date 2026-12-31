from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from dataclasses import asdict

from catalog import library
from domain import CHECKPOINTS, N_WORDS, Read, encoded, word
from evidence import Evidence, ask, suffix_average
from induce import discover, ideal, witnesses
from study import BASE, OUT, explain, frozen

PIN = OUT / "csv-lock.json"
REPORT = OUT / "csv-result.json"


def run_parser(keys, strict):
    line = keys.translate(str.maketrans({"A": '"', "B": "x"}))
    try:
        list(csv.reader([line], dialect="excel", strict=strict))
    except csv.Error:
        return -1
    return 1


def learn(strict):
    records = tuple(Read(i, run_parser(word(i), strict)) for i in range(N_WORDS))
    once = discover(records)
    symbols = bytes(r.y > 0 for r in records)
    noise_free = ideal(symbols)
    for _ in range(CHECKPOINTS[-1] - N_WORDS):
        i = ask(records)
        records += (Read(i, run_parser(word(i), strict)),)
    fitted = discover(records)
    catalog = library()
    data = Evidence.from_log(records)
    fixed = catalog.best(*catalog.posterior(data))
    suffix = suffix_average(data)
    checks = []
    for row in witnesses(fitted):
        left = run_parser(row["left"] + row["suffix"], strict)
        right = run_parser(row["right"] + row["suffix"], strict)
        checks.append({**row, "outputs": [left, right]})
    valid = all(x["outputs"][0] != x["outputs"][1] for x in checks)
    meta = {
        "strict": strict,
        "queries": [[r.index, r.y] for r in records],
        "learned": explain(fitted),
        "one_sweep": explain(once),
        "pairs": checks,
        "lower_bound": len(fitted.model.edges) if valid else None,
        "perfect": asdict(noise_free) if noise_free is not None else None,
        "fixed": asdict(fixed),
    }
    methods = {
        "learned": fitted.model.output,
        "one_sweep": once.model.output,
        "fixed": fixed.output,
        "suffix": lambda keys: suffix[encoded(keys[-6:])],
    }
    if noise_free is not None:
        methods["perfect"] = noise_free.output
    return meta, methods


def evaluate(strict, methods):
    miss = {name: {"errors": 0, "first": None} for name in methods}
    count = accepted = 0
    digest = hashlib.sha256()
    by_length = {}
    for d in range(7, 17):
        errors = {name: 0 for name in methods}
        for i in range((1 << d) - 1, (2 << d) - 1):
            keys = word(i)
            answer = run_parser(keys, strict)
            count += 1
            accepted += answer > 0
            digest.update(b"+" if answer > 0 else b"-")
            for name, predict in methods.items():
                if (predict(keys) > 0) != (answer > 0):
                    errors[name] += 1
                    miss[name]["errors"] += 1
                    if miss[name]["first"] is None:
                        miss[name]["first"] = keys
        by_length[str(d)] = errors
    if count != 130944:
        raise ValueError("unexpected intervention count")
    return {
        "tested": count,
        "accepted": accepted,
        "rejected": count - accepted,
        "heldout_signs_sha256": digest.hexdigest(),
        "errors": miss,
        "per_length": by_length,
    }


def study():
    previous, before = learn(False)
    current, after = learn(True)
    after["old"] = before["learned"]
    return {
        "interpreter": platform.python_implementation()
        + " "
        + platform.python_version(),
        "before": {**previous, **evaluate(False, before)},
        "after": {**current, **evaluate(True, after)},
    }


def pins():
    frozen()
    return {
        name: hashlib.sha256((BASE / name).read_bytes()).hexdigest()
        for name in ("blackbox.py", "CSV-PLAN.zh-CN.md", "evidence/protocol.json")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("lock", "run", "verify"))
    mode = parser.parse_args().task
    if mode == "lock":
        with PIN.open("x", encoding="utf8") as dest:
            json.dump(pins(), dest, indent=2)
    else:
        if pins() != json.loads(PIN.read_bytes()):
            raise ValueError("CSV test differs from lock")
        result = json.loads(json.dumps(study(), allow_nan=False))
        if mode == "verify":
            if json.loads(REPORT.read_bytes()) != result:
                raise ValueError("different parser behavior, model or version")
            print("replayed parser outputs and predictions")
        else:
            with REPORT.open("x", encoding="utf8") as dest:
                json.dump(result, dest, indent=2)
        for name in ("before", "after"):
            info = result[name]
            print(
                name,
                info["tested"],
                info["accepted"],
                info["lower_bound"],
                info["learned"]["edges"],
                info["errors"],
            )
            print("evidence", info["pairs"])
