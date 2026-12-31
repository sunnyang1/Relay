from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from catalog import library
from domain import CHECKPOINTS, HORIZONS, Machine, word
from evidence import SINGLE, Evidence, ask, estimate, suffix_average
from induce import Discovery, discover, witnesses
from world import GROUPS, ROOTS, Trial, conflict, mismatch, score

BASE = Path(__file__).resolve().parent
OUT = BASE / "evidence"
LOCK = OUT / "protocol.json"
SOURCES = (
    "PLAN.zh-CN.md",
    "domain.py",
    "world.py",
    "evidence.py",
    "induce.py",
    "catalog.py",
    "perfect.py",
    "study.py",
    "analysis.py",
    "test_lab.py",
)


def fingerprint():
    return {
        name: hashlib.sha256((BASE / name).read_bytes()).hexdigest() for name in SOURCES
    }


def frozen():
    if not LOCK.is_file() or fingerprint() != json.loads(
        LOCK.read_text(encoding="utf8")
    ):
        raise RuntimeError("missing lock or protocol mismatch")


def cases(stage):
    return [
        (stage, group, i)
        for group, n in GROUPS.items()
        for i in range(4 if stage == "pilot" else n)
    ]


def inspect(device: Machine, fitted: Machine) -> dict:
    first = mismatch(device, fitted)
    return {
        "states": len(fitted.edges),
        "wrong": first,
        "exact": first is None and len(fitted.edges) == len(device.edges),
    }


def explain(result: Discovery) -> dict:
    proposal = result.proposal
    return {
        **asdict(result.model),
        "representatives": list(map(word, proposal.access)),
        "lookahead": proposal.depth,
        "flip": None if proposal.flip is None else word(proposal.flip),
        "tested": result.candidates,
        "score": result.score,
        "witnesses": witnesses(result),
    }


def measure(case):
    stage, group, index = case
    trial = Trial.sample(ROOTS[stage], group, index)
    active = trial.collect(ask)
    balanced = trial.collect()
    device = trial.truth
    y = device.values(max(HORIZONS))
    snapshots = {}
    catalog = library()
    for n in CHECKPOINTS:
        observations = active[:n]
        data = Evidence.from_log(observations)
        expansion = discover(observations)
        passive = discover(balanced[:n])
        posterior = catalog.posterior(data)
        fixed = catalog.best(*posterior)
        machines = {
            "single": estimate(SINGLE, data)[1],
            "immediate": discover(observations, max_depth=0).model,
            "grown": expansion.model,
            "balanced": passive.model,
            "fixed": fixed,
        }
        measurements = {}
        for name, machine in machines.items():
            perf = score(y, machine.values(max(HORIZONS)))
            measurements[name] = {**perf, **inspect(device, machine)}
        measurements["suffix"] = score(y, suffix_average(data))
        if n == CHECKPOINTS[-1]:
            measurements["average"] = score(y, catalog.average(*posterior))
        snapshots[str(n)] = {"metrics": measurements, "explanation": explain(expansion)}
    return {
        "group": group,
        "id": index,
        "device": asdict(device),
        "conflict": conflict(y),
        "active": [[r.index, r.y] for r in active],
        "balanced": [[r.index, r.y] for r in balanced],
        "snapshots": snapshots,
    }


def lines(file):
    with gzip.open(file, "rt", encoding="utf8") as source:
        for line in source:
            yield json.loads(line)


def run(stage, jobs, verify):
    if stage != "pilot":
        frozen()
    path = OUT / (stage + ".jsonl.gz")
    if not verify and path.exists() and stage != "pilot":
        raise FileExistsError("use --verify to reproduce a sealed run")
    start = perf_counter()
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    work = cases(stage)
    try:
        with (
            ProcessPoolExecutor(max_workers=jobs) as pool,
            temp.open("xb") as buffer,
            gzip.GzipFile(
                filename="", fileobj=buffer, mode="wb", mtime=0, compresslevel=5
            ) as stream,
        ):
            for i, result in enumerate(pool.map(measure, work), 1):
                row = json.dumps(result, separators=(",", ":"), allow_nan=False)
                stream.write(row.encode("utf8") + b"\n")
                if i % 64 == 0 or i == len(work):
                    print(
                        f"{stage} {i}/{len(work)} in {perf_counter() - start:.2f}s",
                        flush=True,
                    )
        if stage != "pilot":
            frozen()
        if verify:
            if gzip.decompress(path.read_bytes()) != gzip.decompress(temp.read_bytes()):
                raise AssertionError("uncompressed results differ")
            print("Uncompressed observations and scores match.")
        else:
            temp.replace(path)
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=(*ROOTS, "lock"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage == "lock":
        with LOCK.open("x", encoding="utf8") as f:
            json.dump(fingerprint(), f, indent=2)
    else:
        run(args.stage, args.jobs, args.verify)
