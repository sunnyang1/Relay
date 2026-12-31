import argparse
import csv
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from audit import check, compare_graphs, output, same, separating_string, trans, verify

HERE = Path(__file__).resolve().parent
OUT = HERE / "evidence"


def saved(name):
    return json.loads((OUT / name).read_bytes())


def pipeline(name):
    raw = gzip.decompress((OUT / (name + ".jsonl.gz")).read_bytes())
    summary = saved(name + ".json")
    check(hashlib.sha256(raw).hexdigest() == summary["raw_digest"], name)
    rows = list(map(json.loads, raw.splitlines()))
    check([r["id"] for r in rows] == list(range(128)), name)
    return rows, summary


def confirm(stage):
    rows, summary = pipeline(stage)
    wrong = correct = false_alerts = local = 0
    for row in rows:
        for group in ("stable", "noise", "gain", "split"):
            sample = row[group]
            truth = sample["truth"]
            check(len(sample["log"]) == 381, "observations")
            for policy in ("direct", "random"):
                proposal = sample["proposal"]
                q = sample[policy]
                a, b = q["high"], q["low"]
                check(a != b and max(len(a), len(b)) <= 6, "validation question")
                check(
                    trans(row["old"], 0, a) == trans(row["old"], 0, b),
                    "old-state match",
                )
                check(
                    q["eligible"] == (output(proposal, a) > 0 >= output(proposal, b)),
                    "contrast",
                )
                reads = q["readings"]
                check(
                    len(reads) == 16 and sum(x > y for x, y in reads) == q["wins"],
                    "paired read count",
                )
                check(q["accept"] == (q["wins"] >= 14 and q["eligible"]), "admission")
                result = sample["outcomes"][policy]
                fitted = result["model"]
                check(
                    fitted["edges"]
                    == (proposal if q["accept"] else row["old"])["edges"],
                    "topology",
                )
                first = separating_string(truth, fitted)
                check(first == result["wrong"], "counterexample")
                check(
                    result["exact"]
                    == (first is None and len(truth["edges"]) == len(fitted["edges"])),
                    "exact",
                )
                loss, cost = compare_graphs(truth, fitted)
                same(result["mse"], loss)
                same(result["regret"], cost)
                if policy == "direct" and q["accept"]:
                    if group != "split":
                        false_alerts += 1
                    elif result["exact"]:
                        correct += 1
                    else:
                        wrong += 1
                        local += output(truth, a) > output(truth, b)
    d = summary["branches"]["split"]["direct"]
    check(
        d["accepted_exact"]["hits"] == correct
        and d["accepted"]["hits"] == correct + wrong,
        "approval summary",
    )
    return {
        "recovered": correct,
        "approved_wrong": wrong,
        "correct_local_in_wrong": local,
        "unneeded_approvals": false_alerts,
    }


def pair_test(stage):
    rows, summary = pipeline(stage)
    for row in rows:
        outcomes = row["decisions"]
        for strategy, arm in outcomes.items():
            check(len(arm["pairs"]) == 16, "16 pairs")
            wins = 0
            possible = True
            for (x, y), (u, v) in zip(arm["pairs"], row["errors"]):
                a, b = [
                    bin(i + 1)[3:].translate(str.maketrans("01", "AB")) for i in (x, y)
                ]
                check(trans(row["old"], 0, a) == trans(row["old"], 0, b), "match")
                possible &= output(row["initial"], a) > 0 >= output(row["initial"], b)
                wins += output(row["truth"], a) + u > output(row["truth"], b) + v
            check(
                wins == arm["wins"] and (possible and wins >= 14) == arm["accept"],
                "choice",
            )
            if strategy != "random" and row["eligible_pairs"]:
                check(possible, "eligible")
        if row["correct"] and row["eligible_pairs"]:
            check(
                len({outcomes[m]["wins"] for m in ("direct", "eligible", "spread")})
                == 1,
                "power",
            )
    for key in ("direct", "eligible", "spread", "random"):
        check(
            summary[key]["exact"]["value"]
            == sum(r["decisions"][key]["exact"] for r in rows),
            "power totals",
        )
    return summary["initially_correct"]


def run(*args):
    subprocess.run(
        [sys.executable, "-B", *args],
        cwd=HERE,
        check=True,
        env={
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONUTF8": "1",
        },
    )


def check_manifests():
    for name in ("protocol", "change-lock", "pairs-lock", "csv-lock", "counter-lock"):
        for filename, digest in saved(name + ".json").items():
            check(
                hashlib.sha256((HERE / filename).read_bytes()).hexdigest() == digest,
                filename,
            )
    with (HERE / "decisions.tsv").open(encoding="utf8") as log:
        for row in csv.DictReader(log, delimiter="\t"):
            check((HERE / row["evidence"]).is_file(), row["evidence"])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    check_manifests()
    run("-m", "unittest")
    if args.full:
        for script, names in [
            ("study.py", ("primary", "replica")),
            ("change.py", ("switch1", "switch2")),
            ("pairing.py", ("choice1", "choice2")),
            ("streams.py", ("online1", "online2")),
            ("schedule.py", ("schedule1", "schedule2")),
        ]:
            for name in names:
                run(script, name, "--verify", "--jobs", str(args.jobs))
    for name in ("primary", "replica"):
        run("analysis.py", name, "--verify")
    recalculated = {s: verify(s) for s in ("primary", "replica")}
    check(recalculated == saved("audit.json"), "device audit")
    print(recalculated, flush=True)
    for name in ("switch1", "switch2"):
        print(name, confirm(name), flush=True)
    for name in ("choice1", "choice2"):
        print(name, "correct proposals", pair_test(name), flush=True)
    from boundary import boundary
    from perfect import exhaust

    check(exhaust() == saved("ideal.json"), "exhaustive recovery")
    check(boundary() == saved("boundary.json"), "physical boundary")
    run("blackbox.py", "verify")
    run("countertest.py", "verify")
    from findings import verify_monitor

    verify_monitor()
    check_manifests()
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
