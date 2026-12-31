import gzip
import hashlib
import json
from statistics import mean, median

from audit import check, output
from risk import fixed_risk
from schedule import METHODS, check_frozen
from schedule import RUNS as TRIALS
from schedule import summarize as scheduling
from scheduleaudit import audit as check_order
from streamaudit import audit as check_watch
from streams import summarize as monitoring
from study import OUT

DEST = OUT / "monitoring.json"
BUDGETS = (413, 600, 1000, 2000, 3000, 4000, 5000, 7000)


def load_batch(label):
    saved = json.loads((OUT / (label + ".json")).read_bytes())
    raw = gzip.decompress((OUT / (label + ".jsonl.gz")).read_bytes())
    check(hashlib.sha256(raw).hexdigest() == saved.pop("digest"), label)
    rows = list(map(json.loads, raw.splitlines()))
    check(len(rows) == 128, label)
    if label in TRIALS:
        result = scheduling(rows, TRIALS[label][0])
        result["audit"] = check_order(rows)
        check(saved == result, label)
    else:
        check(saved["results"] == monitoring(rows), label)
        check_watch(rows)
        for r in rows:
            check(
                r["stable"]["comparisons"]
                == r["noise"]["comparisons"]
                == r["gain"]["comparisons"],
                "paired null",
            )
    return rows


def pooled(records, case, method=None):
    total = []
    late = []
    spent = []
    delay = []
    recheck = []
    for batch, row in records:
        trial = row[case]
        result = trial if method is None else trial[method]
        repairs = sum(map(len, result["reads"].values()))
        alarm = result["alarm"]
        full = 2 * (alarm or 4500) + repairs
        total.append(full)
        recheck.append(repairs)
        cost = full - 2 * row["before"]
        successful = (
            alarm
            and alarm > row["before"]
            and result["exact"]
            and result["action"] == "revised"
        )
        if successful:
            spent.append(cost)
            delay.append(alarm - row["before"])
        if method == "active" and (not successful or cost > 1000):
            late.append(
                {
                    "batch": batch,
                    "id": row["id"],
                    "before": row["before"],
                    "alarm": alarm,
                    "reads_after_change": cost,
                    "repair": repairs,
                    "action": result["action"],
                    "contradicted_signs": {
                        p: {
                            "truth": output(trial["truth"], p),
                            "log_ratio": sum(v) * 2 / (0.85**2),
                        }
                        for p, v in result["reads"].items()
                        if v and output(trial["truth"], p) * sum(v) < 0
                    },
                }
            )
    return {
        "n": len(records),
        "mean_total": mean(total),
        "mean_repair": mean(recheck),
        "correct": len(spent),
        "median_delay_on_success": median(delay),
        "median_readings_on_success": median(spent),
        "by": {str(k): sum(v <= k for v in spent) for k in BUDGETS},
        "active_misses": late,
    }


def recompute():
    check_frozen()
    original = [(i, r) for i in (1, 2) for r in load_batch(f"online{i}")]
    later = [(i, r) for i in (1, 2) for r in load_batch(f"schedule{i}")]
    return {
        "fixed_monitor_risk": fixed_risk(),
        "online": {k: pooled(original, k) for k in ("split", "jump")},
        "gain_regret": mean(r["gain"]["regret"] for _, r in original),
        "schedule": {
            k: {m: pooled(later, k, m) for m in METHODS} for k in ("split", "jump")
        },
    }


def verify_monitor():
    result = recompute()
    check(json.loads(DEST.read_bytes()) == result, "pooled monitoring")
    print(
        "Replayed 1,280 monitoring branches, 512 random controls and 2,304 schedules."
    )
    print(
        "Within 1000 readings:",
        {k: d["by"]["1000"] for k, d in result["schedule"]["split"].items()},
    )


if __name__ == "__main__":
    if DEST.exists():
        verify_monitor()
    else:
        DEST.write_text(
            json.dumps(recompute(), indent=2, allow_nan=False), encoding="utf8"
        )
