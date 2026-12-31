from math import log

from audit import check, output, separating_string
from streamaudit import manual_menu


def replay(transcript, method):
    logbook = bytes.fromhex(transcript)
    check(0 < len(logbook) <= 4500, "length")
    q = 0
    count = [0] * 75
    stakes = [[(0, 1), (0, 1)] for _ in range(75)]
    yes = no = divisor = 1
    run = 0
    for t, k in enumerate(logbook, 1):
        lane, bit = divmod(k, 2)
        check(q == lane, "query changed early")
        count[lane] += 1
        v = count[lane]
        for side in (0, 1):
            num, den = stakes[lane][side]
            if num * v * (v + 1) < den:
                num, den = 1, v * (v + 1)
            num *= 19 if bit == side else 1
            den *= 10
            if num >= 15000 * den:
                check(t == len(logbook), "continued beyond crossing")
                return t
            stakes[lane][side] = num, den
        yes *= 19 if bit else 1
        no *= 1 if bit else 19
        divisor *= 10
        run += 1
        if (
            method == "cycle"
            or (method == "block" and run == 32)
            or (method == "active" and (run == 50 or max(yes, no) <= divisor))
        ):
            q = (q + 1) % 75
            yes = no = divisor = 1
            run = 0
    check(len(logbook) == 4500, "short transcript")
    return None


def audit(records):
    totals = {"streams": 0, "compared": 0, "repaired": 0}
    for i, r in enumerate(records):
        check(r["id"] == i and 225 <= r["before"] < 1125, "case")
        menu = manual_menu(r["old"])
        for mode in ("stable", "split", "jump"):
            d = r[mode]
            for method in ("cycle", "block", "active"):
                sample = d[method]
                trigger = replay(sample["trace"], method)
                check(trigger == sample["alarm"], "alarm")
                totals["streams"] += 1
                totals["compared"] += trigger or 4500
                before = 2 * min(r["before"], trigger or 4500)
                tape = sample["trace"][:before]
                check(tape == r["stable"][method]["trace"][:before], "pre-change leak")
                model = sample["model"]
                logs = sample["reads"]
                revised = sample["action"] == "revised"
                check(bool(logs) == bool(trigger), "unprompted measurements")
                check(sum(map(len, logs.values())) <= 1800, "budget")
                if revised:
                    totals["repaired"] += 1
                    key = int(sample["trace"][-2:], 16) // 2
                    left, right = menu[key]
                    check(
                        left in logs
                        and right in logs
                        and output(model, left) != output(model, right),
                        "trigger not confirmed",
                    )
                else:
                    check(model == r["old"], "fallback")
                for text, values in logs.items():
                    check(len(text) <= 8 and len(values) <= 40, "budget")
                    ratio = 0
                    for x in values:
                        check(abs(ratio) < log(51100), "late sign")
                        ratio += x * 2 / (0.85**2)
                    if revised:
                        check(
                            ratio * output(model, text) >= log(51100),
                            "unsupported sign",
                        )
                wrong = separating_string(d["truth"], model)
                check(
                    wrong == sample["wrong"]
                    and sample["exact"]
                    == (
                        wrong is None
                        and len(d["truth"]["edges"]) == len(model["edges"])
                    ),
                    "counterexample",
                )
    return totals
