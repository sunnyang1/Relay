import csv
import json

from blackbox import REPORT, run_parser
from pairing import machine


def boundary():
    model = machine(json.loads(REPORT.read_bytes())["after"]["learned"])
    cap = csv.field_size_limit()
    if not 1 <= cap <= 2000000:
        raise ValueError("run with the default field limit")
    examples = {
        "plain_at": "B" * cap,
        "plain_above": "B" * (cap + 1),
        "quoted_at": "A" + "B" * cap + "A",
        "escaped_at": "A" * (2 * cap + 2),
        "escaped_above": "A" * (2 * cap + 4),
    }
    results = {}
    for name, keys in examples.items():
        results[name] = {
            "size": len(keys),
            "prediction": 1 if model.output(keys) > 0 else -1,
            "observed": run_parser(keys, True),
        }
    if [r["observed"] for r in results.values()] != [1, -1, 1, 1, -1]:
        raise ValueError("field behavior changed")
    return {
        "cap": cap,
        "minimum_distinguishable_prefixes": cap + 2,
        "examples": results,
    }


if __name__ == "__main__":
    print(json.dumps(boundary(), indent=2))
