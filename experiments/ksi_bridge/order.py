"""Order-sensitivity controls. Reuse the original answer at zero rotation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .calendar import METHODS, load, rank
from .offers import received_offer
from .upstream import RECORDS, generate, require_checkout


def controls(records: Path, port: int | None = None) -> dict[str, Any]:
    donor = [r for r in load(RECORDS / "capital.jsonl", "capital") if r.days == 3]
    best = rank(donor)
    results: dict[str, Any] = {"by_loss": best, "groups": {}}
    for condition in ("ksi", "enum", "ranks", "short"):
        rows = []
        for shift in range(len(METHODS)):
            original = condition in ("ksi", "enum") and shift == 0
            path = RECORDS / "qwen-3.json" if original else records / f"{condition}-{shift}.json"
            with TemporaryDirectory() as folder:
                delivery = generate(
                    donor,
                    Path(folder).resolve(),
                    port=None if original else port,
                    capture=path,
                    condition=condition,
                    shift=shift,
                )
            if original and delivery != json.loads((RECORDS / "seed-3.json").read_text("utf8")):
                raise ValueError("Base answer changed")
            offer = received_offer(donor, delivery)
            selected = offer.method
            row = {
                "shift": shift,
                "method": selected,
                "matched": offer.evidence == "matched",
                "first_post": selected == METHODS[0 if condition == "enum" else shift],
                "first_option": selected == METHODS[shift if condition == "enum" else 0],
                "minimum_loss": selected == best,
                "capture": delivery["capture"],
            }
            rows.append(row)
            print(condition, shift, selected, offer.evidence, flush=True)
        results["groups"][condition] = {
            "counts": {
                k: sum(r[k] for r in rows)
                for k in ("matched", "first_post", "first_option", "minimum_loss")
            },
            "choices": rows,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ksi-dir", type=Path, required=True)
    parser.add_argument("--records", type=Path, default=RECORDS / "controls")
    parser.add_argument("--local-port", type=int)
    args = parser.parse_args()
    require_checkout(args.ksi_dir.resolve())
    if args.local_port is not None:
        if (
            not 1 <= args.local_port <= 65535
            or args.records.resolve() == (RECORDS / "controls").resolve()
        ):
            parser.error("For capture use a local port and new --records directory")
        args.records.mkdir(parents=True, exist_ok=False)
    report = controls(args.records, args.local_port)
    summary = args.records / "report.json"
    if args.local_port is None:
        if report != json.loads(summary.read_text("utf-8")):
            raise ValueError("Order control replay diverged")
    else:
        with summary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, sort_keys=True, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
