"""Default to a read-only, network-free replay of the committed study."""

import argparse
from pathlib import Path

from .study import RECORDS, RESULTS, check, describe, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Also rescore all three local ZIP archives")
    parser.add_argument("--rust", action="store_true", help="Cross-check the ADL event hashes")
    parser.add_argument("--captures", type=Path, default=RECORDS)
    parser.add_argument("--output", type=Path, help="Write a separate run to a NEW directory")
    args = parser.parse_args()
    result = evaluate(archives=args.archives, rust=args.rust, captures=args.captures)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, text in result.items():
            (args.output / name).write_text(text, encoding="utf-8", newline="\n")
    else:
        check(result, RESULTS)
    print(describe(result))


if __name__ == "__main__":
    main()
