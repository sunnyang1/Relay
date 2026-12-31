import argparse

from .cli import configure, run


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m adl_lite.experience")
    configure(parser)
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
