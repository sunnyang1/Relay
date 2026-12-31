"""Offline JSON interface for appending, replaying and comparing experience."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .ledger import ExperienceLedger
from .projection import Knowledge, Policy, project
from .records import Digest, Entry, Frozen, JournalSpec, Text, Version


class Batch(Frozen):
    spec: JournalSpec
    records: tuple[Entry, ...]


class Query(Frozen):
    scope: Text
    task: Version
    head: Digest
    context: Text
    executor: Version
    method: Version
    action: Text | None = None


def configure(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="operation", required=True)
    ingest = commands.add_parser("ingest", help="Create a journal or append a batch to a new copy")
    ingest.add_argument("batch", type=Path)
    ingest.add_argument("output", type=Path)
    ingest.add_argument("--base", type=Path)
    ingest.add_argument("--expect-head")
    review = commands.add_parser("replay", help="Read a complete history or an as-known prefix")
    review.add_argument("journal", type=Path)
    review.add_argument("--expect-head")
    cutoff = review.add_mutually_exclusive_group()
    cutoff.add_argument("--as-of", help="Inclusive knowledge time, with UTC offset")
    cutoff.add_argument("--through", help="Exact historical head, for tied timestamps")
    review.add_argument("--policy", type=Path)
    review.add_argument(
        "--artifacts", type=Path, help="Local JSON mapping of reference to UTF-8 text"
    )
    review.add_argument("--case", help="Show affected nodes for this active case")
    review.add_argument("--export", type=Path, help="Write a separate aggregate candidate")
    advise = commands.add_parser(
        "advise", help="Evaluate a pinned bundle without the original ledger"
    )
    advise.add_argument("package", type=Path)
    advise.add_argument("query", type=Path)
    advise.add_argument("--digest", required=True, help="Digest obtained from a trusted handover")
    for command in (ingest, review, advise):
        command.set_defaults(func=run)


def _separate(output: Path, *inputs: Path | None) -> None:
    if any(p and p.resolve() == output.resolve() for p in inputs):
        raise ValueError("Output must not overwrite input")
    if output.exists():
        raise ValueError("Choose a new destination for this version")


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    if args.operation == "ingest":
        _separate(args.output, args.base, args.batch)
        batch = Batch.model_validate_json(args.batch.read_bytes())
        if args.expect_head and not args.base:
            raise ValueError("Expected head requires a base journal")
        journal = (
            ExperienceLedger.read(
                args.base, expected_spec=batch.spec, expected_head=args.expect_head
            )
            if args.base
            else ExperienceLedger(batch.spec)
        )
        added = sum(journal.append(r) for r in batch.records)
        journal.write(args.output)
        return {"head": journal.head, "added": added, "records": len(journal.records)}
    if args.operation == "replay":
        journal = ExperienceLedger.read(
            args.journal, expected_head=args.expect_head, as_of=args.as_of, through=args.through
        )
        policy = Policy.model_validate_json(args.policy.read_bytes()) if args.policy else Policy()
        data = json.loads(args.artifacts.read_bytes()) if args.artifacts else {}
        if not isinstance(data, dict) or any(not isinstance(v, str) for v in data.values()):
            raise ValueError("Invalid local artifact map")
        view = project(journal, policy, resolve=lambda key: data[key].encode("utf-8"))
        result: dict[str, Any] = {
            "digest": view.knowledge.digest,
            "knowledge": view.knowledge.model_dump(mode="json"),
        }
        if args.case:
            result["affected"] = sorted(view.explain(args.case))
        if args.export:
            _separate(args.export, args.journal, args.policy, args.artifacts)
            view.knowledge.write(args.export)
        return result
    package = Knowledge.read(args.package, expected_digest=args.digest)
    q = Query.model_validate_json(args.query.read_bytes())
    answer = package.advise(
        scope=q.scope,
        task=q.task,
        head=q.head,
        context=q.context,
        executor=q.executor,
        method=q.method,
        action=q.action,
    )
    out = answer.model_dump(mode="json")
    if answer.performance:
        out["recent_interval"] = answer.performance.recent_interval
    return out


def run(args: argparse.Namespace) -> int:
    try:
        result = _execute(args)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0
