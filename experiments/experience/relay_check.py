"""Exercise two generations of the optional local KSI transport using real B first choices."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from continuity.cases import FEEDBACK
from continuity.receipts import B, Training

from adl_lite.experience import Handover, project
from adl_lite.storage.atomic import staged_path

from .corrections import RECORDS, ROOT, journal, require, revise

PIN = "ac709263bc3d316fdf9682fcf7b5475a9f86c16f"


def run(source: Path, ksi: Path, folder: Path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ksi), *args], text=True).strip()

    require(
        git("rev-parse", "HEAD") == PIN
        and not git("status", "--porcelain", "--untracked-files=all", "--", "src/ksi"),
        "Unexpected KSI sources",
    )
    sys.path.insert(0, str(ksi / "src"))
    from ksi.memory import knowledge_store

    require(
        Path(knowledge_store.__file__).resolve()
        == (ksi / "src/ksi/memory/knowledge_store.py").resolve(),
        "Imported unexpected KSI",
    )
    rows = Training.read(source, RECORDS).subset(FEEDBACK, B, 0, 4)
    freeze = json.loads((ROOT / "results/primary/delivery.json").read_bytes())["freeze"]
    original, artifacts = journal(rows, 0, freeze, folder)
    first = rows[0].signal
    other = next(
        x.signal
        for x in rows
        if x.signal.desk == first.desk and x.signal.wave == first.wave and x.signal.uid != first.uid
    )
    corrected = revise(original, [(first.uid, other.uid)], 1)
    old = project(original, resolve=artifacts.get)
    new = project(corrected, resolve=artifacts.get, previous=old)
    receipts = tuple(Handover.pin(k, i) for i, k in enumerate((old.knowledge, new.knowledge), 1))
    path = str(folder / "ksi.sqlite")
    writer = knowledge_store.KnowledgeStore(path)
    try:
        for receipt, k in zip(receipts, (old.knowledge, new.knowledge), strict=True):
            require(
                receipt.send(writer, k) and not receipt.send(writer, k), "Non-idempotent handover"
            )
        try:
            Handover.pin(new.knowledge, 1).send(writer, new.knowledge)
        except ValueError:
            pass
        else:
            raise ValueError("Overwriting a generation was allowed")
    finally:
        writer.close()
    reader = knowledge_store.KnowledgeStore(path, read_only=True)
    try:
        past, current = [r.receive(reader) for r in receipts]
        require((past, current) == (old.knowledge, new.knowledge), "Readback mismatch")
        d = original.choices[first.uid]
        stale = past.advise(
            scope=current.scope,
            head=current.head,
            task=current.task,
            context=d.context,
            executor=d.executor,
            method=d.method,
        )
        require(stale.reason == "stale_revision", "Historical revision accepted")
        outside = receipts[0].model_copy(update={"scope": "private/unrelated"})
        try:
            outside.receive(reader)
        except ValueError:
            pass
        else:
            raise ValueError("An unrelated scope returned data")
    finally:
        reader.close()
    absent = project(corrected, previous=new)
    require(len(absent.knowledge.missing) == len(rows), "Unexpected missing sources")
    try:
        Handover.pin(absent.knowledge, 3)
    except ValueError:
        pass
    else:
        raise ValueError("Missing evidence was accepted")
    return {
        "ksi": PIN,
        "endorsement": False,
        "deployment": False,
        "model_calls": 0,
        "cases": len(rows),
        "changed_labels": 2,
        "purpose": current.purpose,
        "read_only": True,
        "aggregate_digests": [r.digest for r in receipts],
        "repeated_writes_noop": True,
        "unavailable_sources_blocked": len(absent.knowledge.missing),
        "stale_advice": stale.reason,
        "cross_scope_blocked": True,
        "generation_conflict_blocked": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("ksi", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        report = run(args.source, args.ksi, Path(tmp))
    with staged_path(args.output) as output:
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(report)
