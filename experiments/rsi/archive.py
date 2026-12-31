"""Development evidence and a replayable, read-only handover to the panel judge."""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from adl_lite.experience import (
    Decision,
    ExperienceLedger,
    JournalSpec,
    Outcome,
    Reference,
    Version,
    project,
)
from adl_lite.experience.records import canonical, fingerprint

from .editor import GRID, evolution
from .m4 import EDITS, SUPPORT, TARGETS, TEST, Episode
from .source import REVISION

Record = dict[str, Any]
EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
SPEC = JournalSpec(
    stream="relay-rsi-01",
    task=Version(name="m4-revision-batch", revision=REVISION),
    scope="private/rsi-01",
    opened_at=EPOCH,
    purpose="simulation",
    owner="research",
    reviewers=("paired-judge",),
    unit="additional_labels",
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def save(file: Path, data: Any) -> None:
    """Refuse to overwrite a freeze, even when the new digest is identical."""
    raw = canonical(data)
    if file.suffix == ".gz":
        raw = gzip.compress(raw, mtime=0)
    else:
        raw = (
            json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode()
    with file.open("xb") as f:
        f.write(raw)


def load(file: Path) -> Any:
    data = file.read_bytes()
    return json.loads(gzip.decompress(data) if file.suffix == ".gz" else data)


def source_stamp() -> str:
    folder = Path(__file__).parent
    files = [*sorted(folder.glob("*.py")), folder / "PROTOCOL.zh-CN.md"]
    return fingerprint({p.name: p.read_text(encoding="utf-8") for p in files})


def record_book(batch: tuple[Episode, ...], *parts: np.ndarray) -> Record:
    """Complete public labels support counterfactual scoring in this forecast exercise."""
    joined = np.concatenate(parts, axis=2)
    require(
        joined.shape == (len(batch), len(TARGETS), SUPPORT + TEST, len(EDITS)), "Incomplete history"
    )
    gains = joined[..., :1] - joined
    book = {}
    for category in sorted({e.category for e in batch}):
        take = [e.category == category for e in batch]
        book[category] = {
            "cases": sum(take) * (SUPPORT + TEST),
            "sums": np.round(gains[take].sum(axis=(0, 2)), 10).tolist(),
        }
    return book


def historical(batch: tuple[Episode, ...], books: list[Record]) -> np.ndarray:
    out = np.zeros((len(batch), len(TARGETS), len(EDITS)))
    for category in sorted({e.category for e in batch}):
        rows = [b[category] for b in books if category in b]
        if rows:
            count = sum(r["cases"] for r in rows)
            require(count > 0, "Invalid reference population")
            mean = np.sum([r["sums"] for r in rows], axis=0) / count
            out[[e.category == category for e in batch]] = mean
    return out


def selected(loss: np.ndarray, choices: np.ndarray) -> np.ndarray:
    """Return per-case losses for exactly one edit per episode and starting point."""
    require(
        choices.shape == loss.shape[:2]
        and np.issubdtype(choices.dtype, np.integer)
        and bool(((0 <= choices) & (choices < loss.shape[-1])).all()),
        "Invalid action or unmatched starting points",
    )
    return np.take_along_axis(loss, choices[..., None, None], axis=-1)[..., 0]


def stage_inputs(
    ledger: ExperienceLedger,
    records: Record,
    actor: str,
    batch: tuple[Episode, ...],
    support: np.ndarray,
    prior: np.ndarray,
    incumbent: int,
) -> np.ndarray:
    """Commit every proposed edit before scoring the next sixteen series."""
    require(support.shape == (len(batch), len(TARGETS), SUPPORT, len(EDITS)), "Invalid support")
    ids = fingerprint([e.cases for e in batch])
    choice = []
    for i, editor in enumerate(GRID):
        actions = editor.choose(support, prior)
        choice.append(actions)
        key = f"{actor}/{i}"
        record = f"plan/{key}"
        scores = editor.scores(support, prior, 0)
        chosen_score = np.take_along_axis(scores, actions[..., None], axis=-1)[..., 0]
        records[record] = {
            "cases": ids,
            "incumbent": GRID[incumbent].name,
            "actions": "".join(map(str, actions.ravel().tolist())),
            "mean_selection_score": round(float(chosen_score.mean()), 10),
        }
        at = EPOCH + timedelta(seconds=len(ledger.records) + 1)
        ledger.append(
            Decision(
                key=record,
                case_id=key,
                source="sandbox",
                stage="executed",
                context=f"monthly/{actor}",
                occurred_at=at,
                known_at=at,
                executor=Version(name=actor, revision=REVISION),
                method=Version(name="selector", revision=editor.name),
                visible=(
                    ("groups", str(len(batch))),
                    ("support", str(SUPPORT)),
                    ("incumbent", GRID[incumbent].name),
                ),
                choice=editor.name,
                artifact=Reference.of(record, canonical(records[record])),
            )
        )
    return np.stack(choice)


def stage_results(
    ledger: ExperienceLedger,
    records: Record,
    actor: str,
    choices: np.ndarray,
    held: np.ndarray,
    incumbent: int,
) -> None:
    require(held.shape[2] == TEST and len(choices) == len(GRID), "Incomplete score panel")
    scores = np.round(
        np.stack([selected(held, row).mean(axis=(1, 2)) for row in choices], axis=1), 12
    )
    for i in range(len(GRID)):
        key = f"{actor}/{i}"
        record = f"result/{key}"
        planned = records[f"plan/{key}"]["actions"]
        require(planned == "".join(map(str, choices[i].ravel().tolist())), "Proposal changed")
        records[record] = scores[:, i].tolist()
        advantage = float(np.mean(scores[:, incumbent] - scores[:, i]))
        at = EPOCH + timedelta(seconds=len(ledger.records) + 1)
        ledger.append(
            Outcome(
                key=record,
                decision=f"plan/{key}",
                case_id=key,
                source="paired-judge",
                occurred_at=at,
                known_at=at,
                evidence=f"Mean paired reduction vs {GRID[incumbent].name} = {advantage:.10f}",
                success=bool(round(advantage, 8) > 0),
                artifact=Reference.of(record, canonical(records[record])),
            )
        )


def reconstruct(ledger: ExperienceLedger, records: Record, actor: str) -> np.ndarray:
    by_case = []
    for i, editor in enumerate(GRID):
        key = f"{actor}/{i}"
        d = ledger.choices[key]
        outcome = ledger.outcomes[key]
        require(d.choice == editor.name and d.executor.name == actor, "Mismatched editor")
        for item in (d, outcome):
            require(
                item.key in records
                and item.artifact == Reference.of(item.key, canonical(records[item.key])),
                "Missing or changed trial",
            )
        require(
            len(records[d.key]["actions"]) == len(records[outcome.key]) * len(TARGETS),
            "Incomplete actions",
        )
        by_case.append(records[outcome.key])
    return np.transpose(np.asarray(by_case, dtype=float))


def freeze(ledger: ExperienceLedger, data: Record) -> Record:
    require(ledger.spec == SPEC and len(ledger.records) == 4 * len(GRID), "Unexpected journal")
    trials = data["trials"]
    evidence = project(
        ledger, resolve=lambda key: canonical(trials[key]) if key in trials else None
    )
    require(
        not evidence.knowledge.missing and evidence.knowledge.observations == 2 * len(GRID),
        "Unverified receipts",
    )
    first = reconstruct(ledger, trials, "A")
    second = reconstruct(ledger, trials, "B")
    indices = evolution(first, second)
    for actor in ("A", "B"):
        prior = GRID[0 if actor == "A" else indices["G1"]].name
        require(
            all(trials[f"plan/{actor}/{i}"]["incumbent"] == prior for i in range(len(GRID))),
            "Wrong incumbent",
        )
    return {
        "schema": "relay-rsi-01/1",
        "executable_inputs": source_stamp(),
        "development_digest": fingerprint(data),
        "head": ledger.head,
        "selected": indices,
        "names": {k: GRID[v].name for k, v in indices.items()},
        "training": data["training"],
        "mean_editor_errors": {
            GRID[i].name: [round(float(x[:, i].mean()), 10) for x in (first, second)]
            for i in range(len(GRID))
        },
        "automatic_activation": False,
        "model_calls": 0,
    }


def recover(folder: Path, expected: str) -> tuple[Record, list[Record]]:
    locked = load(folder / "freeze.json")
    require(fingerprint(locked) == expected, "Unexpected freeze")
    ledger = ExperienceLedger.read(
        folder / "journal.json", expected_spec=SPEC, expected_head=locked["head"]
    )
    data = load(folder / "development.json.gz")
    require(fingerprint(data) == locked["development_digest"], "Stale evidence")
    require(freeze(ledger, data) == locked, "Reconstruction or source mismatch")
    return locked, data["books"]
