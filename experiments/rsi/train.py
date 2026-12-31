"""Generate two generations of revision policies using only monthly A and B."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from adl_lite.experience import ExperienceLedger
from adl_lite.experience.records import fingerprint

from .archive import (
    SPEC,
    freeze,
    historical,
    reconstruct,
    record_book,
    recover,
    require,
    save,
    stage_inputs,
    stage_results,
)
from .editor import G0, GRID
from .m4 import EDITS, SUPPORT, TARGETS, TEST, WIDTH, groups, panel, phases


def train(root: Path, output: Path) -> str:
    ledger = ExperienceLedger(SPEC)
    data: dict = {"trials": {}, "books": [], "training": {}}
    episodes, unused = groups(root, "Monthly")
    data["unused"] = unused
    require(len(episodes) == 1997, "Unexpected group assignment")
    incumbent = 0
    for phase, actor in enumerate(("A", "A", "B")):
        batch = phases(episodes, phase)
        observed = panel(root, "Monthly", batch, (actor,), feedback=True)[actor]
        if phase:
            actions = stage_inputs(
                ledger,
                data["trials"],
                actor,
                batch,
                observed,
                historical(batch, data["books"]),
                incumbent,
            )
        withheld = panel(root, "Monthly", batch, (actor,), feedback=False)[actor]
        if phase:
            stage_results(ledger, data["trials"], actor, actions, withheld, incumbent)
            if phase == 1:
                first = reconstruct(ledger, data["trials"], "A")
                incumbent = int(G0.choose(first, np.zeros(len(GRID))))
        data["books"].append(record_book(batch, observed, withheld))
        data["training"][str(phase)] = {
            "actor": actor,
            "groups": len(batch),
            "distinct_series": len(batch) * WIDTH,
            "visible": len(batch) * SUPPORT,
            "subsequent": len(batch) * TEST,
            "distinct_edit_losses": len(batch) * WIDTH * len(TARGETS) * len(EDITS),
            "editor_trials": len(batch) * len(TARGETS) * len(GRID) if phase else 0,
            "assigned": fingerprint([e.cases for e in batch]),
        }

    lock = freeze(ledger, data)
    require(lock["selected"]["G1"] == incumbent, "First update was not reproduced")
    output.mkdir(parents=True, exist_ok=False)
    ledger.write(output / "journal.json")
    save(output / "development.json.gz", data)
    save(output / "freeze.json", lock)
    expected = fingerprint(lock)
    require(recover(output, expected) == (lock, data["books"]), "Handover mismatch")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(train(args.data, args.output))
