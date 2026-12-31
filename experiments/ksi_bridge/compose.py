"""Ask KSI for three operational proposals using only Capital feedback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .backoff import OBJECTIVES, RULES, forum, prompt
from .offers import KSI_COMMIT, MODEL, canonical, fingerprint
from .upstream import RECORDS, propose, require_checkout

TRANSFER = RECORDS / "transfer"


def inspect_seed(posts: list[str], seed: dict[str, Any]) -> tuple[str | None, bool]:
    if seed["ksi"] != KSI_COMMIT or seed["model"] != MODEL:
        raise ValueError("Unrecognized source")
    bundle = seed.get("bundle") or {}
    items = bundle.get("transferable_insights", [])
    item = items[0] if len(items) == 1 and isinstance(items[0], dict) else {}
    text = item.get("text")
    rule = text if isinstance(text, str) and text in RULES else None
    if rule != seed["received"]:
        raise ValueError("Invalid KSI receipt")
    if rule is None:
        return None, False
    citations = item.get("evidence", [])
    match = any(
        canonical(citations) == canonical([{"post_id": i, "quote": post}])
        and canonical(bundle.get("evidence_post_ids")) == canonical([i])
        for i, post in enumerate(posts, 1)
    )
    return rule, match


def read_proposals(folder: Path) -> dict[str, dict[str, Any]]:
    posts = json.loads((folder / "posts.json").read_text("utf8"))
    receipts = json.loads((folder / "seeds.json").read_text("utf8"))
    if set(receipts) != set(OBJECTIVES):
        raise ValueError("Expected one proposal per objective")
    results = {}
    for goal in OBJECTIVES:
        delivery = receipts[goal]
        captured = json.loads((folder / f"{goal}.json").read_text("utf8"))
        if (
            fingerprint(captured) != delivery["capture"]
            or delivery["posts"] != fingerprint(posts)
            or delivery["target"] != fingerprint(prompt(goal))
        ):
            raise ValueError("Source, task or reply mismatch")
        rule, matched = inspect_seed(posts, delivery)
        results[goal] = {"rule": rule, "citation_matched": matched, "seed": fingerprint(delivery)}
    return results


def reproduce(folder: Path, archives: Path | None, port: int | None) -> None:
    fp = folder / "posts.json"
    if port is not None:
        if archives is None or not 1 <= port <= 65535 or folder.resolve() == TRANSFER.resolve():
            raise ValueError("For capture supply --archives, --local-port and a fresh --records")
        folder.mkdir(parents=True, exist_ok=False)
        fp.write_text(canonical(forum(archives)) + "\n", encoding="utf-8", newline="\n")
    posts = json.loads(fp.read_text("utf8"))
    if archives is not None and forum(archives) != posts:
        raise ValueError("Capital evidence changed")
    receipts = {}
    for goal in OBJECTIVES:
        with TemporaryDirectory() as folder_name:
            delivery = propose(
                Path(folder_name).resolve(),
                statements=posts,
                actions={name: name for name in RULES},
                prompt=prompt(goal),
                port=port,
                capture=folder / f"{goal}.json",
            )
        print(goal, *inspect_seed(posts, delivery), flush=True)
        receipts[goal] = {
            **delivery,
            "posts": fingerprint(posts),
            "target": fingerprint(prompt(goal)),
        }
    path = folder / "seeds.json"
    if port is not None:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(receipts, stream, indent=2, sort_keys=True)
            stream.write("\n")
    elif receipts != json.loads(path.read_text("utf8")):
        raise ValueError("KSI transfer replay failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ksi-dir", required=True, type=Path)
    parser.add_argument("--records", type=Path, default=TRANSFER)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--local-port", type=int)
    args = parser.parse_args()
    require_checkout(args.ksi_dir.resolve())
    reproduce(args.records, args.archives, args.local_port)


if __name__ == "__main__":
    main()
