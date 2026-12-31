"""Replay or capture upstream KSI distillation and delivery with a local provider."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .calendar import BUDGETS, METHODS, Month, dump, load, preference
from .offers import KSI_COMMIT, MODEL, action, assertions, canonical, fingerprint, received_offer

RECORDS = Path(__file__).with_name("records")
TARGET = "calendar-receiver"


def require_checkout(root: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("rev-parse", "HEAD") != KSI_COMMIT or git(
        "status", "--porcelain", "--untracked-files=all", "--", "src/ksi"
    ):
        raise ValueError("Expected clean pinned KSI sources")
    sys.path.insert(0, str(root / "src"))
    import ksi

    if Path(ksi.__file__).resolve() != (root / "src/ksi/__init__.py").resolve():
        raise ValueError("Unexpected KSI installation")


def target(days: int) -> str:
    return (
        f"Recommend ONE calendar_group method for predicting high hourly demand after "
        f"{days} days of observations. Choose the lowest reported mean Brier loss. "
        "For text use the literal calendar_group token. Cite its matching post ID and "
        "quote the complete evidence sentence verbatim. State an applicability condition "
        "and a boundary. Use the same post ID in evidence_post_ids."
    )


def _object(**properties: Any) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _one(item: Any) -> dict[str, Any]:
    return {"type": "array", "minItems": 1, "maxItems": 1, "items": item}


def schema(labels: list[str], quotes: list[str]) -> dict[str, Any]:
    post = {"type": "integer", "enum": list(range(1, len(quotes) + 1))}
    evidence = _object(post_id=post, quote={"type": "string", "enum": quotes})
    insight = _object(
        text={"type": "string", "enum": labels},
        applies_when={"type": "string", "minLength": 1, "maxLength": 140},
        does_not_apply_when={"type": "string", "minLength": 1, "maxLength": 140},
        evidence=_one(evidence),
        confidence={"type": "string", "enum": ["low", "medium", "high"]},
    )
    return _object(transferable_insights=_one(insight), evidence_post_ids=_one(post))


def local_call(port: int, request: dict[str, Any]) -> dict[str, Any]:
    with_connection = HTTPConnection("127.0.0.1", port, timeout=240)
    try:
        with_connection.request("GET", "/v1/models")
        response = with_connection.getresponse()
        if response.status != 200 or [Path(m["id"]).name for m in json.load(response)["data"]] != [
            MODEL
        ]:
            raise RuntimeError("Expected one local Qwen model")
        with_connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(request).encode(),
            {"Content-Type": "application/json"},
        )
        response = with_connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local provider returned HTTP {response.status}")
        reply = json.load(response)
        choice = reply["choices"][0]
        return {
            "content": choice["message"]["content"],
            "finish": choice["finish_reason"],
            "usage": reply["usage"],
        }
    finally:
        with_connection.close()


class Receiver:
    """Read the structured seed from the official runtime, without executing free text."""

    def __init__(self, actions: dict[str, str]) -> None:
        self.actions = actions
        self.memory = ""
        self.calls = 0

    def run_task(self, *, agent_seed_package: dict[str, Any], **kwargs: Any) -> str:
        from ksi.runtime.seeding import seed_package_to_memory_md

        self.calls += 1
        if self.calls > 1 or agent_seed_package.get("_kt_mode") != "adapter_transfer":
            raise ValueError("Expected exactly one external seed")
        self.memory = seed_package_to_memory_md(agent_seed_package)
        items = agent_seed_package["cross_task_bundle"]["transferable_insights"]
        if len(items) != 1 or not isinstance(items[0], dict):
            return ""
        literal = items[0].get("text")
        if not isinstance(literal, str) or literal not in self.memory:
            return ""
        return self.actions.get(literal, "")

    def evaluate(self, *, model_output: str, **kwargs: Any) -> dict[str, Any]:
        resolved = model_output in self.actions.values()
        return {"resolved": resolved, "native_score": float(resolved)}

    def call(self, **kwargs: Any) -> Any:
        from ksi.tokens import LLMResponse, TokenUsage

        # One-way handoff. The engine's post-task reflection has no training input.
        return LLMResponse(text="{}", usage=TokenUsage())


def handoff(
    root: Path, prompt: str, actions: dict[str, str], bundle: dict[str, Any]
) -> tuple[str | None, str]:
    import ksi

    if not bundle.get("transferable_insights"):
        return None, ""
    seed = root / "seed.json"
    seed.write_text(canonical({"cross_task": bundle}), encoding="utf-8")
    config = ksi.GenerationConfig(
        num_generations=1,
        num_agents=1,
        max_concurrent_tasks=1,
        max_task_retries=0,
        seed_bundle_path=str(seed),
        knowledge_db_path=str(root / "receiver.sqlite"),
        runtime_db_path=str(root / "runtime.sqlite"),
        per_task_forum_rounds=0,
        cross_task_forum_rounds=0,
        distill_enabled=False,
        drop_solved=False,
        code_commit=KSI_COMMIT,
        model_provider="local",
        scoring_mode="seed_receipt",
    )
    receiver = Receiver(actions)
    traces = ksi.run(
        config,
        [ksi.TaskSpec(id=TARGET, prompt=prompt)],
        runtime=receiver,
        evaluator=receiver,
        llm=receiver,
        working_dir=str(root),
    )
    if len(traces) != 1 or traces[0].error or receiver.calls != 1:
        raise RuntimeError("KSI failed to deliver the seed")
    return traces[0].model_output or None, receiver.memory


def propose(
    root: Path,
    *,
    statements: list[str],
    actions: dict[str, str],
    prompt: str,
    port: int | None,
    capture: Path,
    short: bool = False,
    post_shift: int = 0,
    option_shift: int = 0,
    ranks: list[int] | None = None,
) -> dict[str, Any]:
    from ksi.distillation.cross_task import distill_cross_task
    from ksi.memory.knowledge_store import CROSS_TASK_SENTINEL, KnowledgeStore

    labels = list(actions)
    state: dict[str, Any] = {}

    def provider(
        system: str, user: str, *, json_schema: dict[str, Any], cache_prefix: str = ""
    ) -> str:
        if state:
            raise RuntimeError("Only a single proposal is allowed")
        if short:
            system = "Choose the method requested by the user. Return only the required JSON."
        request = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": cache_prefix + user},
            ],
            "temperature": 0,
            "seed": 17,
            "max_tokens": 480,
            "json_schema": json_schema,
        }
        key = fingerprint(request)
        state["request"] = key
        if port is not None:
            reply = local_call(port, request)
            with capture.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(canonical({"request": key, "reply": reply}) + "\n")
        else:
            saved = json.loads(capture.read_text("utf-8"))
            if saved["request"] != key:
                raise ValueError("Upstream prompt or schema drifted")
            reply = saved["reply"]
        state["reply"] = reply
        return str(reply["content"]) if reply["finish"] == "stop" else ""

    store = KnowledgeStore(str(root / "donor.sqlite"))
    try:
        for i, text in enumerate(statements, 1):
            entry = store.record_post(
                task_id=CROSS_TASK_SENTINEL,
                agent_id=f"score-{i}",
                text=text,
                source_phase="cross_task_forum",
                generation=1,
            )
            if entry != i:
                raise RuntimeError("Unexpected evidence ID")
        page = store.query_task(CROSS_TASK_SENTINEL, generation=1, entry_types=["post"])
        posts = sorted(page["discussion"], key=lambda r: r["id"])
        if [p["text"] for p in posts] != statements:
            raise RuntimeError("Incomplete donor measurements")
        if ranks:
            posts = [
                dict(p, text=p["text"] + f" Verified rank {position} of {len(ranks)} (1 is best).")
                for p, position in zip(posts, ranks, strict=True)
            ]
        posts = posts[post_shift:] + posts[:post_shift]
        distilled = distill_cross_task(
            cross_posts=posts,
            llm=provider,
            bundle_schema=schema(
                labels[option_shift:] + labels[:option_shift],
                statements[option_shift:] + statements[:option_shift],
            ),
            target_task={"id": TARGET, "prompt": prompt},
        )
        if "reply" not in state:
            raise RuntimeError("Missing local model response or mismatched request")
        bundle = distilled.to_dict() if distilled is not None else {}
        if bundle:
            identity = {"generation": 1, "task_id": TARGET, "scope": "cross_task"}
            store.record_distillation(**identity, bundle=bundle)
            saved = store.load_distillation(**identity)
            if not saved or any(saved.get(k) != v for k, v in bundle.items()):
                raise RuntimeError("KSI bundle changed in storage")
            bundle = {k: saved[k] for k in bundle}
    finally:
        store.close()

    received, memory = handoff(root, prompt, actions, bundle)
    return {
        "ksi": KSI_COMMIT,
        "model": MODEL,
        "bundle": bundle,
        "received": received,
        "memory": memory,
        "capture": fingerprint(state),
    }


def generate(
    donor: list[Month],
    root: Path,
    *,
    port: int | None,
    capture: Path,
    condition: str = "ksi",
    shift: int = 0,
) -> dict[str, Any]:
    statements = assertions(donor)
    if condition not in ("ksi", "short", "ranks", "enum") or shift not in range(len(METHODS)):
        raise ValueError("Unknown control")
    days = donor[0].days
    ranks = None
    if condition == "ranks":
        order = sorted(METHODS, key=lambda m: (sum(r.loss[m] for r in donor), preference(m)))
        ranks = [order.index(m) + 1 for m in METHODS]
    seed = propose(
        root,
        statements=list(statements.values()),
        actions={action(m): m for m in METHODS},
        prompt=target(days),
        port=port,
        capture=capture,
        short=condition == "short",
        post_shift=0 if condition == "enum" else shift,
        option_shift=shift if condition == "enum" else 0,
        ranks=ranks,
    )
    return {"days": days, "donor": fingerprint(dump(donor)), "statements": statements, **seed}


def reproduce(records: Path, port: int | None) -> None:
    capital = load(RECORDS / "capital.jsonl", "capital")
    for days in BUDGETS:
        donor = [r for r in capital if r.days == days]
        capture = records / f"qwen-{days}.json"
        receipt = records / f"seed-{days}.json"
        with TemporaryDirectory() as folder:
            delivery = generate(donor, Path(folder).resolve(), port=port, capture=capture)
        offer = received_offer(donor, delivery)
        if port is not None:
            with receipt.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(canonical(delivery) + "\n")
        elif json.loads(receipt.read_text("utf-8")) != delivery:
            raise ValueError("Upstream replay diverged from the archived seed")
        print(f"{days}d {offer.method} {offer.evidence} {offer.reference[:12]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ksi-dir", type=Path, required=True)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--local-port", type=int, help="Opt in to new loopback llama.cpp calls")
    args = parser.parse_args()
    require_checkout(args.ksi_dir.resolve())
    if args.local_port is not None:
        if not 1 <= args.local_port <= 65535 or args.records.resolve() == RECORDS.resolve():
            parser.error("For capture supply a loopback port and a fresh --records directory")
        args.records.mkdir(parents=True, exist_ok=False)
    reproduce(args.records, args.local_port)


if __name__ == "__main__":
    main()
