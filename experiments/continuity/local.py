"""One local, constrained first proposal per request. No remote APIs or tool calls."""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import secrets
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .cases import CALIBRATION, LETTERS, PANELS, PHASES, Query, digest, fingerprint, make_cases

MODELS = {
    "general": (
        "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    ),
    "q3": (
        "Qwen3-0.6B-Q8_0.gguf",
        "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
    ),
    "smol": (
        "smollm2-1.7b-instruct-q4_k_m.gguf",
        "decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33",
    ),
    "coder": (
        "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        "724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7",
    ),
}
SETTINGS = {
    "chat_template_kwargs": {"enable_thinking": False},
    "temperature": 0,
    "max_tokens": 1,
    "seed": 17,
    "grammar": "root ::= [ABCDE]",
    "logprobs": True,
    "top_logprobs": 64,
    "cache_prompt": True,
}


class Local:
    def __init__(self, port: int, token: str) -> None:
        self.port = port
        self.token = token

    def request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            conn.request(
                "GET" if payload is None else "POST",
                path,
                body=None if payload is None else json.dumps(payload),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.token}",
                },
            )
            response = conn.getresponse()
            data = response.read()
            if response.status != 200:
                raise OSError(f"Local server returned {response.status}")
            result: dict[str, Any] = json.loads(data)
            return result
        finally:
            conn.close()

    def propose(self, q: Query) -> dict[str, Any]:
        prompt = q.prompt()
        started = time.perf_counter()
        result = self.request(
            "/v1/chat/completions",
            {
                **SETTINGS,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        elapsed = time.perf_counter() - started
        item = result["choices"][0]
        letter = item["message"]["content"]
        usage = result["usage"]
        if len(letter) != 1 or letter not in LETTERS or usage["completion_tokens"] != 1:
            raise ValueError("Invalid local proposal")
        top = item["logprobs"]["content"][0]["top_logprobs"]
        logs = {e["token"]: e["logprob"] for e in top if math.isfinite(e["logprob"])}
        if letter not in logs:
            raise ValueError("Missing chosen log probability")
        floor = min(logs.values())
        by_label = [0.0] * len(LETTERS)
        for c, index in zip(LETTERS, q.order, strict=True):
            by_label[index] = round(logs.get(c, floor) - logs[letter], 5)
        if max(by_label) > 0.001:
            raise ValueError("Output inconsistent with unmasked scores")
        return {
            "id": q.uid,
            "request": digest(prompt),
            "choice": q.order[LETTERS.index(letter)],
            "scores": by_label,
            "missing": sum(c not in logs for c in LETTERS),
            "input": usage["prompt_tokens"],
            "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            "ms": round(elapsed * 1000, 2),
        }


@contextmanager
def server(executable: Path, model: Path) -> Iterator[Local]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    client = Local(port, secrets.token_hex(20))
    args = [
        str(executable.resolve()),
        "-m",
        str(model.resolve()),
        "--offline",
        "--no-ui",
        "--no-ui-mcp-proxy",
        "--host",
        "127.0.0.1",
        "--api-key",
        client.token,
        "--port",
        str(port),
        "-c",
        "1024",
        "-np",
        "1",
        "-ngl",
        "0",
        "-t",
        "5",
        "-tb",
        "7",
        "-b",
        "256",
        "-ub",
        "128",
        "--cache-ram",
        "32",
        "--reasoning",
        "off",
    ]
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "SYSTEMROOT",
            "WINDIR",
            "PATH",
            "TMP",
            "TEMP",
            "COMSPEC",
            "LOCALAPPDATA",
            "USERPROFILE",
        }
    }
    child = subprocess.Popen(
        args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        env=env,
        cwd=executable.resolve().parent,
    )
    try:
        for _ in range(240):
            if child.poll() is not None:
                raise RuntimeError("Local model server exited")
            try:
                if client.request("/health").get("status") == "ok":
                    break
            except OSError:
                pass
            time.sleep(0.25)
        else:
            raise TimeoutError("Local model server did not become ready")
        yield client
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def collect(
    root: Path, output: Path, executable: Path, weights: Path, model: str, phases: list[str]
) -> None:
    if fingerprint(weights) != MODELS[model][1]:
        raise ValueError("Wrong local weight digest")
    output.mkdir(parents=True, exist_ok=True)
    with server(executable, weights) as client:
        for phase in phases:
            rows = make_cases(root, phase)
            file = output / f"{phase}-{model}.jsonl"
            header = {
                "phase": phase,
                "model": model,
                "weights": MODELS[model][1],
                "server": fingerprint(executable),
                "settings": SETTINGS,
            }
            print(model, phase, len(rows), flush=True)
            with file.open("x", encoding="utf-8", newline="\n") as stream:
                print(json.dumps(header), file=stream)
                for i, row in enumerate(rows, 1):
                    obs = client.propose(row.query)
                    print(json.dumps(obs, separators=(",", ":")), file=stream, flush=True)
                    if i % 150 == 0:
                        print(model, phase, i, flush=True)
            if phase == CALIBRATION:
                records = [json.loads(line) for line in file.read_bytes().splitlines()[1:]]
                hits = sum(r["choice"] == c.truth for r, c in zip(records, rows, strict=True))
                print(
                    model, "hits", hits, "missing", sum(r["missing"] for r in records), flush=True
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("phases", choices=(*PHASES, *PANELS), nargs="+")
    a = parser.parse_args()
    collect(a.root, a.output, a.executable, a.weights, a.model, a.phases)


if __name__ == "__main__":
    main()
