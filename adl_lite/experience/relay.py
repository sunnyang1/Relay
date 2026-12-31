"""Optional local KSI transport. The recipient must pin the reference independently."""

from __future__ import annotations

import json
from typing import Any, Protocol

from pydantic import Field

from .projection import Knowledge
from .records import Digest, Frozen, Text, Version, canonical, fingerprint

AUTHOR = "adl-lite.experience.candidate"


class Store(Protocol):
    def record_insight(
        self,
        *,
        task_id: str,
        agent_id: str,
        generation: int,
        text: str,
        scope: str,
        confidence: str,
        external_id: str,
    ) -> int: ...
    def query_task(
        self, task_id: str, *, generation: int, entry_types: list[str]
    ) -> dict[str, Any]: ...


class Handover(Frozen):
    """The digest binds policy, aggregate evidence, provenance and revision."""

    stream: Text
    scope: Text
    task: Version
    head: Digest
    digest: Digest
    generation: int = Field(ge=1, strict=True)

    @property
    def address(self) -> str:
        return "adl-experience/" + fingerprint([self.scope, self.task.model_dump(), self.stream])

    @classmethod
    def pin(cls, knowledge: Knowledge, generation: int) -> Handover:
        if knowledge.missing:
            raise ValueError("Incomplete knowledge is not transferable")
        return cls(
            stream=knowledge.stream,
            scope=knowledge.scope,
            task=knowledge.task,
            head=knowledge.head,
            digest=knowledge.digest,
            generation=generation,
        )

    def _entries(self, store: Store) -> list[dict[str, Any]]:
        data = store.query_task(self.address, generation=self.generation, entry_types=["insight"])
        rows = data.get("insights")
        if not isinstance(rows, list):
            raise ValueError("Invalid insight list")
        return rows

    def send(self, store: Store, knowledge: Knowledge) -> bool:
        """Keep generations immutable and verify the readback. No deployment authority."""
        if Handover.pin(knowledge, self.generation) != self:
            raise ValueError("Unexpected aggregate or scope")
        if self._entries(store):
            self.receive(store)
            return False
        payload = {
            "format": "adl-insight/1",
            "deploy": False,
            "knowledge": knowledge.model_dump(mode="json"),
        }
        store.record_insight(
            task_id=self.address,
            agent_id=AUTHOR,
            generation=self.generation,
            text=canonical(payload).decode(),
            scope="task",
            confidence="low",
            external_id=f"{self.address}/{self.generation}/{self.digest}",
        )
        self.receive(store)
        return True

    def receive(self, store: Store) -> Knowledge:
        """Retrieve a pinned historical or current version. Advice still requires a live head."""
        rows = self._entries(store)
        if len(rows) != 1:
            raise ValueError("Missing or ambiguous handover generation")
        row = rows[0]
        if (
            not isinstance(row, dict)
            or row.get("scope") != "task"
            or row.get("agent_id") != AUTHOR
            or row.get("generation") != self.generation
            or not isinstance(row.get("text"), str)
        ):
            raise ValueError("Unexpected source or generation")
        data = json.loads(row["text"])
        if (
            not isinstance(data, dict)
            or set(data) != {"format", "deploy", "knowledge"}
            or data["deploy"] is not False
            or data["format"] != "adl-insight/1"
        ):
            raise ValueError("Invalid candidate payload")
        received = Knowledge.model_validate(data["knowledge"])
        if Handover.pin(received, self.generation) != self:
            raise ValueError("Changed aggregate or wrong scope")
        return received
