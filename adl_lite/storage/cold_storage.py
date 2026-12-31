"""ADL Lite — Cold Storage for EventChain archival.

Migrates historical events to a JSONL archive while preserving genesis and the last N hot
events. Archive files are SHA-256 hashed; the hash is stored in the chain's ARCHIVE event.

Standard-library only: json, hashlib, pathlib.
"""

from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..events.event_hot import storage_marker
from ..models import Event, EventChain, EventType
from .atomic import staged_path

# Scale extras are imported lazily so that base tests never depend on them.
_SCALE_INSTALL_HINT = "Install the scale extras: pip install 'adl-lite[scale]'"


class ColdStorage:
    """Manages JSONL and compressed (zstd+msgpack) cold-storage archives."""

    JSONL_SUFFIX = ".archive.jsonl"
    COMPRESSED_SUFFIX = ".archive.msgpack.zst"

    def __init__(self, base_dir: Path | str = Path(".adl/archives")) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _archive_path(self, concept_id: str, compressed: bool = False) -> Path:
        suffix = self.COMPRESSED_SUFFIX if compressed else self.JSONL_SUFFIX
        path = self.base_dir / f"{concept_id}{suffix}"
        if path.resolve().parent != self.base_dir.resolve():
            raise ValueError("Invalid cold-storage identifier")
        return path

    @staticmethod
    def _ensure_scale_libs() -> tuple[Any, Any]:
        """Return (zstandard, msgpack) or raise a clear ImportError."""
        try:
            import msgpack
            import zstandard

            return zstandard, msgpack
        except ImportError as exc:
            raise ImportError(
                f"Compressed cold storage requires zstandard and msgpack. {_SCALE_INSTALL_HINT}"
            ) from exc

    @staticmethod
    def _hash_file(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def verify_archive(archive_pointer: str, archive_file: str | Path) -> bool:
        """Recompute SHA-256 of *archive_file* and compare with *archive_pointer*."""
        path = Path(archive_file)
        if not path.exists():
            return False
        expected = archive_pointer
        if expected.startswith("sha256:"):
            expected = expected[7:]
        return expected == ColdStorage._hash_file(path)

    def _event_to_dict(self, event: Event) -> dict[str, Any]:
        return {
            "event_id": event.event_id,
            "concept_id": event.concept_id,
            "event_type": event.event_type.value,
            "actor": event.actor,
            "reasoning": event.reasoning,
            "timestamp": event.timestamp,
            "payload": event.payload,
            "previous_event_id": event.previous_event_id,
            "hash": event.hash,
            "_prev_hash": event._prev_hash,
            "proof": event.proof,
            "signature": event.signature,
        }

    @staticmethod
    def _event_from_dict(data: dict[str, Any]) -> Event:
        if not data.get("hash"):
            raise ValueError("Missing archived event hash")
        e = Event(
            event_id=data["event_id"],
            concept_id=data["concept_id"],
            event_type=EventType(data["event_type"]),
            actor=data["actor"],
            reasoning=data["reasoning"],
            timestamp=data["timestamp"],
            payload=data["payload"],
            previous_event_id=data["previous_event_id"],
            hash=data["hash"],
            proof=data.get("proof"),
            signature=data.get("signature", ""),
        )
        e._prev_hash = data.get("_prev_hash", "")
        return e

    def _write_jsonl(self, path: Path, events: list[Event]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for e in events:
                f.write(json.dumps(self._event_to_dict(e), sort_keys=True, default=str) + "\n")

    def _write_compressed(self, path: Path, events: list[Event]) -> None:
        """Write events as a zstd-compressed stream of msgpack objects."""
        zstandard, msgpack = self._ensure_scale_libs()
        buf = io.BytesIO()
        for e in events:
            buf.write(msgpack.packb(self._event_to_dict(e), use_bin_type=True, default=str))
        compressed = zstandard.ZstdCompressor().compress(buf.getvalue())
        path.write_bytes(compressed)

    @staticmethod
    def marker(events: list[Event]) -> Event | None:
        return next(
            (
                e
                for e in reversed(events)
                if storage_marker(e.event_type, e.payload) and e.payload["archived_count"]
            ),
            None,
        )

    def expand(self, events: list[Event]) -> list[Event]:
        """Read only the generation named by the stream. Reconcile exact legacy overlaps."""
        marker = self.marker(events)
        if marker is None:
            return events
        path = Path(marker.payload["archive_file"])
        if path.resolve().parent != self.base_dir.resolve():
            raise ValueError("Archive outside configured cold tier")
        if not self.verify_archive(marker.payload["archive_pointer"], path):
            raise ValueError("Missing or inconsistent cold archive")
        prior = self._read_events(path)
        if len(prior) != marker.payload["archived_count"] or any(
            e.concept_id != marker.concept_id for e in prior
        ):
            raise ValueError("Inconsistent archived prefix")
        by_id = {e.event_id: e for e in prior}
        if len(by_id) != len(prior):
            raise ValueError("Duplicate event in cold archive")
        tail = []
        for event in events[1:]:
            old = by_id.get(event.event_id)
            if old is None:
                tail.append(event)
            elif old != event:
                raise ValueError("Conflicting warm/cold event")
        return [events[0], *prior, *tail]

    def archive(
        self,
        chain: EventChain,
        keep_last_n: int = 10,
        compressed: bool = False,
        *,
        versioned: bool = False,
        expanded: bool = False,
    ) -> Event | None:
        """Retain genesis and the hot tail. SQLite publishes immutable file generations."""
        if keep_last_n < 0:
            raise ValueError("Negative retention")
        if compressed:
            self._ensure_scale_libs()
        with chain._events_lock:
            events = chain.events
            if len(events) <= keep_last_n + 1:
                archived: list[Event] = []
                keep = events
            else:
                if expanded and not chain.verify_expanded():
                    raise ValueError("Relocation requires the complete verified stream")
                full = events if expanded else self.expand(events)
                boundary = len(full) - keep_last_n
                archived = full[1:boundary]
                keep = [full[0], *full[boundary:]]
            archive_path = self._archive_path(chain.concept_id, compressed)
            if versioned:
                archive_path = self._archive_path(
                    f"{chain.concept_id}.archive.{uuid4().hex}", compressed
                ).resolve()
            pointer = ""
            if archived:
                with staged_path(archive_path) as staged:
                    if compressed:
                        self._write_compressed(staged, archived)
                    else:
                        self._write_jsonl(staged, archived)
                    pointer = "sha256:" + self._hash_file(staged)
            marker = Event(
                concept_id=chain.concept_id,
                event_type=EventType.ARCHIVE,
                actor="system",
                timestamp=events[-1].timestamp
                if events
                else datetime.now(timezone.utc).isoformat(),
                reasoning="Cold storage migration",
                payload={
                    "archive_kind": "storage",
                    "archive_pointer": pointer,
                    "archive_file": str(archive_path),
                    "archived_count": len(archived),
                    "compressed": compressed,
                },
            )
            chain.append(marker)
            chain._events = [*keep, marker]
            chain._invalidate_verify_cache()
            return marker

    def unarchive(self, concept_id: str) -> list[Event]:
        """Read the archive for *concept_id* and reconstruct Event objects."""
        compressed_path = self._archive_path(concept_id, compressed=True)
        if compressed_path.exists():
            return self._read_events(compressed_path)
        jsonl_path = self._archive_path(concept_id, compressed=False)
        if not jsonl_path.exists():
            raise FileNotFoundError(f"Archive not found: {jsonl_path}")
        return self._read_events(jsonl_path)

    @classmethod
    def _read_events(cls, path: Path) -> list[Event]:
        if path.name.endswith(cls.COMPRESSED_SUFFIX):
            return cls._read_events_compressed(path)

        events: list[Event] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                events.append(cls._event_from_dict(data))
        return events

    @classmethod
    def _read_events_compressed(cls, path: Path) -> list[Event]:
        """Stream-decompress a zstd+msgpack archive into Event objects."""
        zstandard, msgpack = cls._ensure_scale_libs()
        events: list[Event] = []
        with open(path, "rb") as f:
            decompressor = zstandard.ZstdDecompressor()
            with decompressor.stream_reader(f) as reader:
                unpacker = msgpack.Unpacker(reader, raw=False)
                for obj in unpacker:
                    events.append(cls._event_from_dict(obj))
        return events
