"""Versioned key-value memory constructed from the two native Memory routes."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from . import models as m
from .client import AsyncMetagraphClient, MetagraphError

MemoryKind = Literal["Working", "Episodic", "Semantic"]
MARKER = "mg-sdk:v1"
KEY_PREFIX = "mg-sdk:key:"
AXES = ("agent_id", "user_id", "session_id", "task_id")


class ScanLimitExceeded(MetagraphError):
    """The API has no cursor for memory search and the scan may be incomplete."""


class _Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str
    value: dict[str, JsonValue] | None


@dataclass(frozen=True)
class MemoryRecord:
    key: str
    value: dict[str, JsonValue] | None
    item: m.MemoryItemDto
    created_at: datetime
    score: float | None = None

    @property
    def deleted(self) -> bool:
        return self.value is None


@dataclass(frozen=True)
class MemoryRecall:
    """Result and provenance of a key lookup pinned to one storage revision."""

    scope: m.MemoryScopeDto
    key: str
    kind: MemoryKind
    snapshot_revision: int
    record: MemoryRecord | None

    @property
    def state(self) -> Literal["found", "deleted", "missing"]:
        if self.record is None:
            return "missing"
        return "deleted" if self.record.deleted else "found"

    def evidence(self) -> dict[str, JsonValue]:
        """Trace the lookup without serializing the recalled document itself."""
        result: dict[str, JsonValue] = {
            "scope": self.scope.wire(),
            "key": self.key,
            "kind": self.kind,
            "snapshotRevision": self.snapshot_revision,
            "state": self.state,
        }
        if self.record is not None:
            item = self.record.item
            result.update(
                {
                    "recordId": item.id,
                    "keyId": item.key_id,
                    "recordRevision": item.revision,
                    "source": item.source,
                    "author": item.author,
                    "createdAtUtc": item.created_at_utc.isoformat(),
                }
            )
        return result


def _validate_scope(scope: m.MemoryScopeDto) -> None:
    if not scope.agent_id or any(getattr(scope, field) == "" for field in AXES):
        raise ValueError("namespace coordinates must be nonempty")


def _key_tag(key: str) -> str:
    if not key or len(key) > 1024:
        raise ValueError("key must have 1 to 1024 characters")
    return KEY_PREFIX + hashlib.sha256(key.encode()).hexdigest()


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold()))


def _rank(value: dict, query: str | None) -> float | None:
    if not query:
        return None
    terms = _tokens(query)
    content = _tokens(json.dumps(value, ensure_ascii=False))
    return len(terms & content) / len(terms) if terms else 0.0


class Memory:
    def __init__(self, client: AsyncMetagraphClient, *, scan_limit: int = 1000):
        if scan_limit < 1:
            raise ValueError("scan_limit must be positive")
        self.client = client
        self.scan_limit = scan_limit

    async def put(
        self,
        scope: m.MemoryScopeDto,
        key: str,
        value: dict[str, JsonValue],
        *,
        kind: MemoryKind = "Semantic",
        tags: Sequence[str] = (),
        source: str | None = None,
        author: str | None = None,
    ) -> m.MemoryItemDto:
        """Append a value. Last committed version wins for the same scope/kind/key."""
        if not isinstance(value, dict):
            raise TypeError("value must be a JSON object")
        return await self._append(scope, key, value, kind, tags, source, author)

    update = put

    async def delete(
        self,
        scope: m.MemoryScopeDto,
        key: str,
        *,
        kind: MemoryKind = "Semantic",
        source: str | None = None,
        author: str | None = None,
    ) -> m.MemoryItemDto:
        """Append a tombstone. Historical reads remain available."""
        return await self._append(scope, key, None, kind, (), source, author)

    async def _append(
        self,
        scope: m.MemoryScopeDto,
        key: str,
        value: dict[str, JsonValue] | None,
        kind: MemoryKind,
        tags: Sequence[str],
        source: str | None,
        author: str | None,
    ) -> m.MemoryItemDto:
        _validate_scope(scope)
        if any(tag.startswith("mg-sdk:") for tag in tags):
            raise ValueError("mg-sdk: is reserved for internal tags")
        key_tag = _key_tag(key)
        entry = _Entry(key=key, value=value)
        # Reject NaN and infinity instead of silently turning them into null.
        content = json.dumps(entry.model_dump(), ensure_ascii=False, allow_nan=False)
        return await self.client.put_memory(
            m.MemoryPutRequest(
                scope=scope,
                memory_kind=kind,
                key=key,
                content=content,
                tags=[MARKER, key_tag, *dict.fromkeys(tags)],
                source=source,
                author=author,
            )
        )

    async def _scan(
        self,
        scope: m.MemoryScopeDto,
        kind: MemoryKind,
        revision: int | None,
        *,
        key: str | None = None,
        descendants: bool = False,
    ) -> list[tuple[m.MemoryItemDto, _Entry]]:
        _validate_scope(scope)
        tags = [MARKER, _key_tag(key)] if key is not None else [MARKER]
        items = await self.client.search_memory(
            m.MemorySearchRequest(
                scope=scope,
                memory_kind=kind,
                tags=tags,
                revision=revision,
                limit=self.scan_limit + 1,
            )
        )
        if len(items) > self.scan_limit:
            raise ScanLimitExceeded("Memory search has no pagination. Narrow the scope or key.")
        result = []
        for item in items:
            if item.memory_kind != kind or not set(tags).issubset(item.tags or ()):
                continue
            if revision is not None and item.revision > revision:
                continue
            if descendants:
                if any(
                    getattr(item.scope, field) != getattr(scope, field)
                    for field in AXES
                    if getattr(scope, field) is not None
                ):
                    continue
            elif scope != item.scope:
                continue
            entry = _Entry.model_validate_json(item.content)
            if _key_tag(entry.key) not in (item.tags or ()) or (
                key is not None and entry.key != key
            ):
                continue
            result.append((item, entry))
        return sorted(result, key=lambda row: (row[0].revision, row[0].id))

    async def history(
        self,
        scope: m.MemoryScopeDto,
        key: str,
        *,
        kind: MemoryKind = "Semantic",
        revision: int | None = None,
    ) -> list[MemoryRecord]:
        rows = await self._scan(scope, kind, revision, key=key)
        if not rows:
            return []
        records = []
        created = None
        for item, entry in rows:
            created = created or item.created_at_utc
            records.append(MemoryRecord(key, entry.value, item, created))
            if entry.value is None:
                created = None
        return records

    async def get(
        self,
        scope: m.MemoryScopeDto,
        key: str,
        *,
        kind: MemoryKind = "Semantic",
        revision: int | None = None,
    ) -> MemoryRecord | None:
        history = await self.history(scope, key, kind=kind, revision=revision)
        return history[-1] if history and not history[-1].deleted else None

    async def recall(
        self,
        scope: m.MemoryScopeDto,
        key: str,
        *,
        kind: MemoryKind = "Semantic",
        revision: int | None = None,
    ) -> MemoryRecall:
        """Read a fact and its proof together at a specific or current revision."""
        _validate_scope(scope)
        _key_tag(key)
        snapshot = (await self.client.head()).revision if revision is None else revision
        history = await self.history(scope, key, kind=kind, revision=snapshot)
        return MemoryRecall(scope, key, kind, snapshot, history[-1] if history else None)

    async def recall_many(
        self,
        scope: m.MemoryScopeDto,
        keys: Sequence[str],
        *,
        kind: MemoryKind = "Semantic",
        revision: int | None = None,
    ) -> list[MemoryRecall]:
        """Read several facts in input order with provenance from one snapshot."""
        if isinstance(keys, (str, bytes)):
            raise TypeError("Pass a sequence of memory keys")
        keys = tuple(keys)
        _validate_scope(scope)
        for key in keys:
            _key_tag(key)
        if not keys:
            return []
        snapshot = (await self.client.head()).revision if revision is None else revision
        results = {
            key: await self.recall(scope, key, kind=kind, revision=snapshot)
            for key in dict.fromkeys(keys)
        }
        return [results[key] for key in keys]

    async def search(
        self,
        scope: m.MemoryScopeDto,
        query: str | None = None,
        *,
        kind: MemoryKind = "Semantic",
        tags: Sequence[str] = (),
        revision: int | None = None,
        limit: int = 20,
    ) -> list[MemoryRecord]:
        if limit < 0:
            raise ValueError("limit must be nonnegative")
        return (await self._active(scope, kind, revision, query, tags=tags))[:limit]

    async def _active(
        self,
        scope: m.MemoryScopeDto,
        kind: MemoryKind,
        revision: int | None,
        query: str | None,
        *,
        tags: Sequence[str] = (),
        descendants: bool = False,
    ) -> list[MemoryRecord]:
        rows = await self._scan(scope, kind, revision, descendants=descendants)
        first_seen = {}
        latest = {}
        for item, entry in rows:
            identity = (tuple(getattr(item.scope, field) for field in AXES), entry.key)
            if entry.value is None:
                first_seen.pop(identity, None)
            else:
                first_seen.setdefault(identity, item.created_at_utc)
            latest[identity] = (item, entry)
        result = []
        for identity, (item, entry) in latest.items():
            if entry.value is None or not set(tags).issubset(item.tags or ()):
                continue
            score = _rank(entry.value, query)
            if score == 0:
                continue
            result.append(MemoryRecord(entry.key, entry.value, item, first_seen[identity], score))
        return sorted(
            result, key=lambda match: (match.score or 0, match.item.revision), reverse=True
        )
