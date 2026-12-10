"""LangGraph BaseStore backed by a trusted agent/user root."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable

from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    PutOp,
    SearchItem,
    SearchOp,
)

from .client import AsyncMetagraphClient
from .memory import Memory, MemoryRecall, MemoryRecord
from .models import MemoryScopeDto


class MetagraphStore(BaseStore):
    supports_ttl = False

    def __init__(self, client_factory: Callable[[], AsyncMetagraphClient], root: tuple[str, str]):
        super().__init__()
        if len(root) != 2 or not all(isinstance(part, str) and part for part in root):
            raise ValueError("root must contain trusted agent and user IDs")
        self._factory = client_factory
        self.root = root

    def _scope(self, namespace: tuple[str, ...]) -> MemoryScopeDto:
        if namespace[:2] != self.root or not 2 <= len(namespace) <= 4 or not all(namespace):
            raise ValueError(
                "namespace must extend the trusted (agent, user) root up to four labels"
            )
        return MemoryScopeDto(
            **dict(
                zip(
                    ("agent_id", "user_id", "session_id", "task_id"),
                    namespace,
                )
            )
        )

    @staticmethod
    def _namespace(scope: MemoryScopeDto) -> tuple[str, ...] | None:
        if scope.user_id is None or (scope.task_id is not None and scope.session_id is None):
            return None
        return tuple(
            v
            for v in (scope.agent_id, scope.user_id, scope.session_id, scope.task_id)
            if v is not None
        )

    def batch(self, ops: Iterable) -> list:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.abatch(ops))
        raise RuntimeError("Use async store methods inside an event loop")

    async def abatch(self, ops: Iterable) -> list:
        async with self._factory() as client:
            memory = Memory(client)
            return [await self._execute(memory, op) for op in ops]

    def get_with_evidence(self, namespace: tuple[str, ...], key: str) -> MemoryRecall:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.aget_with_evidence(namespace, key))
        raise RuntimeError("Use aget_with_evidence inside an event loop")

    async def aget_with_evidence(self, namespace: tuple[str, ...], key: str) -> MemoryRecall:
        scope = self._scope(namespace)
        async with self._factory() as client:
            return await Memory(client).recall(scope, key)

    async def _execute(self, memory: Memory, op):
        if isinstance(op, GetOp):
            record = await memory.get(self._scope(op.namespace), op.key)
            return self._item(record) if record is not None else None
        if isinstance(op, PutOp):
            scope = self._scope(op.namespace)
            if op.ttl is not None or op.index not in (None, False):
                raise ValueError("TTL and vector indexing are unavailable")
            if op.value is None:
                await memory.delete(scope, op.key, source="LangGraph", author=self.root[0])
            else:
                await memory.put(scope, op.key, op.value, source="LangGraph", author=self.root[0])
            return None
        if isinstance(op, SearchOp):
            if op.limit < 0 or op.offset < 0:
                raise ValueError("limit and offset must be nonnegative")
            prefix = (
                self.root
                if self.root[: len(op.namespace_prefix)] == op.namespace_prefix
                else (op.namespace_prefix)
            )
            scope = self._scope(prefix)
            records = await memory._active(scope, "Semantic", None, op.query, descendants=True)
            selected = []
            for record in records:
                namespace = self._namespace(record.item.scope)
                if namespace is None or namespace[: len(prefix)] != prefix:
                    continue
                value = record.value or {}
                if all(
                    key in value and value[key] == expected
                    for key, expected in (op.filter or {}).items()
                ):
                    selected.append(self._item(record, search=True))
            return selected[op.offset : op.offset + op.limit]
        if isinstance(op, ListNamespacesOp):
            if op.limit < 0 or op.offset < 0:
                raise ValueError("limit and offset must be nonnegative")
            records = await memory._active(
                self._scope(self.root),
                "Semantic",
                None,
                None,
                descendants=True,
            )
            namespaces = {self._namespace(record.item.scope) for record in records}
            matched = set()
            for namespace in namespaces:
                if namespace is not None and all(
                    self._match(namespace, cond) for cond in op.match_conditions or ()
                ):
                    matched.add(namespace[: op.max_depth])
            return sorted(matched)[op.offset : op.offset + op.limit]
        raise TypeError(f"Unknown LangGraph store operation: {type(op).__name__}")

    @staticmethod
    def _match(namespace, condition) -> bool:
        path = condition.path
        if not path:
            return True
        if len(path) > len(namespace):
            return False
        labels = (
            namespace[: len(path)] if condition.match_type == "prefix" else namespace[-len(path) :]
        )
        return all(expected == "*" or expected == actual for expected, actual in zip(path, labels))

    def _item(self, record: MemoryRecord, *, search: bool = False) -> Item:
        namespace = self._namespace(record.item.scope)
        assert namespace is not None
        fields = {
            "key": record.key,
            "value": record.value or {},
            "namespace": namespace,
            "created_at": record.created_at,
            "updated_at": record.item.created_at_utc,
        }
        return SearchItem(**fields, score=record.score) if search else Item(**fields)
