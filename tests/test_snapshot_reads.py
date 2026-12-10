import asyncio

from metagraph_memory import AsyncMetagraphClient, Memory
from metagraph_memory.models import MemoryScopeDto


def test_recall_many_keeps_one_revision_across_a_concurrent_write(api, monkeypatch):
    async def verify():
        async with AsyncMetagraphClient(api) as reader, AsyncMetagraphClient(api) as writer:
            scope = MemoryScopeDto(agent_id="a", user_id="alice", session_id="s", task_id="t")
            other = scope.model_copy(update={"user_id": "bob"})
            memory = Memory(writer)
            first = await memory.put(scope, "language", {"text": "Python"}, kind="Working")
            await memory.put(scope, "format", {"text": "JSON"}, kind="Working", source="task")
            await memory.put(other, "unknown", {"text": "foreign"}, kind="Working")
            snapshot = await memory.delete(scope, "region", kind="Working")
            search = reader.search_memory
            head = reader.head
            revisions = []
            head_calls = 0

            async def observe_search(request):
                rows = await search(request)
                revisions.append(request.revision)
                if len(revisions) == 1:
                    await memory.update(scope, "format", {"text": "CSV"}, kind="Working")
                return rows

            async def observe_head():
                nonlocal head_calls
                head_calls += 1
                return await head()

            monkeypatch.setattr(reader, "search_memory", observe_search)
            monkeypatch.setattr(reader, "head", observe_head)

            context = Memory(reader)
            assert await context.recall_many(scope, [], kind="Working") == []
            assert head_calls == 0
            keys = ["language", "format", "region", "unknown", "language"]
            rows = await context.recall_many(scope, keys, kind="Working")
            assert head_calls == 1
            assert revisions == [snapshot.revision] * 4
            assert [row.key for row in rows] == keys
            assert [row.state for row in rows] == ["found", "found", "deleted", "missing", "found"]
            assert rows[0].record.item.id == rows[4].record.item.id == first.id
            assert rows[1].record.value == {"text": "JSON"}
            assert rows[1].evidence()["source"] == "task"
            assert rows[2].evidence()["recordId"] == snapshot.id
            assert all(row.snapshot_revision == snapshot.revision for row in rows)

            newer = await context.recall_many(scope, ["format"], kind="Working")
            assert newer[0].record.value == {"text": "CSV"}
            previous = await context.recall_many(
                scope, ["format"], kind="Working", revision=snapshot.revision
            )
            assert previous[0].record.value == {"text": "JSON"}
            assert head_calls == 2

    asyncio.run(verify())
