import asyncio
import json

import pytest

from metagraph_memory import AsyncMetagraphClient, Memory
from metagraph_memory.models import MemoryScopeDto
from metagraph_memory.semantic import semantic_search


def test_embedding_sees_only_current_visible_entries(api):
    async def verify():
        async with AsyncMetagraphClient(api) as client:
            memory = Memory(client)
            alice = MemoryScopeDto(agent_id="a", user_id="alice")
            bob = alice.model_copy(update={"user_id": "bob"})
            prior = await memory.put(alice, "record", {"text": "old"})
            await memory.put(alice, "record", {"text": "new"})
            await memory.put(alice, "deleted", {"text": "gone"})
            await memory.delete(alice, "deleted")
            await memory.put(bob, "secret", {"text": "foreign"})

            async def embed(texts):
                assert texts[0] == "query" and len(texts) == 2
                assert json.loads(texts[1]) == {"text": "new"}
                return [[1, 0], [1, 0]]

            result = await semantic_search(memory, alice, "query", embed)
            assert result[0].value == {"text": "new"}
            assert result[0].score == pytest.approx(1)

            async def old_embed(texts):
                assert json.loads(texts[1]) == {"text": "old"}
                return [[1, 0], [0, 1]]

            assert not await semantic_search(
                memory, alice, "query", old_embed, revision=prior.revision
            )

            async def invalid_embed(_):
                return [[1], [1, 0]]

            with pytest.raises(ValueError, match="dimensions"):
                await semantic_search(memory, alice, "query", invalid_embed)

    asyncio.run(verify())
