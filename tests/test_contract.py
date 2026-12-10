import asyncio

from metagraph_memory import AsyncMetagraphClient
from metagraph_memory import models as m


def test_concurrent_writes_have_unique_revisions(api):
    async def verify():
        async with AsyncMetagraphClient(api) as client:
            results = await asyncio.gather(
                *[
                    client.put_memory(
                        m.MemoryPutRequest(
                            scope=m.MemoryScopeDto(agent_id="a"),
                            memory_kind="Semantic",
                            content=str(i),
                        )
                    )
                    for i in range(12)
                ]
            )
            assert sorted(result.revision for result in results) == list(range(1, 13))
            assert (await client.head()).revision == 12

    asyncio.run(verify())
