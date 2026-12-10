import asyncio

import httpx
import pytest

from metagraph_memory import AsyncMetagraphClient, Conflict, MetagraphError
from metagraph_memory.client import InvalidResponse, TransportError
from metagraph_memory.models import (
    CreateElementRequest,
    MemoryScopeDto,
    MemorySearchRequest,
    ProposalDecisionRequest,
    StructuredQueryResponse,
    TypedLiteralDto,
)


def test_quote_identifier_and_forward_revision():
    def reply(request):
        assert request.url.raw_path == (
            b"/gateway/api/v1/elements/Atom%231024?revision=7&includeChildren=true&includeLinks=false"
        )
        return httpx.Response(
            200,
            json={
                "id": "Atom#1024",
                "kind": "Atom",
                "type": "Task",
                "revision": 7,
                "attributes": {},
            },
        )

    async def verify():
        async with AsyncMetagraphClient(
            "http://example.test/gateway",
            transport=httpx.MockTransport(reply),
        ) as client:
            assert (await client.get_element("Atom#1024", revision=7)).revision == 7

    asyncio.run(verify())


def test_retry_reading_post_but_never_retry_writes():
    calls = []

    def reply(request):
        calls.append(request.url.path)
        if len(calls) == 1 or request.url.path.endswith("/elements"):
            return httpx.Response(503)
        return httpx.Response(200, json=[])

    async def verify():
        async with AsyncMetagraphClient(transport=httpx.MockTransport(reply)) as client:
            assert (
                await client.search_memory(
                    MemorySearchRequest(
                        scope=MemoryScopeDto(agent_id="a"),
                    )
                )
                == []
            )
            with pytest.raises(MetagraphError, match="503"):
                await client.create_element(CreateElementRequest(type="Task"))

    asyncio.run(verify())
    assert calls == ["/api/v1/memory/search"] * 2 + ["/api/v1/elements"]


@pytest.mark.parametrize(
    ("response", "error"),
    [(httpx.Response(409), Conflict), (httpx.Response(200, json={}), InvalidResponse)],
)
def test_typed_errors(response, error):
    async def verify():
        async with AsyncMetagraphClient(
            transport=httpx.MockTransport(lambda _: response)
        ) as client:
            with pytest.raises(error):
                await client.decide_proposal(
                    "id", ProposalDecisionRequest(approve=True, reviewer="r")
                )

    asyncio.run(verify())


def test_timeout_and_text_executor():
    def timeout(request):
        raise httpx.ReadTimeout("timeout", request=request)

    async def execute(source, revision):
        assert (source, revision) == ("some MetaQuery", 8)
        return StructuredQueryResponse(revision=revision, total_count=0)

    async def verify():
        async with AsyncMetagraphClient(
            transport=httpx.MockTransport(timeout),
            retries=0,
            text_executor=execute,
        ) as client:
            with pytest.raises(TransportError):
                await client.health()
            assert (await client.query_text("some MetaQuery", revision=8)).revision == 8

    asyncio.run(verify())


def test_literal_null_is_preserved_in_nested_wire_model():
    request = CreateElementRequest(
        type="Task",
        attributes={"nullable": TypedLiteralDto(data_type="string", value=None)},
    )
    assert request.wire()["attributes"]["nullable"] == {"dataType": "string", "value": None}
