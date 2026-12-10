"""Opt-in compatibility probe. It reads a configured API without writing data."""

import asyncio
import os

import pytest

from metagraph_memory import AsyncMetagraphClient
from metagraph_memory.models import StructuredQueryRequest


async def verify_storage(url: str, token: str | None = None) -> None:
    async with AsyncMetagraphClient(url, token=token) as client:
        health = await client.health()
        head = await client.head()
        assert head.revision >= health.head_revision
        result = await client.query(StructuredQueryRequest(revision=head.revision, take=1))
        assert result.revision == head.revision


def test_storage_probe_against_local_contract(api):
    asyncio.run(verify_storage(api))


def test_external_storage():
    url = os.environ.get("METAGRAPH_TEST_URL")
    if not url:
        pytest.skip("METAGRAPH_TEST_URL is not configured")
    asyncio.run(verify_storage(url, token=os.environ.get("METAGRAPH_TEST_BEARER_TOKEN")))
