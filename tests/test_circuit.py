import asyncio

import httpx
import pytest

from metagraph_memory import (
    AsyncMetagraphClient,
    CircuitBreakerConfig,
    CircuitOpenError,
    Conflict,
    MetagraphError,
    _resilience,
)
from metagraph_memory.models import ProposalDecisionRequest

HEALTH = {"status": "Healthy", "headRevision": 3, "engine": "test"}


def test_one_trial_after_exhausted_retries(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(_resilience, "monotonic", lambda: now[0])

    async def verify():
        started, allow_response = asyncio.Event(), asyncio.Event()
        calls = 0

        async def handler(_):
            nonlocal calls
            calls += 1
            if calls <= 4:
                return httpx.Response(503)
            if calls == 5:
                started.set()
                await allow_response.wait()
            return httpx.Response(200, json=HEALTH)

        config = CircuitBreakerConfig(failure_threshold=2, recovery_seconds=5)
        async with AsyncMetagraphClient(
            retries=1,
            circuit_breaker=config,
            transport=httpx.MockTransport(handler),
        ) as client:
            for _ in range(2):
                with pytest.raises(MetagraphError, match="503"):
                    await client.health()
            assert calls == 4  # Two failed operations, each with a read retry.
            with pytest.raises(CircuitOpenError) as exc:
                await client.health()
            assert exc.value.retry_after == 5 and calls == 4

            now[0] += 5
            trial = asyncio.create_task(client.health())
            try:
                await asyncio.wait_for(started.wait(), timeout=1)
                with pytest.raises(CircuitOpenError) as exc:
                    await client.health()
                assert exc.value.retry_after == 0 and calls == 5
            finally:
                allow_response.set()
                await trial

            assert (await client.health()).head_revision == 3
            assert calls == 6

    asyncio.run(verify())


def test_failed_trial_opens_circuit_without_retry(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(_resilience, "monotonic", lambda: now[0])
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(503)

    async def verify():
        async with AsyncMetagraphClient(
            retries=2,
            circuit_breaker=CircuitBreakerConfig(1, 5),
            transport=httpx.MockTransport(handler),
        ) as client:
            with pytest.raises(MetagraphError, match="503"):
                await client.health()
            assert len(calls) == 3
            now[0] += 5
            with pytest.raises(MetagraphError, match="503"):
                await client.health()
            with pytest.raises(CircuitOpenError) as exc:
                await client.health()
            assert len(calls) == 4 and exc.value.retry_after == 5

    asyncio.run(verify())


def test_late_valid_response_does_not_close_open_circuit(monkeypatch):
    monkeypatch.setattr(_resilience, "monotonic", lambda: 100.0)

    async def verify():
        started, allow_response = asyncio.Event(), asyncio.Event()
        calls = 0

        async def handler(_):
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                await allow_response.wait()
                return httpx.Response(200, json=HEALTH)
            return httpx.Response(503)

        async with AsyncMetagraphClient(
            retries=0,
            circuit_breaker=CircuitBreakerConfig(1, 5),
            transport=httpx.MockTransport(handler),
        ) as client:
            stale = asyncio.create_task(client.health())
            try:
                await asyncio.wait_for(started.wait(), timeout=1)
                with pytest.raises(MetagraphError, match="503"):
                    await client.health()
            finally:
                allow_response.set()
                await stale
            with pytest.raises(CircuitOpenError):
                await client.health()
            assert calls == 2

    asyncio.run(verify())


def test_cancelled_trial_releases_its_slot(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(_resilience, "monotonic", lambda: now[0])

    async def verify():
        started, block = asyncio.Event(), asyncio.Event()
        calls = 0

        async def handler(_):
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(503)
            if calls == 2:
                started.set()
                await block.wait()
            return httpx.Response(200, json=HEALTH)

        async with AsyncMetagraphClient(
            retries=0,
            circuit_breaker=CircuitBreakerConfig(1, 5),
            transport=httpx.MockTransport(handler),
        ) as client:
            with pytest.raises(MetagraphError, match="503"):
                await client.health()
            now[0] += 5
            trial = asyncio.create_task(client.health())
            try:
                await asyncio.wait_for(started.wait(), timeout=1)
            finally:
                trial.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await trial
            assert (await client.health()).head_revision == 3

    asyncio.run(verify())


def test_conflict_returns_detail_without_retry_or_opening():
    calls = 0
    detail = {"detail": "Base revision changed", "headRevision": 4}

    def handler(request):
        nonlocal calls
        calls += 1
        if request.method == "POST":
            return httpx.Response(409, json=detail)
        return httpx.Response(200, json=HEALTH)

    async def verify():
        async with AsyncMetagraphClient(
            circuit_breaker=CircuitBreakerConfig(1),
            transport=httpx.MockTransport(handler),
        ) as client:
            with pytest.raises(Conflict) as exc:
                await client.decide_proposal(
                    "p", ProposalDecisionRequest(approve=True, reviewer="r")
                )
            assert exc.value.detail == detail
            assert detail["detail"] not in str(exc.value)
            await client.health()

    asyncio.run(verify())
    assert calls == 2


@pytest.mark.parametrize(
    "kwargs",
    [{"base_url": "/relative"}, {"timeout": float("nan")}, {"retries": 1.5}],
)
def test_invalid_client_configuration(kwargs):
    with pytest.raises(ValueError):
        AsyncMetagraphClient(**kwargs)
