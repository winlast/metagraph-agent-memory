"""Async HTTP client. Endpoint-specific DTOs are in metagraph_memory.models."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from math import isfinite
from typing import Self, TypeVar
from urllib.parse import quote

import httpx
from pydantic import TypeAdapter, ValidationError

from . import models as m
from ._resilience import CircuitBreakerConfig, _CircuitBreaker
from .query_text import compile_query

T = TypeVar("T")
GepId = str | int
TextExecutor = Callable[[str, int | None], Awaitable[m.StructuredQueryResponse]]
LOG = logging.getLogger(__name__)
API = "/api/v1"
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
_UPSTREAM_FAILURE = {500, 502, 503, 504}


class MetagraphError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, detail: object = None):
        super().__init__(message)
        self.status = status
        self.detail = detail


class NotFound(MetagraphError):
    pass


class Conflict(MetagraphError):
    pass


class TransportError(MetagraphError):
    pass


class InvalidResponse(MetagraphError):
    pass


class CircuitOpenError(MetagraphError):
    """The circuit is cooling down or another recovery request is in flight."""

    def __init__(self, retry_after: float):
        super().__init__("Metagraph circuit is open")
        self.retry_after = retry_after


def _is_outage(error: MetagraphError) -> bool:
    return error.status in _UPSTREAM_FAILURE or isinstance(
        error.__cause__,
        (
            httpx.NetworkError,
            httpx.ConnectTimeout,
            httpx.ReadTimeout,
            httpx.WriteTimeout,
            httpx.RemoteProtocolError,
            httpx.ProxyError,
        ),
    )


class AsyncMetagraphClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:5080",
        *,
        timeout: float = 5,
        retries: int = 2,
        token: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        trust_env: bool = True,
        text_executor: TextExecutor | None = None,
        circuit_breaker: CircuitBreakerConfig | None = None,
    ):
        url = httpx.URL(base_url)
        if url.scheme not in {"http", "https"} or not url.host or url.query or url.fragment:
            raise ValueError("base_url must be an absolute HTTP(S) URL without a query or fragment")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be finite and positive")
        if type(retries) is not int or not 0 <= retries <= 5:
            raise ValueError("retries must be an integer between 0 and 5")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout,
            headers=headers,
            transport=transport,
            trust_env=trust_env,
        )
        self.retries = retries
        self.text_executor = text_executor
        self._circuit = _CircuitBreaker(circuit_breaker) if circuit_breaker else None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        response_type: type[T],
        *,
        body: m.WireModel | None = None,
        params: dict | None = None,
        read: bool = False,
    ) -> T:
        attempts = 1 + (self.retries if read or method == "GET" else 0)
        circuit = self._circuit
        if circuit is None:
            return await self._exchange(method, path, response_type, attempts, body, params)
        permit = circuit.admit()
        if permit is None:
            raise CircuitOpenError(circuit.retry_after)

        outage = None
        try:
            result = await self._exchange(
                method,
                path,
                response_type,
                1 if permit.probe else attempts,
                body,
                params,
            )
        except MetagraphError as error:
            outage = _is_outage(error)
            raise
        else:
            outage = False
            return result
        finally:
            circuit.complete(permit, outage)

    async def _exchange(
        self,
        method: str,
        path: str,
        response_type: type[T],
        attempts: int,
        body: m.WireModel | None,
        params: dict | None,
    ) -> T:
        query = {key: value for key, value in (params or {}).items() if value is not None}
        for attempt in range(attempts):
            if attempt:
                await asyncio.sleep(0.10 * 2 ** (attempt - 1))
            try:
                response = await self._http.request(
                    method,
                    path.lstrip("/"),
                    params=query,
                    json=body.wire() if body else None,
                )
            except httpx.RequestError as exc:
                if attempt + 1 == attempts:
                    raise TransportError(f"{method} failed: {type(exc).__name__}") from exc
                continue
            status = response.status_code
            LOG.debug("Metagraph %s status=%d attempt=%d", method, status, attempt + 1)
            if status in _RETRYABLE_STATUS and attempt + 1 < attempts:
                continue
            if not response.is_success:
                error = {404: NotFound, 409: Conflict}.get(status, MetagraphError)
                try:
                    detail = response.json()
                except ValueError:
                    detail = None
                raise error(f"{method}: HTTP {status}", status=status, detail=detail)
            try:
                return TypeAdapter(response_type).validate_json(response.content)
            except ValidationError as exc:
                raise InvalidResponse(
                    f"{method}: response violates the DTO", status=status
                ) from exc
        raise AssertionError("request loop must return or raise")

    async def health(self) -> m.HealthResponse:
        return await self._request("GET", "/health", m.HealthResponse)

    async def head(self) -> m.RevisionInfo:
        return await self._request("GET", API + "/revisions/head", m.RevisionInfo)

    async def create_element(self, request: m.CreateElementRequest) -> m.ElementMutationResponse:
        return await self._request(
            "POST", API + "/elements", m.ElementMutationResponse, body=request
        )

    async def get_element(
        self,
        element_id: GepId,
        *,
        revision: int | None = None,
        include_children: bool = True,
        include_links: bool = False,
    ) -> m.MetagraphElementDto:
        return await self._request(
            "GET",
            self._element_path(element_id),
            m.MetagraphElementDto,
            params={
                "revision": revision,
                "includeChildren": include_children,
                "includeLinks": include_links,
            },
        )

    async def update_element(
        self,
        element_id: GepId,
        request: m.UpdateElementRequest,
    ) -> m.ElementMutationResponse:
        return await self._request(
            "PATCH",
            self._element_path(element_id),
            m.ElementMutationResponse,
            body=request,
        )

    async def subgraph(
        self,
        element_id: GepId,
        *,
        revision: int | None = None,
        max_depth: int = 2,
        follow_containment: bool = True,
        follow_edges: bool = True,
    ) -> m.SubgraphDto:
        if not 1 <= max_depth <= 10:
            raise ValueError("max_depth must be between 1 and 10")
        return await self._request(
            "GET",
            self._element_path(element_id) + "/subgraph",
            m.SubgraphDto,
            params={
                "revision": revision,
                "maxDepth": max_depth,
                "followContainment": follow_containment,
                "followEdges": follow_edges,
            },
        )

    async def intern_key(self, request: m.InternKeyRequest) -> m.InternKeyResponse:
        return await self._request(
            "POST",
            API + "/multidimensional/keys/intern",
            m.InternKeyResponse,
            body=request,
        )

    async def slice(
        self, request: m.MultidimensionalSliceRequest
    ) -> m.MultidimensionalSliceResponse:
        return await self._request(
            "POST",
            API + "/multidimensional/slice",
            m.MultidimensionalSliceResponse,
            body=request,
            read=True,
        )

    async def mutate_link(self, request: m.LinkMutationRequest) -> m.ElementMutationResponse:
        return await self._request("POST", API + "/links", m.ElementMutationResponse, body=request)

    async def query(self, request: m.StructuredQueryRequest) -> m.StructuredQueryResponse:
        return await self._request(
            "POST",
            API + "/query/structured",
            m.StructuredQueryResponse,
            body=request,
            read=True,
        )

    async def query_text(
        self,
        text: str,
        *,
        revision: int | None = None,
    ) -> m.StructuredQueryResponse:
        """Translate the built-in subset or use the configured MetaQuery executor."""
        if self.text_executor is not None:
            return await self.text_executor(text, revision)
        query = compile_query(text, revision=revision)
        return query.project(await self.query(query.request))

    async def history(
        self,
        element_id: GepId,
        *,
        from_revision: int | None = None,
        to_revision: int | None = None,
    ) -> m.HistoryResponse:
        return await self._request(
            "GET",
            f"{API}/history/elements/{quote(str(element_id), safe='')}",
            m.HistoryResponse,
            params={"fromRevision": from_revision, "toRevision": to_revision},
        )

    async def put_memory(self, request: m.MemoryPutRequest) -> m.MemoryItemDto:
        return await self._request("POST", API + "/memory/items", m.MemoryItemDto, body=request)

    async def search_memory(self, request: m.MemorySearchRequest) -> list[m.MemoryItemDto]:
        return await self._request(
            "POST",
            API + "/memory/search",
            list[m.MemoryItemDto],
            body=request,
            read=True,
        )

    async def create_proposal(self, request: m.CreateProposalRequest) -> m.ProposalDto:
        return await self._request("POST", API + "/proposals", m.ProposalDto, body=request)

    async def decide_proposal(
        self,
        proposal_id: str,
        request: m.ProposalDecisionRequest,
    ) -> m.ProposalDto:
        return await self._request(
            "POST",
            f"{API}/proposals/{quote(proposal_id, safe='')}/decision",
            m.ProposalDto,
            body=request,
        )

    async def events(
        self,
        since_revision: int,
        *,
        event_types: Sequence[str] = (),
    ) -> list[m.StorageEventDto]:
        return await self._request(
            "GET",
            API + "/events/stream",
            list[m.StorageEventDto],
            params={"sinceRevision": since_revision, "eventTypes": list(event_types) or None},
        )

    async def watch(
        self,
        since_revision: int,
        *,
        interval: float = 1,
        event_types: Sequence[str] = (),
    ) -> AsyncIterator[m.StorageEventDto]:
        """Poll complete batches from the revision cursor."""
        if interval <= 0:
            raise ValueError("interval must be positive")
        while True:
            batch = await self.events(since_revision, event_types=event_types)
            for event in sorted(batch, key=lambda event: event.revision):
                if event.revision > since_revision:
                    yield event
            if batch:
                since_revision = max(since_revision, max(event.revision for event in batch))
            await asyncio.sleep(interval)

    @staticmethod
    def _element_path(element_id: GepId) -> str:
        return f"{API}/elements/{quote(str(element_id), safe='')}"
