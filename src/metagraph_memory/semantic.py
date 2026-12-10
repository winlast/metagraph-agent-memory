"""Optional embedding-based ranking over the visible memory snapshot."""

from __future__ import annotations

import json
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace

import httpx
from pydantic import BaseModel

from .memory import Memory, MemoryKind, MemoryRecord
from .models import MemoryScopeDto

Embed = Callable[[Sequence[str]], Awaitable[list[list[float]]]]


class _Embeddings(BaseModel):
    embeddings: list[list[float]]


class OllamaEmbedder:
    def __init__(
        self,
        model: str,
        *,
        url: str = "http://127.0.0.1:11434",
        timeout: float = 30,
    ):
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout

    async def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        async with httpx.AsyncClient(timeout=self.timeout, trust_env=False) as http:
            for start in range(0, len(texts), 16):
                response = await http.post(
                    self.url + "/api/embed",
                    json={"model": self.model, "input": list(texts[start : start + 16])},
                )
                response.raise_for_status()
                vectors.extend(_Embeddings.model_validate_json(response.content).embeddings)
        return vectors


def unit(vector: Sequence[float]) -> list[float]:
    length = math.hypot(*vector)
    if not length or not math.isfinite(length):
        raise ValueError("Embedding provider returned an empty, zero or non-finite vector")
    return [value / length for value in vector]


async def semantic_search(
    memory: Memory,
    scope: MemoryScopeDto,
    query: str,
    embed: Embed,
    *,
    revision: int | None = None,
    kind: MemoryKind = "Semantic",
    tags: Sequence[str] = (),
    limit: int = 5,
    candidate_limit: int = 128,
    min_score: float = 0.5,
) -> list[MemoryRecord]:
    """Rank current, scope-filtered facts by cosine similarity, without an external index."""
    if not query.strip():
        raise ValueError("query must be nonempty")
    if limit < 0 or candidate_limit < 1 or not -1 <= min_score <= 1:
        raise ValueError("Invalid search limits or cosine cutoff")
    if limit == 0:
        return []
    candidates = await memory.search(
        scope,
        kind=kind,
        revision=revision,
        tags=tags,
        limit=candidate_limit,
    )
    if not candidates:
        return []
    texts = [
        query,
        *(json.dumps(record.value, sort_keys=True, ensure_ascii=False) for record in candidates),
    ]
    raw = await embed(texts)
    if len(raw) != len(texts) or not raw or any(len(vector) != len(raw[0]) for vector in raw):
        raise ValueError("Embedding provider returned incompatible vector dimensions")
    query_vector, *document_vectors = map(unit, raw)
    ranked = []
    for record, vector in zip(candidates, document_vectors, strict=True):
        score = max(
            -1.0, min(1.0, math.fsum(a * b for a, b in zip(query_vector, vector, strict=True)))
        )
        if score >= min_score:
            ranked.append(replace(record, score=score))
    ranked.sort(key=lambda hit: (hit.score, hit.item.revision), reverse=True)
    return ranked[:limit]
