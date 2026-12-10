"""Generate a self-contained HTML replay from real HTTP reads at recorded revisions."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

from metagraph_memory import AsyncMetagraphClient, Memory
from metagraph_memory.models import MemoryScopeDto

TEMPLATE = Path(__file__).with_suffix(".html")
KEY = "preferred-language"


async def capture(url: str) -> dict:
    suffix = uuid4().hex[:8]
    scope = MemoryScopeDto(agent_id="tutor", user_id=f"alice-{suffix}", task_id="word-count")
    other = scope.model_copy(update={"user_id": f"bob-{suffix}"})
    async with AsyncMetagraphClient(url, trust_env=False) as client:
        memory = Memory(client)
        initial = await memory.put(
            scope, KEY, {"language": "Python"}, source="Анкета", author="alice"
        )
        corrected = await memory.update(
            scope,
            KEY,
            {"language": "Rust"},
            source="Уточнение",
            author="alice",
        )
        await memory.put(other, KEY, {"language": "JavaScript"}, source="Анкета", author="bob")
        removed = await memory.delete(scope, KEY, source="Запрос на удаление", author="alice")
        versions = await memory.history(scope, KEY)
        snapshots = []
        for record in versions:
            revision = record.item.revision
            result = await memory.get(scope, KEY, revision=revision)
            snapshots.append(
                {
                    "revision": revision,
                    "entry": record.item.id,
                    "timestamp": record.item.created_at_utc.isoformat(),
                    "source": record.item.source,
                    "author": record.item.author,
                    "language": result.value["language"] if result else None,
                }
            )
        if [row["revision"] for row in snapshots] != [
            initial.revision,
            corrected.revision,
            removed.revision,
        ] or [row["language"] for row in snapshots] != ["Python", "Rust", None]:
            raise RuntimeError("The server did not return the expected history")
        available = await memory.search(scope)
        other_record = await memory.get(other, KEY)
        if available or other_record is None or other_record.value["language"] != "JavaScript":
            raise RuntimeError("The server did not preserve the expected deletion and scope")
        health = await client.health()
    return {
        "scope": scope.wire(),
        "keyId": initial.key_id,
        "key": KEY,
        "snapshots": snapshots,
        "engine": health.engine,
        "other": {"user": other.user_id, "value": other_record.value["language"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5080")
    parser.add_argument("--output", type=Path, default=Path("replay.html"))
    args = parser.parse_args()
    proof = asyncio.run(capture(args.url))
    payload = json.dumps(proof, ensure_ascii=False).replace("<", "\\u003c")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__METAGRAPH_REPLAY__", payload)
    args.output.write_text(html, encoding="utf-8")
    print(f"{args.output} | {proof['engine']} | {len(proof['snapshots'])} snapshots")


if __name__ == "__main__":
    main()
