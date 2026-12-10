"""Compare four recall policies on labelled synthetic cases over HTTP."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

from metagraph_memory import AsyncMetagraphClient, Memory
from metagraph_memory.models import MemoryScopeDto, MemorySearchRequest


async def evaluate(url):
    agent = f"evaluation-{uuid4().hex}"
    patterns = ("clean", "foreign", "updated", "deleted", "absent")
    async with AsyncMetagraphClient(url, trust_env=False) as client:
        memory = Memory(client)
        rows = []
        latencies = []
        for pattern in patterns:
            for index in range(4):
                topic = f"{pattern}{index}"
                scope = MemoryScopeDto(
                    agent_id=agent, user_id="alice", session_id="audit", task_id=topic
                )
                expected = "Python" if pattern in {"clean", "foreign"} else None
                if pattern != "absent":
                    await memory.put(scope, "fact", {"topic": topic, "language": "Python"})
                if pattern == "foreign":
                    other = scope.model_copy(update={"user_id": "bob"})
                    await memory.put(other, "fact", {"topic": topic, "language": "JavaScript"})
                if pattern == "updated":
                    # The correction replaces the old note with a new one about a different subject.
                    await memory.update(
                        scope, "fact", {"topic": f"{topic}archived", "language": "Rust"}
                    )
                if pattern == "deleted":
                    await memory.delete(scope, "fact")

                async def raw(search_scope, topic):
                    hits = await client.search_memory(
                        MemorySearchRequest(
                            scope=search_scope,
                            query_text=f'"{topic}"',
                            limit=1,
                        )
                    )
                    return json.loads(hits[0].content)["value"]["language"] if hits else None

                global_text = await raw(MemoryScopeDto(agent_id=agent), topic)
                scoped_text = await raw(scope, topic)
                start = perf_counter()
                hits = await memory.search(scope, topic, limit=1)
                latencies.append((perf_counter() - start) * 1000)
                versioned = hits[0].value["language"] if hits else None
                rows.append(
                    {
                        "case": topic,
                        "expected": expected,
                        "cold": None,
                        "global_text": global_text,
                        "scoped_text": scoped_text,
                        "versioned": versioned,
                    }
                )

    methods = ("cold", "global_text", "scoped_text", "versioned")
    return {
        "cases": rows,
        "correct": {
            method: sum(row[method] == row["expected"] for row in rows) for method in methods
        },
        "wrong_nonempty": {
            method: sum(row[method] is not None and row[method] != row["expected"] for row in rows)
            for method in methods
        },
        "versioned_latency_ms": {
            "median": round(median(latencies), 3),
            "max": round(max(latencies), 3),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5080")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(asyncio.run(evaluate(args.url)), indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
