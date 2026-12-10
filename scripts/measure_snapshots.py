"""Measure serialized graph payload written by memory-only revisions."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from metagraph_memory import models as m
from metagraph_memory.sandbox_storage import Storage

GRAPH_ELEMENTS = 80
MEMORY_WRITES = 200


def measure(storage_type) -> dict:
    with TemporaryDirectory(prefix="metagraph-snapshots-") as directory:
        path = Path(directory) / "measure.sqlite"
        storage = storage_type(path)
        for index in range(GRAPH_ELEMENTS):
            storage.mutate(
                "CreateElement",
                m.CreateElementRequest(
                    type="Task",
                    attributes={
                        "title": m.TypedLiteralDto(data_type="string", value=f"Задача {index}"),
                        "details": m.TypedLiteralDto(data_type="string", value="X" * 256),
                    },
                ),
            )
        for index in range(MEMORY_WRITES):
            storage.put_memory(
                m.MemoryPutRequest(
                    scope=m.MemoryScopeDto(agent_id="benchmark"),
                    memory_kind="Semantic",
                    content=str(index),
                )
            )
        with storage.transaction() as db:
            total = db.execute(
                "SELECT SUM(length(CAST(state AS BLOB))) FROM revisions JOIN memory USING (revision)"
            ).fetchone()[0]
            count = db.execute("SELECT COUNT(*) FROM memory").fetchone()[0]
        if count != MEMORY_WRITES:
            raise RuntimeError(f"Expected {MEMORY_WRITES} writes, found {count}")
        return {"elements": GRAPH_ELEMENTS, "memory_writes": count, "graph_state_bytes": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, help="Local sandbox_storage.py from the previous release"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"current": measure(Storage), "sqlite": sqlite3.sqlite_version}
    if args.baseline:
        spec = importlib.util.spec_from_file_location(
            "metagraph_memory._baseline_storage", args.baseline
        )
        if spec is None or spec.loader is None:
            parser.error("--baseline must point to a Python file")
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        result["baseline"] = measure(baseline.Storage)
    payload = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
