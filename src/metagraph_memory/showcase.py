"""Run the demo on a fresh SQLite database and write an offline HTML report."""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

from .client import AsyncMetagraphClient
from .memory import Memory
from .models import MemoryScopeDto
from .replay import capture
from .sandbox import serve

PRIMARY_USER = "demo-alice"
CONTROL_USER = "demo-bob"


def _serve(database, ready):
    with serve(database, port=0) as server:
        ready.send(server.server_port)
        ready.close()
        server.serve_forever()


@contextmanager
def _sandbox(database):
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_serve, args=(database, send))
    try:
        process.start()
        send.close()
        if not receive.poll(20):
            raise TimeoutError("The demo sandbox did not start")
        yield f"http://127.0.0.1:{receive.recv()}", process.pid
    finally:
        receive.close()
        send.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()


def _demo(url: str, action: str, user: str = PRIMARY_USER, *, trace: bool = False) -> dict:
    argv = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "metagraph_memory.demo",
        action,
        "--url",
        url,
        "--user",
        user,
    ]
    if trace:
        argv.append("--trace-http")
    child = subprocess.run(argv, check=False, capture_output=True, timeout=30, encoding="utf-8")
    if child.returncode:
        raise RuntimeError(f"Demo action {action} failed:\n{child.stderr}")
    return json.loads(child.stdout)


async def _capture_context(url: str) -> dict:
    scope = MemoryScopeDto(
        agent_id="tutor", user_id=PRIMARY_USER, session_id="audit", task_id="word-count"
    )
    keys = ("language", "format")
    async with AsyncMetagraphClient(url, trust_env=False) as client:
        memory = Memory(client)
        await memory.put(
            scope, "language", {"text": "Python"}, kind="Working", source="Условия задачи"
        )
        original = await memory.put(
            scope, "format", {"text": "JSON"}, kind="Working", source="Условия задачи"
        )
        await memory.update(scope, "language", {"text": "Rust"}, kind="Working", source="Уточнение")
        await memory.update(scope, "format", {"text": "CSV"}, kind="Working", source="Уточнение")
        before = await memory.recall_many(scope, keys, kind="Working", revision=original.revision)
        after = await memory.recall_many(scope, keys, kind="Working")
    return {
        label: [{"value": recall.record.value["text"], **recall.evidence()} for recall in recalls]
        for label, recalls in (("before", before), ("after", after))
    }


def run_showcase() -> dict:
    """Capture the actual SDK and LangGraph outputs using independent processes."""
    with TemporaryDirectory(prefix="metagraph-showcase-") as directory:
        database = Path(directory) / "showcase.sqlite"
        with _sandbox(database) as (first_url, first_server):
            before = _demo(first_url, "solve")
            learn = _demo(first_url, "learn")

        start = time.monotonic()
        with _sandbox(database) as (second_url, second_server):
            restart_ms = round((time.monotonic() - start) * 1000)
            after = _demo(second_url, "solve")
            control = _demo(second_url, "solve", CONTROL_USER)
            graph = _demo(second_url, "graph", trace=True)
            history = asyncio.run(capture(second_url))
            context = asyncio.run(_capture_context(second_url))

    if not (
        before["evidence"]["state"] == "missing"
        and after.get("language") == "Python"
        and after["evidence"]["state"] == "found"
        and after["evidence"]["scope"]["userId"] == PRIMARY_USER
        and after["evidence"]["recordRevision"] <= after["evidence"]["snapshotRevision"]
        and control["evidence"]["state"] == "missing"
        and control["evidence"]["scope"]["userId"] == CONTROL_USER
        and first_server != second_server
        and before["pid"] != after["pid"]
    ):
        raise RuntimeError("The end-to-end memory check did not match the expected result")
    return {
        "version": version("metagraph-agent-memory"),
        "capturedAt": datetime.now(UTC).isoformat(),
        "engine": history["engine"],
        "restart": {
            "previousPid": first_server,
            "currentPid": second_server,
            "startupMs": restart_ms,
        },
        "before": before,
        "learn": learn,
        "after": after,
        "control": control,
        "graph": graph,
        "history": history,
        "context": context,
    }


def render_showcase(report: dict) -> str:
    payload = json.dumps(report, ensure_ascii=False).replace("<", "\\u003c")
    template = files("metagraph_memory").joinpath("showcase.html").read_text(encoding="utf-8")
    return template.replace("__METAGRAPH_SHOWCASE__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("showcase.html"))
    parser.add_argument("--json", type=Path, help="Also write the captured result as JSON")
    args = parser.parse_args()
    if args.json and args.json.resolve() == args.output.resolve():
        parser.error("--json and --output must point to separate files")
    report = run_showcase()
    args.output.write_text(render_showcase(report), encoding="utf-8")
    if args.json:
        args.json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"{args.output} | {report['engine']} | restart + scope + revisions + proposal")


if __name__ == "__main__":
    main()
