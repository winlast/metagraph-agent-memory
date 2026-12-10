"""Run a two-process LangGraph demo or the proposal walkthrough."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from typing import TypedDict, cast

import httpx
from pydantic import JsonValue

from . import models as m
from .client import AsyncMetagraphClient, Conflict
from .ollama_demo import Language, generate_answer

ROOT = ("tutor", "demo-user")
KEY = "preferred-language"
DEMO_TASK = "Подсчитай частоту слов в тексте"


class TutorState(TypedDict, total=False):
    action: str
    task: str
    answer: str
    source_key: str | None
    backend: str
    language: str
    evidence: dict[str, JsonValue]


def run_tutor(
    base_url: str,
    action: str,
    actor: str,
    *,
    language: Language = "Python",
    task: str = DEMO_TASK,
    model: str | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
):
    if action == "solve" and model is None and task != DEMO_TASK:
        raise ValueError("A custom task requires --model")

    from langgraph.graph import END, START, StateGraph
    from langgraph.store.base import BaseStore

    from .langgraph import MetagraphStore

    root = (ROOT[0], actor)
    store = MetagraphStore(lambda: AsyncMetagraphClient(base_url, trust_env=False), root)

    def tutor(state: TutorState, *, store: BaseStore):
        if state["action"] == "learn":
            store.put(
                root, KEY, {"language": language, "fact": f"Пользователь предпочитает {language}"}
            )
            return {"answer": f"Сохранено предпочтение {language}", "source_key": KEY}
        recall = cast(MetagraphStore, store).get_with_evidence(root, KEY)
        selected = recall.record
        remembered = selected.value.get("language") if selected and selected.value else None
        evidence = recall.evidence()
        if remembered not in ("Python", "JavaScript"):
            return {
                "answer": "Уточните язык для решения задачи",
                "source_key": None,
                "evidence": evidence,
            }
        examples = {
            "Python": (
                "import re\nfrom collections import Counter\n"
                "counts = Counter(re.findall(r'[^\\W_]+', text.casefold()))"
            ),
            "JavaScript": (
                "const counts = Object.create(null);\n"
                "for (const word of text.toLowerCase().match(/[\\p{L}\\p{N}]+/gu) ?? []) {\n"
                "  counts[word] = (counts[word] ?? 0) + 1;\n}"
            ),
        }
        answer = (
            generate_answer(ollama_url, model, state["task"], remembered)
            if model
            else examples[remembered]
        )
        return {
            "answer": answer,
            "source_key": KEY,
            "language": remembered,
            "backend": model or "template",
            "evidence": evidence,
        }

    builder = StateGraph(TutorState)
    builder.add_node("tutor", tutor)
    builder.add_edge(START, "tutor")
    builder.add_edge("tutor", END)
    graph = builder.compile(store=store)
    state = graph.invoke({"action": action, **({"task": task} if action == "solve" else {})})
    print(json.dumps({"pid": os.getpid(), **state}, ensure_ascii=False))


async def graph_demo(base_url, *, trace_http=False):
    def literal(value):
        return m.TypedLiteralDto(data_type="string", value=value)

    def status(element):
        return element.attributes["status"].value

    def operation(target, value):
        return m.ProposalOperationDto(
            operation_type="UpdateElement",
            target_id=target,
            payload=m.UpdateElementRequest(set_attributes={"status": literal(value)}).wire(),
        )

    calls = []

    async def observe(response: httpx.Response):
        calls.append(
            {
                "method": response.request.method,
                "path": response.request.url.raw_path.decode(),
                "status": response.status_code,
            }
        )

    async with AsyncMetagraphClient(base_url, trust_env=False) as client:
        if trace_http:
            client._http.event_hooks["response"].append(observe)
        task = await client.create_element(
            m.CreateElementRequest(
                type="Task",
                attributes={"title": literal("Написать отчёт"), "status": literal("В работе")},
                author="demo",
            )
        )
        project = await client.create_element(
            m.CreateElementRequest(
                type="Project",
                attributes={"name": literal("Запуск Q4")},
                children=[str(task.id)],
            )
        )
        root_graph = await client.subgraph(project.id)
        pairs = [
            m.AxisValuePairInput(axis="Project", value=literal("Запуск Q4")),
            m.AxisValuePairInput(axis="Category", value=literal("Report")),
        ]
        await client.intern_key(m.InternKeyRequest(pairs=pairs, attach_values=[str(task.id)]))
        slice_result = await client.slice(
            m.MultidimensionalSliceRequest(
                must_contain_pairs=pairs[:1],
                contains_gep_id=str(task.id),
            )
        )
        base = (await client.head()).revision
        proposal = await client.create_proposal(
            m.CreateProposalRequest(
                agent_id="tutor",
                base_revision=base,
                reason="Отчёт собран",
                operations=[operation(str(task.id), "Готова")],
            )
        )
        before = status(await client.get_element(task.id))
        approved = await client.decide_proposal(
            proposal.proposal_id,
            m.ProposalDecisionRequest(
                approve=True,
                reviewer="reviewer",
            ),
        )
        stale = await client.create_proposal(
            m.CreateProposalRequest(
                agent_id="tutor",
                base_revision=base,
                reason="Устаревший снимок",
                operations=[operation(str(task.id), "Отложена")],
            )
        )
        conflict = None
        try:
            await client.decide_proposal(
                stale.proposal_id,
                m.ProposalDecisionRequest(
                    approve=True,
                    reviewer="reviewer",
                ),
            )
        except Conflict as exc:
            conflict = exc.status
        after = status(await client.get_element(task.id))
        old = status(await client.get_element(task.id, revision=base))
        text_query = await client.query_text(
            f'for $t in elements("Task") where $t.Id = {json.dumps(task.id)} '
            "return {task: $t.Id, status: $t.status}",
            revision=approved.committed_revision,
        )
        events = await client.events(base, event_types=["ProposalCommitted"])
        report = {
            "task": task.id,
            "project": project.id,
            "subgraph_elements": len(root_graph.elements),
            "slice_matches": len(slice_result.matches),
            "before_revision": base,
            "before": before,
            "after_revision": approved.committed_revision,
            "after": after,
            "historical": old,
            "stale_http_status": conflict,
            "committed_events": len(events),
            "subgraph": [
                {"id": element.id, "type": element.type, "children": element.children}
                for element in root_graph.elements
            ],
            "proposal": {
                "initial": proposal.status,
                "final": approved.status,
                "reviewer": "reviewer",
            },
            "text_query": text_query.rows,
        }
        if (before, after, old, conflict) != ("В работе", "Готова", "В работе", 409):
            raise RuntimeError(f"Unexpected demo result: {report}")
        if trace_http:
            report["http"] = calls
        print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["learn", "solve", "graph"])
    parser.add_argument("--url", default=os.environ.get("METAGRAPH_URL", "http://127.0.0.1:5080"))
    parser.add_argument("--user", default=ROOT[1])
    parser.add_argument("--language", choices=["Python", "JavaScript"], default="Python")
    parser.add_argument("--model", help="Optional installed Ollama model for the solve action")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--task", default=DEMO_TASK)
    parser.add_argument(
        "--trace-http", action="store_true", help="Record routes and status codes in the graph demo"
    )
    args = parser.parse_args()
    if args.action == "graph":
        asyncio.run(graph_demo(args.url, trace_http=args.trace_http))
    else:
        run_tutor(
            args.url,
            args.action,
            args.user,
            language=args.language,
            task=args.task,
            model=args.model,
            ollama_url=args.ollama_url,
        )


if __name__ == "__main__":
    main()
