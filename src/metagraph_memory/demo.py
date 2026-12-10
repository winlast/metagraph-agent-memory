"""Run a two-process LangGraph demo or the proposal walkthrough."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from typing import TypedDict

from . import models as m
from .client import AsyncMetagraphClient, Conflict

ROOT = ("tutor", "demo-user")
KEY = "preferred-language"


class TutorState(TypedDict, total=False):
    action: str
    task: str
    answer: str
    source_key: str | None


def run_tutor(base_url, action, actor):
    from langgraph.graph import END, START, StateGraph
    from langgraph.store.base import BaseStore

    from .langgraph import MetagraphStore

    root = (ROOT[0], actor)
    store = MetagraphStore(lambda: AsyncMetagraphClient(base_url, trust_env=False), root)

    def tutor(state: TutorState, *, store: BaseStore):
        if state["action"] == "learn":
            store.put(root, KEY, {"language": "Python", "fact": "Пользователь предпочитает Python"})
            return {"answer": "Сохранено предпочтение Python", "source_key": KEY}
        hits = store.search(root, query="language", limit=3)
        selected = next((item for item in hits if item.key == KEY), None)
        if selected is None:
            return {"answer": "Уточните язык для решения задачи", "source_key": None}
        result = {
            "Python": "from collections import Counter\ncounts = Counter(text.casefold().split())",
        }
        language = selected.value["language"]
        return {
            "answer": result.get(language, f"Подготовлю пример на {language}"),
            "source_key": selected.key,
        }

    builder = StateGraph(TutorState)
    builder.add_node("tutor", tutor)
    builder.add_edge(START, "tutor")
    builder.add_edge("tutor", END)
    graph = builder.compile(store=store)
    state = graph.invoke({"action": action, "task": "Подсчитай частоту слов в тексте"})
    print(json.dumps({"pid": os.getpid(), **state}, ensure_ascii=False))


async def graph_demo(base_url):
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

    async with AsyncMetagraphClient(base_url, trust_env=False) as client:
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
        }
        if (before, after, old, conflict) != ("В работе", "Готова", "В работе", 409):
            raise RuntimeError(f"Unexpected demo result: {report}")
        print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["learn", "solve", "graph"])
    parser.add_argument("--url", default=os.environ.get("METAGRAPH_URL", "http://127.0.0.1:5080"))
    parser.add_argument("--user", default=ROOT[1])
    args = parser.parse_args()
    if args.action == "graph":
        asyncio.run(graph_demo(args.url))
    else:
        run_tutor(args.url, args.action, args.user)


if __name__ == "__main__":
    main()
