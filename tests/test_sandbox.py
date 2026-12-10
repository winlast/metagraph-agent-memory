import asyncio
import json
import os
import subprocess
import sys

import pytest
from conftest import sandbox

from metagraph_memory import AsyncMetagraphClient, Conflict, Memory, NotFound
from metagraph_memory import models as m
from metagraph_memory.langgraph import MetagraphStore
from metagraph_memory.memory import ScanLimitExceeded


def test_reboot_both_client_and_storage(tmp_path):
    database = tmp_path / "reboot.sqlite"

    def run(url, action, user="demo-user"):
        child = subprocess.run(
            [sys.executable, "-m", "metagraph_memory.demo", action, "--url", url, "--user", user],
            check=True,
            capture_output=True,
            timeout=30,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        return json.loads(child.stdout)

    with sandbox(database) as url:
        assert run(url, "solve")["source_key"] is None
        learn = run(url, "learn")
    with sandbox(database) as url:
        solve = run(url, "solve")
        other = run(url, "solve", "another-user")
    assert learn["pid"] != solve["pid"]
    assert solve["source_key"] == learn["source_key"]
    assert "Counter" in solve["answer"]
    assert other["source_key"] is None


def test_memory_revisions_search_tombstones_and_scope(api):
    async def verify():
        scope = m.MemoryScopeDto(agent_id="a", user_id="alice", session_id="s", task_id="t")
        other = scope.model_copy(update={"user_id": "bob"})
        async with AsyncMetagraphClient(api) as client:
            mem = Memory(client)
            old = await mem.put(scope, "lang", {"text": "Python"}, tags=["pref"], source="user")
            changed = await mem.update(scope, "lang", {"text": "Rust"}, tags=["pref"], author="a")
            await mem.put(other, "lang", {"text": "Python"}, tags=["pref"])
            await mem.put(scope, "lang", {"text": "Python"}, kind="Working")
            assert old.key_id == changed.key_id
            assert await mem.search(scope, "Python") == []
            assert (await mem.search(scope, "Rust", tags=["pref"]))[0].item.author == "a"
            assert (await mem.get(scope, "lang", revision=old.revision)).item.source == "user"
            assert (await mem.get(scope, "lang", kind="Working")).value == {"text": "Python"}
            await mem.delete(scope, "lang")
            assert await mem.get(scope, "lang") is None
            assert await mem.search(scope) == []
            assert (await mem.get(other, "lang")).value == {"text": "Python"}
            history = await mem.history(scope, "lang")
            assert [r.value for r in history] == [{"text": "Python"}, {"text": "Rust"}, None]
            assert history[2].created_at == history[0].item.created_at_utc
            with pytest.raises(ScanLimitExceeded):
                await Memory(client, scan_limit=1).history(scope, "lang")

    asyncio.run(verify())


def test_langgraph_batch_namespaces_filter_and_deletion(api):
    from langgraph.store.base import GetOp, PutOp

    async def verify():
        store = MetagraphStore(lambda: AsyncMetagraphClient(api), ("a", "u"))
        root = ("a", "u")
        session = (*root, "one")
        other = (*root, "two")
        await store.aput(session, "k", {"text": "Python", "priority": 1})
        await store.aput(other, "k", {"text": "Python", "priority": 2})
        assert await store.alist_namespaces(prefix=root, max_depth=3) == [session, other]
        hits = await store.asearch(root, query="Python", filter={"priority": 1})
        assert [hit.namespace for hit in hits] == [session]
        with pytest.raises(ValueError):
            await store.asearch(("a", "other"))
        result = await store.abatch([PutOp(session, "k", None), GetOp(session, "k")])
        assert result == [None, None]
        assert [hit.namespace for hit in await store.asearch(())] == [other]
        assert await store.asearch(root, limit=1, offset=1) == []
        await store.aput(session, "k", {"text": "Restored"})
        restored = await store.aget(session, "k")
        assert restored.created_at == restored.updated_at
        async with AsyncMetagraphClient(api) as client:
            scope = m.MemoryScopeDto(agent_id="a", user_id="u", task_id="task-without-session")
            await Memory(client).put(scope, "raw", {"text": "raw scope"})
        assert await store.alist_namespaces(prefix=root, max_depth=3) == [session, other]

    asyncio.run(verify())


def test_graph_traversal_slice_query_history_and_proposals(api):
    async def verify():
        async with AsyncMetagraphClient(api) as client:
            literal = m.TypedLiteralDto(data_type="string", value="В работе")
            task = (
                await client.create_element(
                    m.CreateElementRequest(
                        type="Task",
                        attributes={"status": literal},
                    )
                )
            ).id
            project = (
                await client.create_element(
                    m.CreateElementRequest(
                        type="Project",
                        children=[task],
                    )
                )
            ).id
            await client.mutate_link(
                m.LinkMutationRequest(
                    kind="Tracks",
                    from_id=project,
                    to_id=task,
                    active=True,
                )
            )
            response = await client.get_element(project, include_children=False, include_links=True)
            assert response.children is None and response.links[0].to_id == task
            assert {node.id for node in (await client.subgraph(project)).elements} == {
                task,
                project,
            }
            assert (
                len(
                    (
                        await client.subgraph(
                            project,
                            follow_containment=False,
                            follow_edges=False,
                        )
                    ).elements
                )
                == 1
            )
            base = (await client.head()).revision
            pair = m.AxisValuePairInput(axis="Status", value=literal)
            key = await client.intern_key(m.InternKeyRequest(pairs=[pair], attach_values=[task]))
            assert (
                await client.slice(
                    m.MultidimensionalSliceRequest(
                        must_contain_pairs=[pair],
                        contains_gep_id=task,
                    )
                )
            ).matches[0].key_id == key.key_id
            assert not (await client.slice(m.MultidimensionalSliceRequest(revision=base))).matches
            query = await client.query(
                m.StructuredQueryRequest(
                    element_type="Project",
                    traversals=[
                        m.TraversalStepDto(direction="children", link_kind="Contains"),
                    ],
                    select_fields=["id", "status"],
                )
            )
            assert query.rows == [{"id": task, "status": "В работе"}]
            update = m.UpdateElementRequest(
                set_attributes={
                    "status": m.TypedLiteralDto(data_type="string", value="Готова"),
                }
            )
            op = m.ProposalOperationDto(
                operation_type="UpdateElement", target_id=task, payload=update.wire()
            )

            async def submit(*ops):
                return await client.create_proposal(
                    m.CreateProposalRequest(
                        agent_id="a",
                        reason="verified",
                        base_revision=(await client.head()).revision,
                        operations=list(ops),
                    )
                )

            decision = m.ProposalDecisionRequest(approve=True, reviewer="r")
            bad = op.model_copy(update={"target_id": "Atom#99999"})
            invalid = await submit(op, bad)
            head = (await client.head()).revision
            with pytest.raises(NotFound):
                await client.decide_proposal(invalid.proposal_id, decision)
            assert (await client.head()).revision == head
            assert (await client.get_element(task)).attributes["status"].value == "В работе"
            stale = await submit(op)
            pending = await submit(op, op)
            approved = await client.decide_proposal(pending.proposal_id, decision)
            assert approved.committed_revision == head + 1
            assert (await client.get_element(task)).attributes["status"].value == "Готова"
            assert (await client.get_element(task, revision=head)).attributes[
                "status"
            ].value == "В работе"
            assert (await client.history(task)).events[-1].author == "r"
            with pytest.raises(Conflict):
                await client.decide_proposal(stale.proposal_id, decision)
            events = await client.events(head)
            assert len(events) == 3 and {e.revision for e in events} == {head + 1}
            rejected = await submit(op)
            rejection = await client.decide_proposal(
                rejected.proposal_id,
                decision.model_copy(update={"approve": False}),
            )
            assert rejection.status == "Rejected"
            assert (
                (await client.head()).revision == (await client.health()).head_revision == head + 1
            )

    asyncio.run(verify())
