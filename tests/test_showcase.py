import asyncio
import json
import re
import sqlite3

from conftest import sandbox

from metagraph_memory import AsyncMetagraphClient, Memory
from metagraph_memory import models as m
from metagraph_memory.showcase import render_showcase, run_showcase


def test_recall_uses_one_snapshot_and_reports_deletion(api):
    async def verify():
        async with AsyncMetagraphClient(api) as client:
            memory = Memory(client)
            alice = m.MemoryScopeDto(agent_id="a", user_id="alice")
            bob = m.MemoryScopeDto(agent_id="a", user_id="bob")
            first = await memory.put(alice, "language", {"text": "Python"}, source="profile")
            second = await memory.update(alice, "language", {"text": "Rust"}, source="dialogue")
            last = await memory.delete(alice, "language")
            historic = await memory.recall(alice, "language", revision=first.revision)
            assert historic.record.value == {"text": "Python"}
            assert historic.evidence()["source"] == "profile"
            assert historic.evidence()["recordId"] == first.id
            assert historic.snapshot_revision == historic.record.item.revision == first.revision
            assert (
                await memory.recall(alice, "language", revision=second.revision)
            ).state == "found"
            current = await memory.recall(alice, "language")
            assert current.state == "deleted"
            assert current.evidence()["recordId"] == last.id
            assert current.record.value is None
            assert (await memory.recall(bob, "language")).state == "missing"

    asyncio.run(verify())


def test_graph_snapshots_survive_memory_only_revisions_and_old_snapshots(tmp_path):
    database = tmp_path / "storage.sqlite"

    async def seed(url):
        async with AsyncMetagraphClient(url) as client:
            scope = m.MemoryScopeDto(agent_id="a")
            element = await client.create_element(m.CreateElementRequest(type="Project"))
            first = await Memory(client).put(scope, "k", {"v": 1})
            changed = await client.update_element(
                element.id,
                m.UpdateElementRequest(
                    set_attributes={
                        "status": m.TypedLiteralDto(data_type="string", value="changed")
                    },
                ),
            )
            last = await Memory(client).put(scope, "k", {"v": 2})
            return element, first, changed, last

    with sandbox(database) as url:
        element, first, changed, last = asyncio.run(seed(url))

    # Earlier releases stored an entire graph in every memory revision.
    db = sqlite3.connect(database)
    try:
        assert db.execute(
            "SELECT state FROM revisions WHERE revision=?", (last.revision,)
        ).fetchone() == ("",)
        db.execute(
            "UPDATE revisions SET state = (SELECT state FROM revisions WHERE revision = ?) "
            "WHERE revision = ?",
            (element.revision, first.revision),
        )
        db.commit()
    finally:
        db.close()

    async def verify(url):
        async with AsyncMetagraphClient(url) as client:
            assert (await client.get_element(element.id, revision=first.revision)).attributes == {}
            historic = await client.get_element(element.id, revision=last.revision)
            assert historic.revision == changed.revision
            assert historic.attributes["status"].value == "changed"
            final = await client.update_element(
                element.id,
                m.UpdateElementRequest(
                    remove_attributes=["status"],
                ),
            )
            assert final.revision == last.revision + 1
            assert (await client.get_element(element.id)).attributes == {}
            assert len((await client.history(element.id)).events) == 3

    with sandbox(database) as url:
        asyncio.run(verify(url))


def test_showcase_runs_with_separate_agents_and_storage_processes():
    report = run_showcase()
    assert report["before"]["pid"] != report["after"]["pid"]
    assert report["restart"]["previousPid"] != report["restart"]["currentPid"]
    assert report["after"]["evidence"]["state"] == "found"
    assert report["control"]["evidence"]["state"] == "missing"
    assert [row["language"] for row in report["history"]["snapshots"]] == ["Python", "Rust", None]
    assert any(
        row["status"] == 409 and row["path"].endswith("/decision")
        for row in report["graph"]["http"]
    )
    before, after = (report["context"][group] for group in ("before", "after"))
    assert [row["value"] for row in before] == ["Python", "JSON"]
    assert [row["value"] for row in after] == ["Rust", "CSV"]
    for group in (before, after):
        assert len({row["snapshotRevision"] for row in group}) == 1
        assert all(row["recordRevision"] <= row["snapshotRevision"] for row in group)
    report["sentinel"] = "</script>sample"
    html = render_showcase(report)
    encoded = re.search(r'<script type="application/json" id="payload">(.*?)</script>', html)[1]
    assert "</script>" not in encoded
    assert json.loads(encoded) == report
