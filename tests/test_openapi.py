import asyncio
import json
import os
import re
from pathlib import Path

from metagraph_memory import AsyncMetagraphClient, Conflict, Memory, NotFound
from metagraph_memory import models as m

# Documented success responses from Metagraph Central Storage OpenAPI 1.0.0.
SUCCESS = {
    ("GET", "/api/v1/elements/{id}"): 200,
    ("GET", "/api/v1/elements/{id}/subgraph"): 200,
    ("GET", "/api/v1/events/stream"): 200,
    ("GET", "/api/v1/history/elements/{id}"): 200,
    ("GET", "/api/v1/revisions/head"): 200,
    ("GET", "/health"): 200,
    ("PATCH", "/api/v1/elements/{id}"): 200,
    ("POST", "/api/v1/elements"): 201,
    ("POST", "/api/v1/links"): 200,
    ("POST", "/api/v1/memory/items"): 200,
    ("POST", "/api/v1/memory/search"): 200,
    ("POST", "/api/v1/multidimensional/keys/intern"): 200,
    ("POST", "/api/v1/multidimensional/slice"): 200,
    ("POST", "/api/v1/proposals"): 201,
    ("POST", "/api/v1/proposals/{proposalId}/decision"): 200,
    ("POST", "/api/v1/query/structured"): 200,
}


async def _exercise_api(url):
    log = []

    async def record(response):
        await response.aread()
        req = response.request
        log.append(
            {
                "method": req.method,
                "path": req.url.path,
                "raw_path": req.url.raw_path.decode(),
                "params": list(req.url.params.multi_items()),
                "request": json.loads(req.content) if req.content else None,
                "status": response.status_code,
                "response": response.json(),
            }
        )

    def lit(value):
        return m.TypedLiteralDto(data_type="string", value=value)

    async with AsyncMetagraphClient(url, trust_env=False) as mg:
        mg._http.event_hooks["response"].append(record)
        await mg.health()
        t = await mg.create_element(
            m.CreateElementRequest(type="Task", attributes={"status": lit("new")})
        )
        p = await mg.create_element(m.CreateElementRequest(type="Project", children=[t.id]))
        await mg.get_element(t.id)
        await mg.update_element(
            t.id, m.UpdateElementRequest(set_attributes={"status": lit("working")})
        )
        await mg.mutate_link(
            m.LinkMutationRequest(kind="Tracks", from_id=p.id, to_id=t.id, active=True)
        )
        assert len((await mg.subgraph(p.id)).elements) == 2
        pair = m.AxisValuePairInput(axis="Section", value=lit("A"))
        k = await mg.intern_key(m.InternKeyRequest(pairs=[pair], attach_values=[t.id]))
        s = await mg.slice(m.MultidimensionalSliceRequest(must_contain_pairs=[pair]))
        assert s.matches[0].key_id == k.key_id
        head = (await mg.head()).revision
        op = m.ProposalOperationDto(
            operation_type="UpdateElement",
            target_id=t.id,
            payload=m.UpdateElementRequest(set_attributes={"status": lit("done")}).wire(),
        )
        request = m.CreateProposalRequest(
            agent_id="a", base_revision=head, reason="checked", operations=[op]
        )
        proposal = await mg.create_proposal(request)
        stale = await mg.create_proposal(request)
        await mg.decide_proposal(
            proposal.proposal_id, m.ProposalDecisionRequest(approve=True, reviewer="human")
        )
        assert (await mg.get_element(t.id, revision=head)).attributes["status"].value == "working"
        try:
            await mg.decide_proposal(
                stale.proposal_id, m.ProposalDecisionRequest(approve=True, reviewer="human")
            )
            raise AssertionError("Expected 409")
        except Conflict:
            pass
        try:
            await mg.get_element("Atom#99999")
            raise AssertionError("Expected 404")
        except NotFound:
            pass
        assert (
            await mg.query_text('for $t in elements("Task") return {status:$t.status}')
        ).rows == [{"status": "done"}]
        assert len((await mg.history(t.id)).events) >= 3
        assert len(await mg.events(head, event_types=["ProposalCommitted"])) == 1
        scope = m.MemoryScopeDto(agent_id="audit", user_id="u", session_id="s", task_id="t")
        mem = Memory(mg, scan_limit=2)
        original = await mem.put(
            scope, "language", {"text": "Python"}, kind="Semantic", source="profile"
        )
        await mem.update(scope, "language", {"text": "Rust"}, kind="Semantic", source="dialogue")
        assert (await mem.get(scope, "language", revision=original.revision)).value == {
            "text": "Python"
        }
        assert not await mem.get(scope.model_copy(update={"user_id": "other"}), "language")
    return log


def test_all_openapi_operations_over_http(api):
    operations = {
        (method, re.compile(re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", path))): (method, path)
        for method, path in SUCCESS
    }
    signed = set()
    for exchange in asyncio.run(_exercise_api(api)):
        match = [
            (key, pattern.fullmatch(exchange["path"]).groupdict())
            for (method, pattern), key in operations.items()
            if method == exchange["method"] and pattern.fullmatch(exchange["path"])
        ]
        assert len(match) == 1, exchange
        key, params = match[0]
        if exchange["status"] < 300:
            assert exchange["status"] == SUCCESS[key], exchange
            signed.add(key)
        if key == ("GET", "/api/v1/elements/{id}"):
            assert params["id"].startswith("Atom#") and "Atom%23" in exchange["raw_path"]
    assert signed == SUCCESS.keys()


def test_supplied_openapi_schema_over_http(api):
    import pytest

    source = os.environ.get("METAGRAPH_OPENAPI_PATH")
    if not source:
        pytest.skip("Set METAGRAPH_OPENAPI_PATH to the official OpenAPI YAML")
    import yaml
    from jsonschema import Draft202012Validator

    contract = yaml.safe_load(Path(source).read_text(encoding="utf-8-sig"))
    operations = {
        (method.upper(), path): spec
        for path, methods in contract["paths"].items()
        for method, spec in methods.items()
        if method in {"get", "post", "patch", "put", "delete"}
    }
    assert operations.keys() == SUCCESS.keys()

    def validate(schema, instance):
        Draft202012Validator({"components": contract["components"], **schema}).validate(instance)

    for exchange in asyncio.run(_exercise_api(api)):
        for (method, path), spec in operations.items():
            pattern = re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", path)
            match = re.fullmatch(pattern, exchange["path"])
            if method == exchange["method"] and match:
                _validate_exchange(contract, validate, spec, match.groupdict(), exchange)
                break
        else:
            pytest.fail(f"Unknown operation: {exchange['method']} {exchange['path']}")


def _validate_exchange(contract, validate, spec, path_params, exchange):
    for param in spec.get("parameters", []):
        if "$ref" in param:
            param = contract["components"]["parameters"][param["$ref"].split("/")[-1]]
        name = param["name"]
        if param["in"] == "path":
            values = [path_params[name]]
        else:
            values = [value for key, value in exchange["params"] if key == name]
        if not values:
            assert not param.get("required"), name
            continue
        schema = param["schema"]
        if schema.get("type") == "array":
            value = values
        else:
            convert = {"integer": int, "boolean": {"true": True, "false": False}.__getitem__}
            value = convert.get(schema.get("type"), str)(values[0])
        validate(schema, value)
    if "requestBody" in spec:
        validate(spec["requestBody"]["content"]["application/json"]["schema"], exchange["request"])
    response = spec["responses"][str(exchange["status"])]
    if schema := response.get("content", {}).get("application/json", {}).get("schema"):
        validate(schema, exchange["response"])
