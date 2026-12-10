"""Persistent teaching implementation of the storage operations used in the demo."""

from __future__ import annotations

import hashlib
import json
import operator
import sqlite3
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import UTC, datetime

from . import models as m


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def now():
    return datetime.now(UTC).isoformat()


def fixed_id(kind, value):
    data = hashlib.sha256(json_text(value).encode()).digest()[:8]
    return f"{kind}#{int.from_bytes(data, 'big')}"


class Storage:
    def __init__(self, path):
        self.path = path
        with self.transaction() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS revisions (
                    revision INTEGER PRIMARY KEY, ts TEXT NOT NULL, state TEXT NOT NULL,
                    author TEXT, comment TEXT
                );
                CREATE INDEX IF NOT EXISTS graph_revisions ON revisions (revision)
                    WHERE state <> '';
                CREATE TABLE IF NOT EXISTS memory (
                    revision INTEGER PRIMARY KEY, agent TEXT NOT NULL, user TEXT,
                    session TEXT, task TEXT, kind TEXT NOT NULL, item TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS memory_scope ON memory (agent, user, session, task, kind);
                CREATE TABLE IF NOT EXISTS proposals (id TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY, revision INTEGER NOT NULL, kind TEXT NOT NULL,
                    subject TEXT NOT NULL, ts TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_revision ON events (revision);
            """)
            db.execute(
                "INSERT OR IGNORE INTO revisions VALUES (0, ?, ?, NULL, NULL)",
                (now(), json_text({"elements": {}, "links": {}, "keys": {}, "next_id": 1})),
            )

    @contextmanager
    def transaction(self, *, write=False):
        db = sqlite3.connect(self.path, isolation_level=None, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def snapshot(db, revision=None):
        if revision is None:
            row = db.execute("SELECT * FROM revisions ORDER BY revision DESC LIMIT 1").fetchone()
        elif revision > 2**63 - 1:
            row = None
        else:
            row = db.execute("SELECT * FROM revisions WHERE revision=?", (revision,)).fetchone()
        if row is None:
            raise ApiError(404, "Revision not found")
        return row

    @staticmethod
    def graph_state(db, snapshot):
        serialized = snapshot["state"]
        if not serialized:
            row = db.execute(
                "SELECT state FROM revisions WHERE revision <= ? AND state <> '' "
                "ORDER BY revision DESC LIMIT 1",
                (snapshot["revision"],),
            ).fetchone()
            if row is None:
                raise RuntimeError("Graph snapshot is missing")
            serialized = row["state"]
        return json.loads(serialized)

    def head(self):
        with self.transaction() as db:
            row = self.snapshot(db)
            return m.RevisionInfo(
                revision=row["revision"],
                committed_at_utc=row["ts"],
                author=row["author"],
                comment=row["comment"],
            ).wire()

    @staticmethod
    def save_revision(db, revision, state, author=None, comment=None):
        timestamp = now()
        db.execute(
            "INSERT INTO revisions VALUES (?, ?, ?, ?, ?)",
            (revision, timestamp, json_text(state) if state is not None else "", author, comment),
        )
        return timestamp

    @staticmethod
    def add_event(db, revision, kind, subject, timestamp, payload):
        db.execute(
            "INSERT INTO events (revision,kind,subject,ts,payload) VALUES (?, ?, ?, ?, ?)",
            (revision, kind, subject, timestamp, json_text(payload)),
        )

    @staticmethod
    def atom(state, element_id):
        node = state["elements"].get(element_id)
        if node is None:
            raise ApiError(404, "Element not found")
        return node

    def mutate(self, kind, request, target=None):
        with self.transaction(write=True) as db:
            head = self.snapshot(db)
            state = self.graph_state(db, head)
            revision = head["revision"] + 1
            output, event = self.apply(state, revision, kind, request, target)
            ts = self.save_revision(
                db,
                revision,
                state,
                getattr(request, "author", None),
                getattr(request, "comment", None),
            )
            if event:
                self.add_event(db, revision, *event[:2], ts, event[2])
            return output

    def apply(self, state, revision, kind, request, target=None):
        if kind == "CreateElement":
            assert isinstance(request, m.CreateElementRequest)
            children = list(dict.fromkeys(request.children or ()))
            for child in children:
                self.atom(state, child)
            target = f"Atom#{state['next_id']}"
            state["next_id"] += 1
            state["elements"][target] = {
                "id": target,
                "type": request.type,
                "kind": "Atom",
                "revision": revision,
                "attributes": request.wire().get("attributes", {}),
                "children": children,
            }
            return {"id": target, "revision": revision}, (
                "ElementCreated",
                target,
                {"historyType": "Created", "type": request.type},
            )
        if kind == "UpdateElement":
            assert isinstance(request, m.UpdateElementRequest)
            node = self.atom(state, target)
            body = request.wire()
            for child in request.add_children or []:
                self.atom(state, child)
            removed = set(request.remove_children or ())
            children = [child for child in node["children"] if child not in removed]
            children = list(dict.fromkeys(children + (request.add_children or [])))
            queue = deque(children)
            checked = set()
            while queue:
                child = queue.popleft()
                if child == target:
                    raise ApiError(422, "Containment cycle")
                if child not in checked:
                    checked.add(child)
                    queue.extend(self.atom(state, child)["children"])
            for attr in request.remove_attributes or []:
                node["attributes"].pop(attr, None)
            node["attributes"].update(body.get("setAttributes", {}))
            node.update(children=children, revision=revision)
            return {"id": target, "revision": revision}, (
                "ElementUpdated",
                target,
                {"historyType": "AttributeChanged", **body},
            )
        if kind == "MutateLink":
            assert isinstance(request, m.LinkMutationRequest)
            self.atom(state, request.from_id)
            self.atom(state, request.to_id)
            key = json_text(
                [
                    request.kind,
                    request.from_id,
                    request.to_id,
                    request.source_port,
                    request.target_port,
                ]
            )
            link = request.wire()
            link.pop("author", None)
            link["revision"] = revision
            state["links"][key] = link
            return {"id": request.from_id, "revision": revision}, (
                "LinkChanged",
                request.from_id,
                {"historyType": "LinkEnabled" if request.active else "LinkDisabled", **link},
            )
        assert kind == "InternKey" and isinstance(request, m.InternKeyRequest)
        if len({pair.axis for pair in request.pairs}) != len(request.pairs):
            raise ApiError(422, "Use only one value per axis")
        values = request.attach_values or []
        for element_id in values:
            self.atom(state, element_id)
        pairs = sorted((pair.wire() for pair in request.pairs), key=lambda pair: pair["axis"])
        key = fixed_id("Key", pairs)
        entry = state["keys"].setdefault(key, {"keyId": key, "pairs": pairs, "values": []})
        entry["values"] = sorted(set(entry["values"]) | set(values))
        return {
            "keyId": key,
            "pairIds": [fixed_id("Pair", pair) for pair in pairs],
            "revision": revision,
        }, None

    def graph_at(self, revision):
        with self.transaction() as db:
            row = self.snapshot(db, revision)
            return row["revision"], self.graph_state(db, row)

    @staticmethod
    def touching(state, target):
        return [
            link
            for link in state["links"].values()
            if link["fromId"] == target or link["toId"] == target
        ]

    def element(self, target, revision, include_children, include_links):
        _, state = self.graph_at(revision)
        node = dict(self.atom(state, target))
        if not include_children:
            node.pop("children")
        if include_links:
            node["links"] = self.touching(state, target)
        return node

    def subgraph(self, target, revision, depth, follow_children, follow_links):
        revision, state = self.graph_at(revision)
        self.atom(state, target)
        queue = deque([(target, 0)])
        found = {}
        while queue:
            element_id, distance = queue.popleft()
            if element_id in found:
                continue
            node = self.atom(state, element_id)
            found[element_id] = node
            if distance >= depth:
                continue
            if follow_children:
                queue.extend((child, distance + 1) for child in node["children"])
            if follow_links:
                for link in self.touching(state, element_id):
                    if link["active"]:
                        neighbor = link["toId"] if link["fromId"] == element_id else link["fromId"]
                        queue.append((neighbor, distance + 1))
        links = [
            link
            for link in state["links"].values()
            if follow_links and link["active"] and link["fromId"] in found and link["toId"] in found
        ]
        return {
            "rootId": target,
            "revision": revision,
            "elements": list(found.values()),
            "links": links,
        }

    def slice(self, request):
        revision, state = self.graph_at(request.revision)
        must = [pair.wire() for pair in request.must_contain_pairs or []]
        matches = [
            entry
            for entry in state["keys"].values()
            if all(pair in entry["pairs"] for pair in must)
            and (request.contains_gep_id is None or request.contains_gep_id in entry["values"])
        ]
        return {"revision": revision, "matches": matches}

    def query(self, request):
        revision, state = self.graph_at(request.revision)
        if request.skip < 0 or request.take < 0:
            raise ApiError(422, "skip and take must be nonnegative")
        nodes = [
            node
            for node in state["elements"].values()
            if (request.element_type is None or node["type"] == request.element_type)
            and all(matches(node, clause) for clause in request.filters or [])
        ]
        for step in request.traversals or []:
            nodes = self.traverse(state, nodes, step)
        if request.aggregates or request.group_by_fields:
            rows = aggregates(nodes, request.group_by_fields or [], request.aggregates or [])
        elif request.select_fields:
            rows = [
                {field: field_value(node, field) for field in request.select_fields}
                for node in nodes
            ]
        else:
            rows = nodes
        sort_source = (
            nodes
            if request.select_fields and not (request.aggregates or request.group_by_fields)
            else rows
        )
        order = list(range(len(rows)))
        for clause in reversed(request.order_by or []):
            valued = [(index, field_value(sort_source[index], clause.field)) for index in order]
            try:
                present = sorted(
                    ((index, value) for index, value in valued if value is not None),
                    key=lambda pair: pair[1],
                    reverse=clause.descending,
                )
            except TypeError as exc:
                raise ApiError(422, "Order field has incompatible types") from exc
            order = [index for index, _ in present] + [i for i, v in valued if v is None]
        key = "elements" if rows is nodes else "rows"
        page = order[request.skip : request.skip + request.take]
        return {"revision": revision, "totalCount": len(rows), key: [rows[i] for i in page]}

    def traverse(self, state, nodes, step):
        if not 1 <= step.max_depth <= 10:
            raise ApiError(422, "Traversal depth must be between 1 and 10")
        if step.direction == "keysWithMember":
            raise ApiError(501, "The sandbox does not traverse multidimensional keys")
        frontier = {node["id"] for node in nodes}
        visited = set(frontier)
        result = []
        for _ in range(step.max_depth):
            next_level = set()
            for target in sorted(frontier):
                if step.direction == "children":
                    next_level.update(self.atom(state, target)["children"])
                elif step.direction == "parents":
                    next_level.update(
                        node["id"]
                        for node in state["elements"].values()
                        if target in node["children"]
                    )
                else:
                    origin, dest = (
                        ("fromId", "toId") if step.direction == "outbound" else ("toId", "fromId")
                    )
                    next_level.update(
                        link[dest]
                        for link in self.touching(state, target)
                        if link[origin] == target
                        and link["kind"] == step.link_kind
                        and link["active"]
                    )
            frontier = next_level - visited
            visited.update(frontier)
            result.extend(self.atom(state, target) for target in sorted(frontier))
        return [
            node for node in result if step.target_type is None or node["type"] == step.target_type
        ]

    def history(self, element_id, lower, upper):
        with self.transaction() as db:
            self.atom(self.graph_state(db, self.snapshot(db)), element_id)
            out = []
            for row in db.execute(
                "SELECT e.*, r.author FROM events e JOIN revisions r USING (revision) "
                "WHERE e.revision BETWEEN ? AND ? ORDER BY e.id",
                (min(lower, 2**63 - 1), min(upper, 2**63 - 1)),
            ):
                details = json.loads(row["payload"])
                if "historyType" not in details or element_id not in (
                    row["subject"],
                    details.get("toId"),
                ):
                    continue
                out.append(
                    m.HistoryEventDto(
                        revision=row["revision"],
                        timestamp_utc=row["ts"],
                        author=row["author"],
                        change_type=details.pop("historyType"),
                        details=details,
                    ).wire()
                )
        return {"elementId": element_id, "events": out}

    def put_memory(self, request):
        with self.transaction(write=True) as db:
            head = self.snapshot(db)
            rev = head["revision"] + 1
            scope = request.scope
            if not scope.agent_id:
                raise ApiError(422, "agentId must be nonempty")
            ts = self.save_revision(db, rev, None, request.author)
            item = m.MemoryItemDto(
                id=f"Memory#{rev}",
                key_id=fixed_id("Key", scope.wire()),
                scope=scope,
                memory_kind=request.memory_kind,
                content=request.content,
                revision=rev,
                tags=request.tags,
                source=request.source,
                author=request.author,
                created_at_utc=ts,
            ).wire()
            db.execute(
                "INSERT INTO memory VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    rev,
                    scope.agent_id,
                    scope.user_id,
                    scope.session_id,
                    scope.task_id,
                    request.memory_kind,
                    json_text(item),
                ),
            )
            return item

    def search_memory(self, request):
        if request.limit < 0:
            raise ApiError(422, "limit must be nonnegative")
        filters = {
            "agent": request.scope.agent_id,
            "user": request.scope.user_id,
            "session": request.scope.session_id,
            "task": request.scope.task_id,
            "kind": request.memory_kind,
        }
        conditions = [(column, value) for column, value in filters.items() if value is not None]
        where = " AND ".join(f"{column}=?" for column, _ in conditions)
        values = [value for _, value in conditions]
        with self.transaction() as db:
            rev = self.snapshot(db, request.revision)["revision"]
            result = []
            rows = db.execute(
                f"SELECT item FROM memory WHERE {where} AND revision<=? ORDER BY revision DESC",
                [*values, rev],
            )
            for row in rows:
                if len(result) >= request.limit:
                    break
                item = json.loads(row["item"])
                if not set(request.tags or ()).issubset(item.get("tags", [])):
                    continue
                if (
                    request.query_text
                    and request.query_text.casefold() not in item["content"].casefold()
                ):
                    continue
                result.append(item)
        return result

    def create_proposal(self, request):
        from uuid import uuid4

        with self.transaction(write=True) as db:
            self.snapshot(db, request.base_revision)
            proposal = m.ProposalDto(
                proposal_id=str(uuid4()),
                status="Pending",
                base_revision=request.base_revision,
                agent_id=request.agent_id,
                reason=request.reason,
                operations=request.operations,
            ).wire()
            db.execute(
                "INSERT INTO proposals VALUES (?, ?)", (proposal["proposalId"], json_text(proposal))
            )
        return proposal

    def decide(self, proposal_id, request):
        conflict = False
        with self.transaction(write=True) as db:
            row = db.execute("SELECT body FROM proposals WHERE id=?", (proposal_id,)).fetchone()
            if row is None:
                raise ApiError(404, "Proposal not found")
            proposal = json.loads(row["body"])
            if proposal["status"] != "Pending":
                raise ApiError(409, "Proposal has already been decided")
            head = self.snapshot(db)
            if not request.approve:
                proposal["status"] = "Rejected"
            elif proposal["baseRevision"] != head["revision"]:
                proposal["status"] = "Conflicted"
                conflict = True
            else:
                revision = head["revision"] + 1
                state = self.graph_state(db, head)
                operations = (
                    m.ProposalOperationDto.model_validate(op) for op in proposal["operations"]
                )
                events = []
                for op in operations:
                    request_type = {
                        "CreateElement": m.CreateElementRequest,
                        "UpdateElement": m.UpdateElementRequest,
                        "MutateLink": m.LinkMutationRequest,
                        "InternKey": m.InternKeyRequest,
                    }[op.operation_type]
                    _, event = self.apply(
                        state,
                        revision,
                        op.operation_type,
                        request_type.model_validate(op.payload or {}),
                        op.target_id,
                    )
                    if event:
                        events.append(event)
                ts = self.save_revision(db, revision, state, request.reviewer, request.comment)
                for event in events:
                    self.add_event(db, revision, *event[:2], ts, event[2])
                self.add_event(db, revision, "ProposalCommitted", proposal_id, ts, {})
                proposal.update(status="Approved", committedRevision=revision)
            db.execute("UPDATE proposals SET body=? WHERE id=?", (json_text(proposal), proposal_id))
        if conflict:
            raise ApiError(409, "Base revision changed")
        return proposal

    def events(self, since, kinds):
        with self.transaction() as db:
            return [
                {
                    "eventId": str(row["id"]),
                    "revision": row["revision"],
                    "eventType": row["kind"],
                    "subjectId": row["subject"],
                    "timestampUtc": row["ts"],
                    "payload": json.loads(row["payload"]),
                }
                for row in db.execute(
                    "SELECT * FROM events WHERE revision>? ORDER BY id", (min(since, 2**63 - 1),)
                )
                if not kinds or row["kind"] in kinds
            ]


def field_value(node, field):
    if field in node:
        return node[field]
    return node.get("attributes", {}).get(field.removeprefix("attributes."), {}).get("value")


def matches(node, clause):
    value = field_value(node, clause.field)
    expected = clause.value.value
    compare = {
        "eq": operator.eq,
        "neq": operator.ne,
        "gt": operator.gt,
        "gte": operator.ge,
        "lt": operator.lt,
        "lte": operator.le,
        "in": lambda a, b: a in b,
        "startsWith": lambda a, b: a.startswith(b),
        "contains": operator.contains,
    }
    try:
        return compare[clause.operator](value, expected)
    except (TypeError, AttributeError):
        return False


def aggregates(nodes, fields, specs):
    grouped = defaultdict(list)
    for node in nodes:
        key = json_text([field_value(node, field) for field in fields])
        grouped[key].append(node)
    if not fields and not grouped:
        grouped["[]"] = []
    output = []
    for key, group in grouped.items():
        row = dict(zip(fields, json.loads(key)))
        for spec in specs:
            values = [field_value(node, spec.field) for node in group] if spec.field else []
            values = [value for value in values if value is not None]
            try:
                if spec.function == "count":
                    result = len(values) if spec.field else len(group)
                elif not values:
                    result = None
                else:
                    result = {
                        "sum": sum,
                        "min": min,
                        "max": max,
                        "avg": lambda items: sum(items) / len(items),
                    }[spec.function](values)
            except TypeError as exc:
                raise ApiError(422, "Aggregate field has incompatible types") from exc
            row[spec.alias] = result
        output.append(row)
    return output
