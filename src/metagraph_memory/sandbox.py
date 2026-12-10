"""Local HTTP sandbox. Bind it to loopback unless running inside a container."""

from __future__ import annotations

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from pydantic import ValidationError

from . import models as m
from .sandbox_storage import ApiError, Storage

LOG = logging.getLogger("metagraph.sandbox")


class SandboxHttpServer(ThreadingHTTPServer):
    request_queue_size = 64


def serve(database, host="127.0.0.1", port=5080):
    storage = Storage(database)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.dispatch()

        def do_POST(self):
            self.dispatch()

        def do_PATCH(self):
            self.dispatch()

        def log_message(self, fmt, *args):
            LOG.debug(fmt, *args)

        def dispatch(self):
            try:
                status, result = self.route()
            except ApiError as exc:
                status, result = exc.status, {"detail": str(exc)}
            except (ValueError, ValidationError):
                status, result = 422, {"detail": "Invalid request parameters or body"}
            except Exception:
                LOG.exception("Sandbox request failed")
                status, result = 500, {"detail": "Storage error"}
            body = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            LOG.info("%s status=%d", self.command, status)

        def parse_body(self, model):
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 1024 * 1024:
                raise ApiError(400, "JSON body must be between 1 byte and 1 MiB")
            return model.model_validate_json(self.rfile.read(length))

        def route(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query, keep_blank_values=True)
            parts = [unquote(part) for part in url.path.strip("/").split("/")]
            method = self.command
            if method == "GET" and parts == ["health"]:
                return 200, {
                    "status": "Healthy",
                    "headRevision": storage.head()["revision"],
                    "engine": "SQLite sandbox",
                }
            if parts[:2] != ["api", "v1"]:
                raise ApiError(404, "Unknown route")
            resource = parts[2:]

            def integer(name, default=None):
                raw = query.get(name)
                if not raw:
                    return default
                value = int(raw[0])
                if not 0 <= value <= 2**64 - 1:
                    raise ValueError(f"{name} must be uint64")
                return value

            def flag(name, default):
                raw = query.get(name)
                return (
                    default
                    if not raw
                    else {"true": True, "false": False}.get(
                        raw[0].lower(),
                        default,
                    )
                )

            if method == "GET":
                revision = integer("revision")
                if resource == ["revisions", "head"]:
                    return 200, storage.head()
                if len(resource) == 2 and resource[0] == "elements":
                    return 200, storage.element(
                        resource[1],
                        revision,
                        flag("includeChildren", True),
                        flag("includeLinks", False),
                    )
                if len(resource) == 3 and resource[0] == "elements" and resource[-1] == "subgraph":
                    depth = integer("maxDepth", 2)
                    if not 1 <= depth <= 10:
                        raise ValueError("Invalid depth")
                    return 200, storage.subgraph(
                        resource[1],
                        revision,
                        depth,
                        flag("followContainment", True),
                        flag("followEdges", True),
                    )
                if len(resource) == 3 and resource[:2] == ["history", "elements"]:
                    return 200, storage.history(
                        resource[2],
                        integer("fromRevision", 0),
                        integer("toRevision", 2**63 - 1),
                    )
                if resource == ["events", "stream"]:
                    since = integer("sinceRevision")
                    if since is None:
                        raise ApiError(422, "sinceRevision is required")
                    return 200, storage.events(since, query.get("eventTypes", []))
            if method == "PATCH" and len(resource) == 2 and resource[0] == "elements":
                update = self.parse_body(m.UpdateElementRequest)
                return 200, storage.mutate("UpdateElement", update, resource[1])
            if method == "POST":
                writes = {
                    ("elements",): (201, "CreateElement", m.CreateElementRequest),
                    ("links",): (200, "MutateLink", m.LinkMutationRequest),
                    ("multidimensional", "keys", "intern"): (200, "InternKey", m.InternKeyRequest),
                }
                handlers = {
                    ("multidimensional", "slice"): (
                        200,
                        storage.slice,
                        m.MultidimensionalSliceRequest,
                    ),
                    ("query", "structured"): (200, storage.query, m.StructuredQueryRequest),
                    ("memory", "items"): (200, storage.put_memory, m.MemoryPutRequest),
                    ("memory", "search"): (200, storage.search_memory, m.MemorySearchRequest),
                    ("proposals",): (201, storage.create_proposal, m.CreateProposalRequest),
                }
                if entry := writes.get(tuple(resource)):
                    status, kind, model = entry
                    return status, storage.mutate(kind, self.parse_body(model))
                if entry := handlers.get(tuple(resource)):
                    status, handler, model = entry
                    return status, handler(self.parse_body(model))
                if len(resource) == 3 and resource[0] == "proposals" and resource[2] == "decision":
                    return 200, storage.decide(
                        resource[1],
                        self.parse_body(m.ProposalDecisionRequest),
                    )
            raise ApiError(404, "Unknown route")

    return SandboxHttpServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="metagraph.sqlite")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5080)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with serve(args.db, args.host, args.port) as server:
        LOG.info("Listening at http://%s:%d", *server.server_address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
