import threading
from contextlib import contextmanager

import pytest

from metagraph_memory.sandbox import serve


@contextmanager
def sandbox(database):
    with serve(database, port=0) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join(timeout=3)


@pytest.fixture
def api(tmp_path):
    with sandbox(tmp_path / "memory.sqlite") as url:
        yield url
