"""Generate a self-contained HTML replay from real HTTP reads at recorded revisions."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from metagraph_memory.replay import capture

TEMPLATE = Path(__file__).with_suffix(".html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5080")
    parser.add_argument("--output", type=Path, default=Path("replay.html"))
    args = parser.parse_args()
    proof = asyncio.run(capture(args.url))
    payload = json.dumps(proof, ensure_ascii=False).replace("<", "\\u003c")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__METAGRAPH_REPLAY__", payload)
    args.output.write_text(html, encoding="utf-8")
    print(f"{args.output} | {proof['engine']} | {len(proof['snapshots'])} snapshots")


if __name__ == "__main__":
    main()
