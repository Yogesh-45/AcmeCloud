#!/usr/bin/env python3
"""
CLI entry: run a fixture conversation and write answer.json, answer.md, memory.json to out/.
Example:
  python -m agent.run --fixture fixtures/conversation_1.json --kb KB --out out
"""
import argparse
import sys
from pathlib import Path

from .runner import run_fixture


def main() -> int:
    parser = argparse.ArgumentParser(description="AcmeCloud CLI agent: answer from KB with citations and memory.")
    parser.add_argument("--fixture", required=True, help="Path to fixture JSON (array of user messages)")
    parser.add_argument("--kb", required=True, help="Path to knowledge base directory (e.g. KB)")
    parser.add_argument("--out", required=True, help="Output directory for answer.json, answer.md, memory.json")
    args = parser.parse_args()

    fixture = Path(args.fixture)
    if not fixture.exists():
        print(f"Fixture not found: {fixture}", file=sys.stderr)
        return 1
    kb = Path(args.kb)
    if not kb.is_dir():
        print(f"KB directory not found: {kb}", file=sys.stderr)
        return 1

    run_fixture(str(fixture), str(kb), args.out)
    print(f"Wrote {args.out}/answer.json, answer.md, memory.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
