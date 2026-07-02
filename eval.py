"""
EVAL -- a measurable "does retrieval work?" signal, not vibes.

Reads eval_questions.json (question + which document the answer lives
in), runs each question through the running server, and checks whether
the expected source document shows up in the retrieved chunks.

This measures RETRIEVAL quality only -- "did the right document make it
into the top-k?" -- which is the prerequisite for a good answer. It does
not judge the generated answer text.

Usage (server must be running: `uvicorn main:app`):

    python eval.py                # via POST /query (full pipeline, needs ANTHROPIC_API_KEY)
    python eval.py --search-only  # via GET /search (retrieval only, no API key needed)
"""

import argparse
import json
import sys
from pathlib import Path

import requests

BASE_URL = "http://localhost:8000"
QUESTIONS_FILE = Path("eval_questions.json")


def get_retrieved_sources(question: str, search_only: bool) -> list[str]:
    """Ask the server and return the source filenames of retrieved chunks."""
    if search_only:
        resp = requests.get(f"{BASE_URL}/search", params={"q": question}, timeout=60)
        resp.raise_for_status()
        chunks = resp.json()["results"]
    else:
        resp = requests.post(f"{BASE_URL}/query", json={"question": question}, timeout=120)
        resp.raise_for_status()
        chunks = resp.json()["used_chunks"]
    return [c["source"] for c in chunks]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--search-only",
        action="store_true",
        help="use GET /search instead of POST /query (skips the Claude call)",
    )
    args = parser.parse_args()

    cases = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))

    endpoint = "/search" if args.search_only else "/query"
    print(f"Running {len(cases)} eval questions against {BASE_URL}{endpoint}\n")

    passed = 0
    rows = []
    for case in cases:
        question = case["question"]
        expected = case["expected_source"]
        try:
            sources = get_retrieved_sources(question, args.search_only)
        except requests.ConnectionError:
            sys.exit("Could not reach the server -- start it first: uvicorn main:app")

        # PASS = the expected document appears anywhere in the top-k.
        ok = expected in sources
        passed += ok
        rows.append((ok, question, expected, sources[0] if sources else "-"))

    # ---- pass/fail table ------------------------------------------------
    q_width = max(len(r[1]) for r in rows)
    print(f"{'RESULT':<8}{'QUESTION':<{q_width + 2}}{'EXPECTED':<32}TOP HIT")
    for ok, question, expected, top in rows:
        print(f"{'PASS' if ok else 'FAIL':<8}{question:<{q_width + 2}}{expected:<32}{top}")

    print(f"\n{passed}/{len(cases)} passed")
    sys.exit(0 if passed == len(cases) else 1)


if __name__ == "__main__":
    main()
