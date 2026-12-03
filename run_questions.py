"""Batch runner: python run_questions.py <questions.json> <results.json>."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from helpdesk.pipeline import ask


def run_batch(questions_path: Path, results_path: Path) -> None:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    results = []

    for item in questions:
        qid = item["id"]
        qtext = item["question"]
        res = ask(qtext)
        results.append(
            {
                "id": qid,
                "question": qtext,
                "answer": res["answer"],
                "sources": res["sources"],
                "dont_know": res["dont_know"],
            }
        )
        print(f"[{qid}] dont_know={res['dont_know']} sources={res['sources']}")

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote {len(results)} results to {results_path}")


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: python run_questions.py <questions.json> <results.json>", file=sys.stderr)
        return 1

    questions_path = Path(sys.argv[1])
    results_path = Path(sys.argv[2])
    try:
        run_batch(questions_path, results_path)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
