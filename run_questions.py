"""Batch runner: python run_questions.py <questions.json> <results.json>."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from helpdesk.pipeline import ask, ask_with_config


def run_batch(
    questions_path: Path,
    results_path: Path,
    provider: str | None = None,
) -> None:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    results = []

    for item in questions:
        qid = item["id"]
        qtext = item["question"]
        res = ask_with_config(qtext, provider=provider) if provider else ask(qtext)
        results.append(
            {
                "id": qid,
                "question": qtext,
                "answer": res["answer"],
                "sources": res["sources"],
                "dont_know": res["dont_know"],
            }
        )
        print(f"[{qid}] dont_know={res['dont_know']} sources={res['sources']}", flush=True)

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote {len(results)} results to {results_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a batch of questions and write results JSON.")
    parser.add_argument("questions", help="Input questions JSON file.")
    parser.add_argument("results", help="Output results JSON file.")
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "ollama"],
        default=None,
        help="Override LLM_PROVIDER (auto, gemini, or ollama).",
    )
    args = parser.parse_args()

    try:
        run_batch(Path(args.questions), Path(args.results), provider=args.provider)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
