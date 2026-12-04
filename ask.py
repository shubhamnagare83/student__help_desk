"""CLI entry point for asking a single question: python ask.py "your question"."""

from __future__ import annotations

import argparse
import json
import sys

from helpdesk.pipeline import ask, ask_with_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the NFIT Campus Student Help Desk.")
    parser.add_argument("question", nargs="+", help="Question to ask the help desk.")
    parser.add_argument("--json", action="store_true", help="Print raw JSON output.")
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "ollama"],
        default=None,
        help="Override LLM_PROVIDER (auto, gemini, or ollama).",
    )
    args = parser.parse_args()

    question = " ".join(args.question).strip()
    try:
        result = ask_with_config(question, provider=args.provider) if args.provider else ask(question)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print(f"Answer: {result['answer']}")
    if result["sources"]:
        src_str = ", ".join(f"{s['doc']} (page {s['page']})" for s in result["sources"])
        print(f"Sources: {src_str}")
    else:
        print("Sources: none")
    print(f"Dont know: {result['dont_know']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
