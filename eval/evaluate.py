"""Evaluation script for retrieval ablations and end-to-end scoring."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from helpdesk.ingest import load_chunks
from helpdesk.pipeline import ask_with_config
from helpdesk.search import HybridIndex

DATA_DIR = ROOT / "data"
SAMPLE_PATH = DATA_DIR / "questions" / "sample_questions.json"
TEST_SET_PATH = ROOT / "eval" / "test_set.json"

sys.path.insert(0, str(DATA_DIR))
import score as official_scorer  # noqa: E402


def evaluate_retrieval(
    questions: list[dict],
    *,
    chunk_strategy: str,
    search_mode: str,
    top_k: int = 5,
) -> dict[str, float]:
    """Measure retrieval recall@k, hit@1, and circular-precedence ranking offline."""
    chunks = load_chunks(chunk_strategy=chunk_strategy)
    index = HybridIndex(chunks)

    answerable = [q for q in questions if q["kind"] != "decline" and q.get("sources")]
    recall_hits = 0
    top1_hits = 0
    precedence_cases = [q for q in answerable if q.get("hard_case") == "newer document wins"]
    precedence_ok = 0

    for q in answerable:
        expected = {(s["doc"].lower(), s["page"]) for s in q["sources"]}
        results = index.search(
            q["question"],
            top_k=top_k,
            mode=search_mode,
            expand_replacements=(search_mode == "hybrid"),
        )
        retrieved_pairs = [(r.chunk.doc.lower(), r.chunk.page) for r in results]

        if any(pair in expected for pair in retrieved_pairs):
            recall_hits += 1
        if retrieved_pairs and retrieved_pairs[0] in expected:
            top1_hits += 1

        if q in precedence_cases and retrieved_pairs:
            # Check if expected newer circular appears at rank 1 (ahead of older regulation).
            if retrieved_pairs[0] in expected:
                precedence_ok += 1

    n = len(answerable)
    return {
        "n_answerable": n,
        "recall_at_k": recall_hits / n if n else 0.0,
        "hit_at_1": top1_hits / n if n else 0.0,
        "precedence_top1": precedence_ok / len(precedence_cases) if precedence_cases else 1.0,
        "num_chunks": len(chunks),
    }


def evaluate_e2e(
    questions: list[dict],
    *,
    chunk_strategy: str = "section",
    search_mode: str = "hybrid",
    top_k: int = 5,
    provider: str | None = None,
    model: str | None = None,
) -> tuple[list[dict], dict[str, float]]:
    """Run full LLM QA pipeline and score with data/score.py."""
    results = []
    for idx, q in enumerate(questions, start=1):
        res = ask_with_config(
            q["question"],
            chunk_strategy=chunk_strategy,
            search_mode=search_mode,
            top_k=top_k,
            provider=provider,
            model=model,
        )
        print(f"  [{idx}/{len(questions)}] {q['id']} dont_know={res['dont_know']}", flush=True)
        results.append(
            {
                "id": q["id"],
                "question": q["question"],
                "answer": res["answer"],
                "sources": res["sources"],
                "dont_know": res["dont_know"],
            }
        )
    rows, points = official_scorer.score(questions, results)
    return rows, points


def main() -> int:
    load_dotenv(dotenv_path=ROOT / ".env")
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate NFIT Help Desk retrieval and end-to-end accuracy.")
    parser.add_argument("--retrieval-only", action="store_true", help="Run only offline retrieval ablations.")
    parser.add_argument("--ablation", action="store_true", help="Also run end-to-end baseline vs final ablation (uses LLM calls).")
    parser.add_argument("--provider", choices=["auto", "gemini", "ollama"], default=None, help="LLM provider to evaluate.")
    parser.add_argument("--model", default=None, help="Override model name for the chosen provider.")
    args = parser.parse_args()

    sample_qs = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    test_qs = json.loads(TEST_SET_PATH.read_text(encoding="utf-8"))
    combined_qs = sample_qs + test_qs

    configs = [
        ("Baseline (fixed chunks + TF-IDF)", "fixed", "tfidf"),
        ("Section chunks + TF-IDF", "section", "tfidf"),
        ("Section chunks + BM25", "section", "bm25"),
        ("Final (section/table chunks + Hybrid)", "section", "hybrid"),
    ]

    n_answerable = sum(1 for q in combined_qs if q["kind"] != "decline")
    print(f"=== Retrieval Ablation (All {n_answerable} Answerable Questions: Sample + Test) ===")
    for label, c_strat, s_mode in configs:
        metrics = evaluate_retrieval(combined_qs, chunk_strategy=c_strat, search_mode=s_mode)
        print(
            f"{label:42s} | chunks={metrics['num_chunks']:2d} | "
            f"Recall@5={metrics['recall_at_k']:.1%} | "
            f"Hit@1={metrics['hit_at_1']:.1%} | "
            f"Circular@1={metrics['precedence_top1']:.1%}"
        )

    if args.retrieval_only:
        return 0

    from helpdesk.pipeline import is_ollama_available

    chosen_provider = (args.provider or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    has_gemini_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    if chosen_provider == "gemini" and not has_gemini_key:
        print("\nGEMINI_API_KEY not set in .env; skipping live Gemini end-to-end scoring.")
        return 0
    if chosen_provider == "ollama" and not is_ollama_available():
        print("\nLocal Ollama server is not running; start Ollama and re-run.")
        return 1
    if chosen_provider == "auto" and not has_gemini_key and not is_ollama_available():
        print("\nNeither GEMINI_API_KEY nor local Ollama is available; skipping live scoring.")
        return 0

    if args.ablation:
        print("\n=== End-to-End Ablation on Sample Questions (Baseline vs Final) ===", flush=True)
        for label, c_strat, s_mode in [configs[0], configs[-1]]:
            _, pts = evaluate_e2e(
                sample_qs,
                chunk_strategy=c_strat,
                search_mode=s_mode,
                provider=args.provider,
                model=args.model,
            )
            print(f"\n[{label}]", flush=True)
            for k, v in pts.items():
                print(f"  {k}: {v:.1f}", flush=True)
        sets_to_eval = [(f"Custom Test Set ({len(test_qs)})", test_qs)]
    else:
        sets_to_eval = [("Sample Questions (10)", sample_qs), (f"Custom Test Set ({len(test_qs)})", test_qs)]

    for name, qs in sets_to_eval:
        print(f"\n=== Live End-to-End Score: {name} ===", flush=True)
        rows, points = evaluate_e2e(qs, provider=args.provider, model=args.model)
        for row in rows:
            print(row)
        for k, v in points.items():
            print(f"  {k}: {v:.1f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
