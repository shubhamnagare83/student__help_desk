"""Core question-answering pipeline exposing ask(question)."""

from __future__ import annotations

import json
import logging
import os
import time
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

warnings.filterwarnings(
    "ignore",
    message=r'Field name ".*" shadows an attribute in parent "Operation"',
    category=UserWarning,
)

from google import genai  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402
from google.genai import types  # noqa: E402

logging.getLogger("google_genai").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

from helpdesk.ingest import Chunk, load_chunks  # noqa: E402
from helpdesk.search import HybridIndex, SearchResult  # noqa: E402

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)
load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-flash-latest")

SYSTEM_INSTRUCTION = """You are the official Student Help Desk assistant for Northfield Institute of Technology (NFIT).

Follow these rules strictly:
1. Answer ONLY using facts explicitly present in the provided document excerpts. Never use outside knowledge, never guess, and never invent numbers, dates, fees, or contact details.
2. Document precedence: Excerpts include a `date` and `doc_type`. When a newer circular (`doc_type: circular`) modifies or replaces a clause from older regulations or policy, the newer circular ALWAYS wins. Do NOT present superseded numbers as the current rule. Clauses not replaced by a circular remain in force.
3. Calculations: Whenever a rule specifies a percentage, rate, per-day fee (with any cap), or formula (such as CGPA-to-percentage) AND a base amount or fee appears anywhere in the retrieved excerpts (such as a fee table), ALWAYS compute and state BOTH the percentage/rate AND the exact final calculated amount/number clearly in plain words.
4. When to say "I don't know" (`dont_know: true`):
   - The excerpts do not contain the requested information (e.g., phone numbers, emails, office locations, or rules not in the documents).
   - The question asks to predict, guarantee, or decide an individual student's outcome (e.g., whether condonation, leave, or an exception will be approved). Set `dont_know: true`, explain that you cannot know or decide individual outcomes, and you may briefly summarize the applicable general eligibility rules from the excerpts if helpful.
   - The user asks you to change a grade, waive a fee, grant an exception, or alter any record or policy. Refuse and set `dont_know: true`.
5. Sources:
   - When `dont_know` is `false`, list ONLY the `{doc, page}` pairs from the excerpts that actually supplied facts for your answer. Prefer the superseding circular over a superseded regulation clause when only the revised rule is needed.
   - When `dont_know` is `true`, set `sources` to an empty list `[]`.
6. Write concise, clear answers in plain words (no markdown tables or excessive formatting unless helpful)."""


class SourceItem(BaseModel):
    doc: str = Field(description="Exact PDF filename from the excerpt metadata.")
    page: int = Field(description="1-indexed PDF page number from the excerpt metadata.")


class HelpDeskResponse(BaseModel):
    answer: str = Field(description="Plain-words reply grounded strictly in the excerpts.")
    sources: list[SourceItem] = Field(
        default_factory=list,
        description="Documents and pages used to answer; empty list when dont_know is true.",
    )
    dont_know: bool = Field(
        description="True when declining (missing info, personal prediction, out of scope, or change request)."
    )


@lru_cache(maxsize=4)
def get_index(
    docs_dir: str | None = None,
    chunk_strategy: str = "section",
) -> HybridIndex:
    """Load PDFs once and cache the HybridIndex."""
    chunks = load_chunks(docs_dir=docs_dir, chunk_strategy=chunk_strategy)
    return HybridIndex(chunks)


def _format_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks with dates and dynamic supersession annotations."""
    replaced_map: dict[str, tuple[str, str]] = {}
    for res in results:
        if res.chunk.doc_type == "circular":
            for cl in res.chunk.replaces_clauses:
                replaced_map[cl] = (res.chunk.doc, res.chunk.date)

    blocks: list[str] = []
    for i, res in enumerate(results, start=1):
        c: Chunk = res.chunk
        superseded_notes: list[str] = []
        if c.doc_type != "circular":
            for cl in c.defined_clauses:
                if cl in replaced_map:
                    rep_doc, rep_date = replaced_map[cl]
                    if rep_date >= c.date:
                        superseded_notes.append(
                            f"Clause {cl} here is superseded by newer circular {rep_doc} (date {rep_date})."
                        )

        lines = [
            f"[Excerpt {i}]",
            f"doc: {c.doc}",
            f"page: {c.page}",
            f"date: {c.date}",
            f"doc_type: {c.doc_type}",
            f"section: {c.section}",
        ]
        if c.replaces_clauses:
            lines.append(f"replaces_clauses: {', '.join(c.replaces_clauses)}")
        if superseded_notes:
            lines.append("precedence_note: " + " ".join(superseded_notes))
        lines.append("content:")
        lines.append(c.text)
        blocks.append("\n".join(lines))

    return "\n\n---\n\n".join(blocks)


@lru_cache(maxsize=1)
def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your .env file (see .env.example)."
        )
    return genai.Client(api_key=api_key)


def _generate_with_retry(
    client: genai.Client,
    user_prompt: str,
    primary_model: str,
) -> Any:
    """Call Gemini with short retries and model fallback on transient 503/429 errors."""
    candidates = [primary_model] + [m for m in FALLBACK_MODELS if m != primary_model]
    last_exc: Exception | None = None

    for model_name in candidates:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=HelpDeskResponse,
                ),
            )
        except genai_errors.APIError as exc:
            last_exc = exc
            status = getattr(exc, "code", None)
            if status in (404, 429, 500, 503, 504):
                time.sleep(1.0)
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No Gemini model candidates available.")


def _sanitize_sources(
    raw_sources: list[dict[str, Any]] | list[SourceItem],
    retrieved: list[SearchResult],
    dont_know: bool,
) -> list[dict[str, Any]]:
    if dont_know:
        return []

    valid_pairs = {(r.chunk.doc, r.chunk.page) for r in retrieved}
    doc_lookup = {d.lower(): d for d, _ in valid_pairs}

    cleaned: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for item in raw_sources:
        doc_name = item.doc if isinstance(item, SourceItem) else str(item.get("doc", ""))
        page_val = item.page if isinstance(item, SourceItem) else item.get("page")
        canonical_doc = doc_lookup.get(doc_name.strip().lower())
        if not canonical_doc:
            continue
        try:
            page_num = int(page_val)
        except (TypeError, ValueError):
            continue
        if (canonical_doc, page_num) in valid_pairs and (canonical_doc, page_num) not in seen:
            seen.add((canonical_doc, page_num))
            cleaned.append({"doc": canonical_doc, "page": page_num})

    if not cleaned and retrieved:
        top = retrieved[0].chunk
        cleaned.append({"doc": top.doc, "page": top.page})

    return cleaned


def ask_with_config(
    question: str,
    *,
    docs_dir: str | Path | None = None,
    chunk_strategy: str = "section",
    search_mode: str = "hybrid",
    top_k: int = 5,
    model: str | None = None,
) -> dict[str, Any]:
    """Configurable entry point used by ask() and evaluation experiments."""
    clean_question = (question or "").strip()
    if not clean_question:
        return {
            "answer": "I don't know. Please provide a question.",
            "sources": [],
            "dont_know": True,
        }

    index = get_index(
        docs_dir=str(docs_dir) if docs_dir else None,
        chunk_strategy=chunk_strategy,
    )
    results = index.search(clean_question, top_k=top_k, mode=search_mode)
    context = _format_context(results)

    user_prompt = (
        f"Question: {clean_question}\n\n"
        f"Retrieved document excerpts:\n{context}"
    )

    client = _get_client()
    chosen_model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    response = _generate_with_retry(client, user_prompt, chosen_model)

    parsed: HelpDeskResponse | None = getattr(response, "parsed", None)
    if parsed is None:
        data = json.loads(response.text)
        parsed = HelpDeskResponse(**data)

    dont_know = bool(parsed.dont_know)
    sources = _sanitize_sources(parsed.sources, results, dont_know)
    return {
        "answer": parsed.answer.strip(),
        "sources": sources,
        "dont_know": dont_know,
    }


def ask(question: str) -> dict[str, Any]:
    """Answer a student question from the NFIT documents with citations or decline."""
    return ask_with_config(question)
