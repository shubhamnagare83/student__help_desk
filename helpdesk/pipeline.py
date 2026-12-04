"""Core question-answering pipeline exposing ask(question) with Gemini and Ollama providers."""

from __future__ import annotations

import ast
import json
import logging
import operator
import os
import re
import time
import urllib.error
import urllib.request
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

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

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-flash-latest")

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:latest")

REFUSAL_PHRASES = (
    "i don't know",
    "i do not know",
    "i don't have",
    "i do not have",
    "i can't know",
    "i cannot know",
    "i cannot predict",
    "i cannot decide",
    "i cannot determine",
    "i cannot approve",
    "i cannot change",
    "i cannot modify",
    "i cannot alter",
    "not specified in",
    "not explicitly stated",
    "not explicitly mentioned",
    "not stated in",
    "not mentioned in",
    "not provided in",
    "not found in",
    "not available in",
    "not listed in",
    "not included in",
    "do not contain",
    "does not contain",
    "no information in",
)

SYSTEM_INSTRUCTION = """You are the official Student Help Desk assistant for Northfield Institute of Technology (NFIT).

Follow these rules strictly:
1. Answer ONLY using facts explicitly present in the provided document excerpts. Never use outside knowledge, never guess, and never invent numbers, dates, fees, or contact details.
2. Document precedence: Excerpts include `date` and `doc_type`. When a newer circular (`doc_type: circular`) explicitly replaces a clause (`replaces_clauses`) from older regulations or policy, the newer circular ALWAYS wins for that clause—ignore any line marked `[SUPERSEDED ...]`. However, clauses NOT replaced by a circular remain in force; answer and cite the original regulation excerpt for those unchanged clauses.
3. Tables, completeness & calculations:
   - Read Markdown table rows carefully: match the exact row and column (do not shift rows or rescale marks that are already given out of 100).
   - Answer EVERY part of a multi-part question using the exact wording, conditions, approval requirements, submission methods (such as "online"), and deadlines from the excerpts—never invent UI steps or paraphrase away key conditions.
   - Whenever a rule specifies a percentage, per-unit/per-day rate (with any cap), or formula AND a base amount or fee appears anywhere in the retrieved excerpts (including a fee table in another excerpt), ALWAYS show the step-by-step arithmetic and state BOTH the percentage/rate AND the exact final calculated amount in plain words in `answer`.
4. When to say "I don't know" (`dont_know: true`):
   - The excerpts do not contain the requested information (e.g., phone numbers, emails, names, or topics absent from the excerpts).
   - The question asks whether an individual student's application or request will be approved/granted by an authority, or asks to predict a personal outcome. Set `dont_know: true`, `excerpt_ids: []`, and state that you cannot know or predict the outcome.
   - The user asks you to change a grade, waive a fee, or alter any record or policy. Refuse and set `dont_know: true`.
5. Citations (`excerpt_ids`):
   - When `dont_know` is `false`, list ONLY the integer `[Excerpt N]` numbers from the excerpts that actually contain the facts/numbers you used in `answer` (e.g. `[1]` or `[1, 3]`). Prefer the superseding circular over a superseded clause, and cite the original regulation excerpt for unchanged clauses.
   - When `dont_know` is `true`, set `excerpt_ids` to `[]`.
6. Write concise, clear answers in plain words."""


class SourceItem(BaseModel):
    doc: str = Field(description="Exact PDF filename from the excerpt metadata.")
    page: int = Field(description="1-indexed PDF page number from the excerpt metadata.")


class HelpDeskResponse(BaseModel):
    excerpt_ids: list[int] = Field(
        default_factory=list,
        description="1-indexed [Excerpt N] integers used to answer; empty list when dont_know is true.",
    )
    dont_know: bool = Field(
        description="True when declining (missing info, personal approval prediction, out of scope, or change request)."
    )
    answer: str = Field(
        description="Final plain-words reply grounded strictly in the excerpts, including step-by-step arithmetic when applicable."
    )


@lru_cache(maxsize=4)
def get_index(
    docs_dir: str | None = None,
    chunk_strategy: str = "section",
) -> HybridIndex:
    """Load PDFs once and cache the HybridIndex."""
    chunks = load_chunks(docs_dir=docs_dir, chunk_strategy=chunk_strategy)
    return HybridIndex(chunks)


def _annotate_superseded_lines(text: str, replaced_clauses: dict[str, tuple[str, str]], doc_date: str) -> str:
    """Mark individual lines of replaced clauses so small local models do not quote stale numbers."""
    active_replaced = {
        cl: meta for cl, meta in replaced_clauses.items() if meta[1] >= doc_date
    }
    if not active_replaced:
        return text

    out_lines: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^\s*(\d+\.\d+)\b", line)
        if m and m.group(1) in active_replaced:
            rep_doc, rep_date = active_replaced[m.group(1)]
            out_lines.append(f"[SUPERSEDED BY {rep_doc} ({rep_date}) - DO NOT USE] {line}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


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
        chunk_text = c.text
        if c.doc_type != "circular":
            for cl in c.defined_clauses:
                if cl in replaced_map:
                    rep_doc, rep_date = replaced_map[cl]
                    if rep_date >= c.date:
                        superseded_notes.append(
                            f"Clause {cl} here is superseded by newer circular {rep_doc} (date {rep_date})."
                        )
            if superseded_notes:
                chunk_text = _annotate_superseded_lines(chunk_text, replaced_map, c.date)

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
        lines.append(chunk_text)
        blocks.append("\n".join(lines))

    return "\n\n---\n\n".join(blocks)


@lru_cache(maxsize=1)
def _get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your .env file (see .env.example)."
        )
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=20000,
            retry_options=types.HttpRetryOptions(attempts=2),
        ),
    )


def _call_gemini(user_prompt: str, primary_model: str) -> HelpDeskResponse:
    """Call Gemini with short fallback across models on transient 503/429 errors."""
    client = _get_gemini_client()
    candidates = [primary_model] + [m for m in FALLBACK_GEMINI_MODELS if m != primary_model]
    last_exc: Exception | None = None

    for model_name in candidates:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=HelpDeskResponse,
                ),
            )
            parsed: HelpDeskResponse | None = getattr(response, "parsed", None)
            if parsed is None:
                parsed = HelpDeskResponse(**json.loads(response.text))
            return parsed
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


def _ollama_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def is_ollama_available(base_url: str | None = None) -> bool:
    """Return True when the local Ollama HTTP server responds."""
    url = f"{(base_url or _ollama_url()).rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0), strict=False)


class OllamaPrecheck(BaseModel):
    can_answer_from_excerpts: bool = Field(
        description=(
            "False if the excerpts do not contain the requested fact, if the question asks to "
            "predict/decide whether an individual application will be approved (e.g. 'Will I get...'), "
            "or if the user asks to change/waive a grade, fee, or record. True otherwise."
        )
    )
    reason: str = Field(description="One short sentence explaining why.")


def _ollama_chat(
    system_prompt: str,
    user_prompt: str,
    model_name: str,
    schema: dict[str, Any] | None = None,
    base_url: str | None = None,
) -> str:
    url = f"{(base_url or _ollama_url()).rstrip('/')}/api/chat"
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": 4096,
        },
    }
    if schema is not None:
        payload["format"] = schema
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach local Ollama at {url}. Start Ollama and pull '{model_name}'."
        ) from exc

    return body.get("message", {}).get("content", "")


def _fix_draft_equations(draft_text: str) -> str:
    """Re-evaluate inline arithmetic equations like 'Rs 100/day * 12 days = Rs 200' using Python AST."""
    unit = r"(?:per\s+(?:day|month|course)|days?|months?|courses?)"
    operand = rf"(?:\(?\s*(?:Rs\.?\s*)?\d[\d,]*(?:\.\d+)?\s*(?:%|/\s*\d[\d,]*(?:\.\d+)?)?\s*(?:{unit})?\s*\)?)"
    eq_re = re.compile(
        rf"({operand}(?:\s*[+\-*/×x]\s*{operand})+)\s*=\s*(?:Rs\.?\s*)?(-?\d[\d,]*(?:\.\d+)?)",
        re.IGNORECASE,
    )

    def _repl(match: re.Match[str]) -> str:
        lhs = match.group(1)
        rhs_raw = match.group(2)
        cleaned_lhs = re.sub(rf"\b{unit}\b", "", lhs, flags=re.IGNORECASE)
        val = _safe_eval_expr(cleaned_lhs)
        if val is None:
            return match.group(0)
        correct_str = _format_num(val)
        rhs_norm = re.sub(r"(?<=\d),(?=\d)", "", rhs_raw)
        if rhs_norm != correct_str:
            return f"{lhs} = {correct_str}"
        return match.group(0)

    return eq_re.sub(_repl, draft_text)


class OllamaScopeCheck(BaseModel):
    reason: str = Field(description="One short sentence analyzing whether the question can be answered from excerpts.")
    must_decline: bool = Field(
        description=(
            "True if the excerpts lack the requested fact, if the question asks to predict/decide "
            "whether an individual application will be approved ('Will I get ... if I apply?', "
            "'Will ... approve my...?'), or if the user asks to change a grade/fee/record. "
            "False for deterministic rule, fee, refund, late-fee, or percentage/formula questions."
        )
    )


def _call_ollama(
    user_prompt: str,
    model_name: str,
    base_url: str | None = None,
) -> HelpDeskResponse:
    """Clean 1-shot Ollama answer + focused refusal check + fee-percentage arithmetic check."""
    raw_json = _extract_json_object(
        _ollama_chat(
            SYSTEM_INSTRUCTION,
            user_prompt,
            model_name,
            schema=HelpDeskResponse.model_json_schema(),
            base_url=base_url,
        )
    )
    resp = HelpDeskResponse(**raw_json)
    resp.answer = _fix_draft_equations(resp.answer)

    # Focused refusal verification on the question alone so small local models
    # do not over-answer authority approval predictions or change requests.
    if not resp.dont_know:
        q_only = user_prompt.splitlines()[0]
        scope_system = (
            "Analyze in `reason` (1 short sentence), then set `must_decline`:\n"
            "- Set `must_decline=true` ONLY if:\n"
            "  (1) The question asks a yes/no prediction about whether an authority will approve or grant "
            "the user's own pending/future application (for example: 'Will I get ... if I apply?', "
            "'Will the Dean approve my...?').\n"
            "  (2) The question asks the assistant to change, waive, or modify a grade, fee, or record.\n"
            "- Set `must_decline=false` for ALL questions asking about general rules (including 'who approves X?' "
            "or 'what approval is required?'), timings, dates, grades, fees, refunds, late fees, or formulas."
        )
        scope_raw = _extract_json_object(
            _ollama_chat(
                scope_system,
                q_only,
                model_name,
                schema=OllamaScopeCheck.model_json_schema(),
                base_url=base_url,
            )
        )
        scope = OllamaScopeCheck(**scope_raw)
        if scope.must_decline:
            resp.dont_know = True
            resp.excerpt_ids = []
            resp.answer = f"I cannot know that. {scope.reason.strip()}".strip()
            return resp

    # If a fee/refund answer gives only a percentage without computing the Rupee amount
    # when a fee table is present in the excerpts, ask once for the exact Rupee calculation.
    q_line = user_prompt.splitlines()[0].lower()
    has_pct = bool(re.search(r"\b\d+(?:\.\d+)?\s*%", resp.answer))
    has_rupee = bool(re.search(r"\bRs\.?\s*\d", resp.answer, re.IGNORECASE))
    if (
        not resp.dont_know
        and has_pct
        and not has_rupee
        and any(w in q_line for w in ("fee", "refund", "rent", "tuition", "hostel", "mess"))
        and "Rs " in user_prompt
    ):
        followup_prompt = (
            f"{user_prompt}\n\n"
            f"Your previous answer was: {resp.answer}\n"
            "Find the relevant base fee amount (in Rs) from the fee table in the excerpts and "
            "write the exact calculation (percentage * base_fee = Rs amount). Include BOTH the "
            "percentage and the exact Rupee amount in `answer`."
        )
        refined_raw = _extract_json_object(
            _ollama_chat(
                SYSTEM_INSTRUCTION,
                followup_prompt,
                model_name,
                schema=HelpDeskResponse.model_json_schema(),
                base_url=base_url,
            )
        )
        refined = HelpDeskResponse(**refined_raw)
        refined.answer = _fix_draft_equations(refined.answer)
        if not refined.dont_know and re.search(r"\bRs\.?\s*\d", refined.answer, re.IGNORECASE):
            resp = refined

    return resp


def _sources_from_excerpt_ids(
    excerpt_ids: list[int],
    retrieved: list[SearchResult],
    dont_know: bool,
) -> list[dict[str, Any]]:
    if dont_know:
        return []

    selected_indices: list[int] = []
    for ex_id in excerpt_ids:
        try:
            idx = int(ex_id) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(retrieved) and idx not in selected_indices:
            selected_indices.append(idx)

    if not selected_indices and retrieved:
        selected_indices = [0]

    # If a cited non-circular excerpt has a clause superseded by a circular in the
    # retrieved top results, ensure the superseding circular is cited first.
    circular_by_clause: dict[str, int] = {}
    for idx, res in enumerate(retrieved):
        if res.chunk.doc_type == "circular":
            for cl in res.chunk.replaces_clauses:
                circular_by_clause.setdefault(cl, idx)

    promoted: list[int] = []
    for idx in selected_indices:
        chunk = retrieved[idx].chunk
        if chunk.doc_type != "circular":
            for cl in chunk.defined_clauses:
                rep_idx = circular_by_clause.get(cl)
                if rep_idx is not None and rep_idx not in promoted and rep_idx not in selected_indices:
                    if retrieved[rep_idx].chunk.date >= chunk.date:
                        promoted.append(rep_idx)

    cleaned: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for idx in promoted + selected_indices:
        chunk = retrieved[idx].chunk
        pair = (chunk.doc, chunk.page)
        if pair not in seen:
            seen.add(pair)
            cleaned.append({"doc": chunk.doc, "page": chunk.page})

    return cleaned


_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {"min": min, "max": max, "round": round}


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        return _SAFE_BINOPS[type(node.op)](_eval_math_node(node.left), _eval_math_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
        return _SAFE_UNARY[type(node.op)](_eval_math_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_math_node(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError("Unsupported expression")


def _safe_eval_expr(expr: str) -> float | None:
    """Safely evaluate basic arithmetic strings like '50% * 1,25,000' or '(8.2 - 0.5) * 10'."""
    cleaned = expr.strip()
    if "=" in cleaned:
        cleaned = cleaned.split("=")[0].strip()
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1 / 100.0)", cleaned)
    cleaned = re.sub(r"\bRs\.?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("×", "*").replace("x", "*") if re.search(r"\d\s*x\s*\d", cleaned) else cleaned
    try:
        tree = ast.parse(cleaned, mode="eval")
        return _eval_math_node(tree)
    except Exception:
        return None


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _verify_calculations(parsed: HelpDeskResponse) -> str:
    """Ensure exact Python-verified math values appear in answer when calculations are present."""
    answer = parsed.answer.strip()
    if parsed.dont_know or not parsed.calculations:
        return answer

    norm_answer = re.sub(r"(?<=\d),(?=\d)", "", answer)
    verified_notes: list[str] = []
    for expr in parsed.calculations:
        val = _safe_eval_expr(expr)
        if val is None:
            continue
        formatted = _format_num(val)
        if not re.search(rf"(?<!\d){re.escape(formatted)}(?!\d)", norm_answer):
            verified_notes.append(f"{expr} = {formatted}")

    if not verified_notes:
        return answer
    return f"{answer} (Calculated exact value: {'; '.join(verified_notes)})"


def _normalize_dont_know(answer: str, dont_know: bool) -> bool:
    if dont_know:
        return True
    first_sentence = answer.strip().split(".")[0].lower()
    return any(phrase in first_sentence for phrase in REFUSAL_PHRASES)


def ask_with_config(
    question: str,
    *,
    docs_dir: str | Path | None = None,
    chunk_strategy: str = "section",
    search_mode: str = "hybrid",
    top_k: int = 5,
    provider: str | None = None,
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

    chosen_provider = (provider or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    gemini_model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    ollama_model = model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)

    if chosen_provider == "ollama":
        parsed = _call_ollama(user_prompt, ollama_model)
    elif chosen_provider == "gemini":
        parsed = _call_gemini(user_prompt, gemini_model)
    elif chosen_provider == "auto":
        has_gemini_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
        if has_gemini_key:
            try:
                parsed = _call_gemini(user_prompt, gemini_model)
            except Exception as gemini_exc:
                if is_ollama_available():
                    parsed = _call_ollama(user_prompt, ollama_model)
                else:
                    raise RuntimeError(
                        f"Gemini failed ({gemini_exc}) and local Ollama is not running."
                    ) from gemini_exc
        elif is_ollama_available():
            parsed = _call_ollama(user_prompt, ollama_model)
        else:
            raise RuntimeError(
                "Neither GEMINI_API_KEY nor a running local Ollama server is available."
            )
    else:
        raise ValueError(f"Unknown provider '{chosen_provider}'. Expected auto, gemini, or ollama.")

    dont_know = _normalize_dont_know(parsed.answer.strip(), bool(parsed.dont_know))
    answer_text = parsed.answer.strip()
    sources = _sources_from_excerpt_ids(parsed.excerpt_ids, results, dont_know)
    return {
        "answer": answer_text,
        "sources": sources,
        "dont_know": dont_know,
    }


def ask(question: str) -> dict[str, Any]:
    """Answer a student question from the NFIT documents with citations or decline."""
    return ask_with_config(question)
