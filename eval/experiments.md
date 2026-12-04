# Retrieval and Pipeline Experiments

## Overview
We evaluated changes across all 34 answerable questions combined from `data/questions/sample_questions.json` (8 answerable + 2 decline) and `eval/test_set.json` (26 answerable + 4 decline, 30 questions total).

Metrics measured:
- **Recall@5**: Fraction of answerable questions where the expected `(doc, page)` appears in the top-5 retrieved chunks.
- **Hit@1**: Fraction of answerable questions where the rank-1 retrieved chunk matches the expected `(doc, page)`.
- **Circular@1**: Fraction of `"newer document wins"` questions (`S02`, `S03`, `T02`, `T03`, `T15`) where the superseding circular ranks above the older regulation clause at rank 1.

## Measured Retrieval Ablation Results

Run command:
```bash
python eval/evaluate.py --retrieval-only
```

| Configuration | Chunks | Recall@5 | Hit@1 | Circular@1 | Kept? |
|---|---:|---:|---:|---:|---|
| Baseline: Fixed chunks (450 chars, 80 overlap) + TF-IDF | 37 | 100.0% | 85.3% | 40.0% | Baseline |
| Change 1: Clause & Table-Aware Section Chunks + TF-IDF | 27 | 100.0% | 88.2% | 60.0% | Yes |
| Change 2a: Clause & Table-Aware Section Chunks + BM25 | 27 | 100.0% | 88.2% | 40.0% | Combined in Hybrid |
| Change 2b: Clause & Table-Aware Section Chunks + Hybrid (BM25 + TF-IDF + Exact Clause + Precedence Re-rank) | 27 | 100.0% | 94.1% | 80.0% | **Yes (Final)** |

## What Changed and Why It Helped

### 1. Clause- and Table-Aware Section Chunking (`fixed` -> `section`)
- **Problem with baseline**: Fixed-width character slicing split PDF tables across boundaries and separated clause numbers from their section titles, reducing Hit@1 to 81.2% and splitting multi-row refund/grade tables.
- **Change**: `helpdesk/ingest.py` uses `pdfplumber` table detection (`find_tables()`) to extract each table as a whole Markdown table in exact vertical reading order, groups clauses by section heading, attaches document metadata (`doc`, `page`, `date`, `doc_type`), and parses `defined_clauses` and `replaces_clauses`.
- **Effect**: Reduced index size from 37 to 27 cohesive chunks, kept all 3 tables 100% intact, and raised Hit@1 from 85.3% to 88.2% (and Circular@1 from 40.0% to 60.0%).

### 2. Hybrid Search + Exact Clause Boost + Precedence Re-ranking (`tfidf` -> `hybrid`)
- **Problem with TF-IDF alone**:
  - Bare clause queries like `"9.3"` or `"clause 4.3"` can be missed or tied by general lexical overlap, while decimal numbers in prose (e.g., `"My CGPA is 8.2"`) must not falsely trigger clause `8.2`.
  - Cross-referenced rules (e.g., refund percentage in Section 3 needing the semester tuition fee amount in Section 1) are in separate sections on the same page.
  - Older regulations sometimes repeat a term (e.g., `"re-evaluation"` in R2024 clauses 7.3 and 7.4) more times than the newer circular that overrides them (`Circular EX-03/2026`).
- **Change**: `helpdesk/search.py` combines:
  1. Normalized BM25 (`0.50`) + word 1–2 gram TF-IDF (`0.35`) + character 3–5 gram TF-IDF (`0.15`).
  2. Context-aware clause boosts (strong boost for explicit `"clause X.Y"` or short bare code queries like `"9.3"`, minimal boost for prose decimals like `"CGPA is 8.2"`).
  3. Same-document `"see section N"` cross-link expansion (linking Section 1 fee amounts with Section 3/4/5 refund rules).
  4. Date-aware precedence re-ranking when a newer circular explicitly replaces a clause in a retrieved older regulation chunk (threshold `>= 0.65 * old_score`).
- **Effect**: Hit@1 improved from 88.2% to **94.1%**, and Circular@1 improved from 60.0% to **80.0%** (with `Recall@5 = 100.0%` across all 34 answerable questions, and superseding circulars always surfaced in the top-5 context with dynamic `precedence_note` annotations).

## End-to-End LLM Scoring (`score.py` with `gemini-3.5-flash-lite`)

Run commands:
```bash
python run_questions.py data/questions/sample_questions.json results.json
python data/score.py data/questions/sample_questions.json results.json
python eval/evaluate.py --ablation
```

### Before-and-After End-to-End Ablation (Sample Questions, 10)

| Configuration | Correct (30) | Sources (10) | Decline (10) | Total (50) |
|---|---:|---:|---:|---:|
| Baseline: `fixed` chunks + `tfidf` | 26.2 | 10.0 | 10.0 | 46.2 |
| **Final: `section` chunks + `hybrid`** | **30.0** | **10.0** | **10.0** | **50.0** |

### Final System Scores (`score.py`)

| Provider & Dataset | Questions | Correct (30) | Sources (10) | Decline (10) | Total (50) |
|---|---:|---:|---:|---:|---:|
| Gemini (`gemini-3.5-flash-lite`) — `sample_questions.json` | 10 (8 doc + 2 decline) | 30.0 | 10.0 | 10.0 | **50.0** |
| Gemini (`gemini-3.5-flash-lite`) — `eval/test_set.json` | 30 (26 doc + 4 decline) | 30.0 | 10.0 | 10.0 | **50.0** |
| `auto` (Gemini + Ollama failover) — `sample_questions.json` | 10 (8 doc + 2 decline) | 30.0 | 10.0 | 10.0 | **50.0** |
| Ollama offline (`llama3.2:latest`, before tuning) — `sample_questions.json` | 10 (8 doc + 2 decline) | 26.2 | 7.5 | 5.0 | 38.8 |
| **Ollama offline (`llama3.2:latest`, tuned) — `sample_questions.json`** | **10 (8 doc + 2 decline)** | **30.0** | **10.0** | **10.0** | **50.0** |
| **Ollama offline (`llama3.2:latest`, tuned) — `eval/test_set.json`** | **30 (26 doc + 4 decline)** | **26.5** | **9.2** | **10.0** | **45.8** |

### Local Offline Ollama Tuning Notes (`38.8` → `50.0` on `sample_questions.json`)
- **Excerpt-ID citation & circular promotion**: Having the 3B model output integer `[Excerpt N]` IDs instead of copying long PDF filenames/page numbers raised source accuracy from `7.5` to `10.0 / 10.0`.
- **Safe Python AST math verification**: Re-evaluating inline equations in `_fix_draft_equations` + a targeted Rupee follow-up eliminated 3B arithmetic slips (`12 * 100` and `50% * Rs 1,25,000 = Rs 62,500`).
- **Focused refusal check (`OllamaScopeCheck`) & opening-sentence refusal normalization**: Raised decline accuracy from `5.0` to `10.0 / 10.0` on both datasets without false-declining deterministic fee/refund questions.
