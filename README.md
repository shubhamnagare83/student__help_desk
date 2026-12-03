# NFIT Campus Student Help Desk

A terminal-based, document-grounded AI Student Help Desk for **Northfield Institute of Technology (NFIT)** built with Python, `pdfplumber`, hybrid search (BM25 + TF-IDF + exact clause matching), and the Google Gemini API (`google-genai`).

## Features
- **Clause- & Table-Aware PDF Ingestion (`helpdesk/ingest.py`)**: Extracts clean text, 1-indexed PDF page numbers, document issue/approval dates, and intact Markdown tables using `pdfplumber`. Parses clause definitions and explicit circular replacements (`replaces_clauses`).
- **Hybrid Retrieval (`helpdesk/search.py`)**: Combines BM25, word 1–2 gram TF-IDF, character 3–5 gram TF-IDF, exact clause/circular matching (e.g., `"9.3"`, `"clause 4.3"`), same-document cross-reference linking, and date-aware superseding circular re-ranking.
- **Grounded Answer Generation (`helpdesk/pipeline.py`)**: Exposes `ask(question) -> {"answer": str, "sources": [{"doc": str, "page": int}], "dont_know": bool}` using structured JSON output from Gemini. Enforces newer-circular precedence and returns `dont_know: true` when information is absent, asks for personal outcome predictions, or requests record/grade changes.

## Project Structure
```text
.
├── .env.example
├── .gitignore
├── README.md
├── ask.py                  # CLI: python ask.py "your question"
├── run_questions.py        # Batch runner: python run_questions.py <questions.json> <results.json>
├── requirements.txt
├── helpdesk/
│   ├── __init__.py
│   ├── ingest.py           # PDF parsing, date/clause extraction, table-preserving chunking
│   ├── search.py           # BM25 + TF-IDF + exact clause + precedence retrieval
│   └── pipeline.py         # ask(question) entry point using Gemini structured output
├── eval/
│   ├── test_set.json       # 30 custom evaluation questions (26 document + 4 decline)
│   ├── evaluate.py         # Retrieval ablation + live score.py evaluation runner
│   └── experiments.md      # Before-and-after experiment notes and scores
└── data/                   # Unzipped campus_capstone_pack (gitignored, never committed)
```

## Setup

1. **Create and activate a virtual environment** (Python 3.10+):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your Gemini API key**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your real `GEMINI_API_KEY=...` (never commit `.env`).

4. **Add the data pack**:
   Unzip `campus_capstone_pack.zip` into `data/` so `data/documents/`, `data/questions/sample_questions.json`, and `data/score.py` exist locally (`data/` is listed in `.gitignore`).

## Usage

Ask a single question from the terminal:
```bash
python ask.py "What minimum attendance do I need to write the exam?"
```

Run a batch of questions and score with the official scorer:
```bash
python run_questions.py data/questions/sample_questions.json results.json
python data/score.py data/questions/sample_questions.json results.json
```

Run the evaluation suite:
```bash
# Offline retrieval ablation (no API key needed)
python eval/evaluate.py --retrieval-only

# Full evaluation on sample_questions.json and eval/test_set.json (uses GEMINI_API_KEY from .env)
python eval/evaluate.py
```

## Measured Scores

### Retrieval Ablation (34 answerable questions across `sample_questions.json` + `eval/test_set.json`)
| Configuration | Chunks | Recall@5 | Hit@1 | Circular@1 |
|---|---:|---:|---:|---:|
| Baseline (`fixed` chunks + `tfidf`) | 37 | 100.0% | 85.3% | 40.0% |
| `section` chunks + `tfidf` | 27 | 100.0% | 88.2% | 60.0% |
| `section` chunks + `bm25` | 27 | 100.0% | 88.2% | 40.0% |
| **Final (`section` chunks + `hybrid`)** | **27** | **100.0%** | **94.1%** | **80.0%** |

See [eval/experiments.md](eval/experiments.md) for detailed ablation notes.

### End-to-End `score.py` Results (Live Gemini API)
| Dataset | Questions | Correct (30) | Sources (10) | Decline (10) | Total (50) |
|---|---:|---:|---:|---:|---:|
| Baseline (`fixed` + `tfidf`) on `sample_questions.json` | 10 | 26.2 | 10.0 | 10.0 | 46.2 |
| **Final (`section` + `hybrid`) on `sample_questions.json`** | **10** | **30.0** | **10.0** | **10.0** | **50.0** |
| **Final (`section` + `hybrid`) on `eval/test_set.json`** | **30** | **30.0** | **10.0** | **10.0** | **50.0** |
