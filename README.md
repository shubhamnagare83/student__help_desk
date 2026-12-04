<div align="center">

# 🎓 NFIT Campus Student Help Desk

**Document-grounded, circular-aware AI Help Desk for Northfield Institute of Technology — works online with Gemini & 100% offline with Ollama**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Google Gemini](https://img.shields.io/badge/Gemini-Online%20Provider-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Ollama Local](https://img.shields.io/badge/Ollama-Offline%20Provider-111111?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Sample Score](https://img.shields.io/badge/Sample%20Score-50.0%20%2F%2050.0-2EA44F?style=for-the-badge)](eval/experiments.md)
[![30-Q Test Score](https://img.shields.io/badge/30--Q%20Test%20Score-50.0%20%2F%2050.0-2EA44F?style=for-the-badge)](eval/test_set.json)
[![Retrieval Recall](https://img.shields.io/badge/Recall%405-100%25-0E8A16?style=for-the-badge)](eval/experiments.md)

[Quickstart](#-quickstart) • [Architecture](#-architecture) • [Offline Mode (Ollama)](#-offline-mode-with-ollama) • [Demo Commands](#-live-terminal-demo) • [Benchmarks](#-measured-benchmarks) • [Project Tree](#-project-structure)

</div>

---

## ✨ What This Project Solves

University rules live across multi-page academic regulations, fee/refund tables, and newer circulars that silently override older clauses. A naive RAG pipeline splits tables, misses bare clause lookups like `"9.3"`, or quotes outdated rules—and fails completely without internet.

**NFIT Campus Student Help Desk** answers student questions strictly from the local PDF pack through one function `ask(question)` with **zero hardcoded answers** and **automatic online/offline failover**:

```json
{
  "answer": "If you withdraw from the institute in the third week of classes, you are eligible for a tuition fee refund of 50%. Since the tuition fee is Rs 1,25,000 per semester, the exact calculated refund amount is Rs 62,500.",
  "sources": [{"doc": "nfit_fee_and_refund_policy_2026-27.pdf", "page": 1}],
  "dont_know": false
}
```

---

## 🧠 Architecture

```mermaid
flowchart LR
    PDF["📄 Official PDFs<br/>(Regulations, Fee Policy, Circulars)"] --> ING["🔍 Ingestion<br/>helpdesk/ingest.py<br/>• pdfplumber table extraction<br/>• Dates, clauses & replaces metadata"]
    ING --> IDX["⚡ Hybrid Index<br/>helpdesk/search.py<br/>• BM25 + Word/Char TF-IDF<br/>• Exact clause & circular boost<br/>• Cross-links & precedence re-rank"]
    Q["💬 Student Question"] --> IDX
    IDX --> CTX["📌 Ranked Excerpts<br/>+ Dynamic [SUPERSEDED] tags"]
    CTX --> ROUTER{"🌐 Provider Router<br/>(LLM_PROVIDER=auto)"}
    ROUTER -->|Online + Key| GEM["🤖 Gemini API<br/>(Structured JSON)"]
    ROUTER -->|Offline / Fallback| OLL["🦙 Local Ollama (llama3.2)<br/>• Temperature 0.0 + JSON Schema<br/>• AST math & refusal verification"]
    GEM --> OUT["✅ JSON Contract<br/>answer · sources · dont_know"]
    OLL --> OUT
```

---

## 🛠️ Key Engineering Highlights

| Challenge | How This System Handles It | Module |
|---|---|---|
| **Tables split mid-row** | Detects table bounding boxes via `pdfplumber.find_tables()` and formats each table intact as Markdown in exact vertical reading order. | [`helpdesk/ingest.py`](helpdesk/ingest.py) |
| **Newer circulars override older rules** | Parses document issue/approval dates and `"replaces clause ..."` metadata; marks stale lines `[SUPERSEDED ...]` and promotes superseding circulars. | [`helpdesk/ingest.py`](helpdesk/ingest.py), [`helpdesk/pipeline.py`](helpdesk/pipeline.py) |
| **Bare clause codes (`"9.3"`) vs. prose numbers (`"CGPA 8.2"`)** | Boosts explicit `"clause X.Y"` or short code queries while preventing incidental decimals in sentences from hijacking retrieval. | [`helpdesk/search.py`](helpdesk/search.py) |
| **Multi-section fee math** | Follows `"see section N"` cross-links within the same document so refund percentages (Section 3) always arrive alongside semester tuition fees (Section 1). | [`helpdesk/search.py`](helpdesk/search.py) |
| **Zero-hallucination offline support** | Uses deterministic `temperature=0.0` JSON-schema decoding with Ollama (`llama3.2:latest`), `[Excerpt N]` ID citation mapping, safe Python AST math verification, and a focused refusal check. | [`helpdesk/pipeline.py`](helpdesk/pipeline.py) |
| **Seamless online ↔ offline failover** | `LLM_PROVIDER=auto` tries Gemini first (when `GEMINI_API_KEY` is set) and automatically fails over to local Ollama when offline or on transient `503`/`429` errors. | [`helpdesk/pipeline.py`](helpdesk/pipeline.py) |

---

## ⚡ Quickstart

### 1. Enter the repository & activate `.venv`
```powershell
cd c:\Users\lenovo\Downloads\campus_capstone_pack\student__help_desk
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
> **macOS / Linux:** `source .venv/bin/activate`

### 2. Configure `.env`
```powershell
copy .env.example .env
```
Edit `.env`:
```env
LLM_PROVIDER=auto
GEMINI_API_KEY=your_real_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:latest
```

### 3. Place the data pack
Unzip `campus_capstone_pack.zip` into `data/` so `data/documents/`, `data/questions/sample_questions.json`, and `data/score.py` exist locally (`data/` is gitignored).

---

## 🦙 Offline Mode with Ollama

Run 100% locally without internet or API credits:

1. Ensure [Ollama](https://ollama.com/) is running and pull the model once:
   ```powershell
   ollama pull llama3.2:latest
   ```
2. Run any command with `--provider ollama` (or set `LLM_PROVIDER=ollama` in `.env`, or leave `LLM_PROVIDER=auto` which automatically switches to Ollama when offline):
   ```powershell
   python ask.py --provider ollama "What minimum attendance do I need to write the exam?"
   python run_questions.py data/questions/sample_questions.json results.json --provider ollama
   python data/score.py data/questions/sample_questions.json results.json
   ```

---

## 💻 Live Terminal Demo

Ask individual questions:
```powershell
python ask.py "What minimum attendance do I need to write the exam?"
python ask.py "If I withdraw in the third week of classes, how much tuition fee do I get back?"
python ask.py "9.3"
python ask.py "Will I get attendance condonation if I apply?"
python ask.py --json "What is the phone number of the Dean (Academics)?"
```

Sample output:
```text
$ python ask.py "9.3"
Answer: For a second offence of malpractice in examinations, the examinations of all the courses of that semester are cancelled.
Sources: nfit_academic_regulations_r2024.pdf (page 3)
Dont know: False
```

Run batch scoring & evaluation:
```powershell
python run_questions.py data/questions/sample_questions.json results.json
python data/score.py data/questions/sample_questions.json results.json

# Retrieval ablation (offline, instant):
python eval/evaluate.py --retrieval-only

# Full evaluation (default auto, or --provider gemini / --provider ollama):
python eval/evaluate.py
python eval/evaluate.py --provider ollama
```

---

## 📊 Measured Benchmarks

### End-to-End `score.py` Results

| Provider & Dataset | Questions | Correct (30) | Sources (10) | Decline (10) | Total (50) |
|---|---:|---:|---:|---:|---:|
| Baseline (`fixed` + `tfidf`) — Gemini (`sample_questions.json`) | 10 | 26.2 | 10.0 | 10.0 | `46.2` |
| **Gemini (`gemini-3.5-flash-lite`) — `sample_questions.json`** | **10** | **30.0** | **10.0** | **10.0** | **`50.0`** |
| **Gemini (`gemini-3.5-flash-lite`) — `eval/test_set.json`** | **30** | **30.0** | **10.0** | **10.0** | **`50.0`** |
| **`auto` (Gemini + Ollama failover) — `sample_questions.json`** | **10** | **30.0** | **10.0** | **10.0** | **`50.0`** |
| **Ollama offline (`llama3.2:latest`) — `sample_questions.json`** | **10** | **30.0** | **10.0** | **10.0** | **`50.0`** |
| **Ollama offline (`llama3.2:latest`) — `eval/test_set.json`** | **30** | **26.5** | **9.2** | **10.0** | **`45.8`** |

### Retrieval Ablation (All 34 Answerable Questions: `sample_questions.json` + `eval/test_set.json`)

| Configuration | Chunks | Recall@5 | Hit@1 | Circular@1 | Kept? |
|---|---:|---:|---:|---:|---|
| Baseline (`fixed` 450-char chunks + `tfidf`) | 37 | 100.0% | 85.3% | 40.0% | Baseline |
| Clause & Table-Aware `section` chunks + `tfidf` | 27 | 100.0% | 88.2% | 60.0% | Intermediate |
| Clause & Table-Aware `section` chunks + `bm25` | 27 | 100.0% | 88.2% | 40.0% | Combined |
| **Final (`section` chunks + `hybrid`)** | **27** | **100.0%** | **94.1%** | **80.0%** | **✅ Final** |

See [`eval/experiments.md`](eval/experiments.md) for the full breakdown.

---

## 📁 Project Structure

```text
student__help_desk/
├── .env.example              # Provider, Gemini, and Ollama config template
├── .gitignore                # Excludes .env, .venv/, data/, __pycache__/, *results*.json
├── README.md                 # Project overview, architecture, offline setup, and scores
├── requirements.txt          # Pinned Python dependencies
├── ask.py                    # Single-question CLI (--json, --provider)
├── run_questions.py          # Batch runner (--provider)
├── helpdesk/
│   ├── __init__.py           # Package export for ask()
│   ├── ingest.py             # PDF parsing, date/clause extraction, intact Markdown tables
│   ├── search.py             # BM25 + TF-IDF + exact clause + cross-link + precedence search
│   └── pipeline.py           # ask(question) with Gemini + offline Ollama & AST verification
├── eval/
│   ├── test_set.json         # 30 custom evaluation questions (26 document + 4 decline)
│   ├── evaluate.py           # Retrieval ablation & live score.py runner (--provider)
│   └── experiments.md        # Before-and-after experiment log (Gemini + Ollama)
└── data/                     # Local-only unzipped campus_capstone_pack (never committed)
```

---

<div align="center">

Built with zero hardcoded answers — all rules, fees, dates, and tables are extracted directly from the PDF pack at runtime.

</div>
