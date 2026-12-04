<div align="center">

# 🎓 NFIT Campus Student Help Desk

**Document-grounded, circular-aware AI Help Desk for Northfield Institute of Technology**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Google Gemini](https://img.shields.io/badge/Gemini-Structured%20JSON-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Score Sample](https://img.shields.io/badge/Sample%20Score-50.0%20%2F%2050.0-2EA44F?style=for-the-badge)](eval/experiments.md)
[![Score Test Set](https://img.shields.io/badge/30--Q%20Test%20Score-50.0%20%2F%2050.0-2EA44F?style=for-the-badge)](eval/test_set.json)
[![Retrieval Recall](https://img.shields.io/badge/Recall%405-100%25-0E8A16?style=for-the-badge)](eval/experiments.md)

[Quickstart](#-quickstart) • [Architecture](#-architecture) • [Why It Works](#-key-engineering-highlights) • [Demo Outputs](#-live-terminal-demo) • [Benchmarks](#-measured-benchmarks) • [Project Tree](#-project-structure)

</div>

---

## ✨ What This Project Solves

University rules live across multi-page academic regulations, fee/refund tables, and newer circulars that silently override older clauses. A naive RAG pipeline splits tables, misses bare clause lookups like `"9.3"`, or quotes outdated rules.

**NFIT Campus Student Help Desk** answers student questions strictly from the local PDF pack through a single contract `ask(question)`:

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
    IDX --> CTX["📌 Ranked Excerpts<br/>+ Dynamic precedence_note"]
    CTX --> LLM["🤖 Gemini Structured Output<br/>helpdesk/pipeline.py<br/>• Zero outside knowledge<br/>• Arithmetic & refusal guardrails"]
    LLM --> OUT["✅ JSON Contract<br/>answer · sources · dont_know"]
```

---

## 🛠️ Key Engineering Highlights

| Challenge | How This System Handles It | Module |
|---|---|---|
| **Tables split mid-row** | Detects table bounding boxes via `pdfplumber.find_tables()` and formats each table intact as Markdown in exact vertical reading order. | [`helpdesk/ingest.py`](helpdesk/ingest.py) |
| **Newer circulars override older rules** | Parses document issue/approval dates and `"replaces clause ..."` phrases automatically; boosts superseding circulars and injects `precedence_note` warnings on superseded clauses. | [`helpdesk/ingest.py`](helpdesk/ingest.py), [`helpdesk/pipeline.py`](helpdesk/pipeline.py) |
| **Bare clause codes (`"9.3"`) vs. prose numbers (`"CGPA 8.2"`)** | Gives strong boosts only to explicit `"clause X.Y"` or short code queries while preventing incidental decimals in sentences from hijacking retrieval. | [`helpdesk/search.py`](helpdesk/search.py) |
| **Multi-section fee math** | Follows `"see section N"` cross-links within the same document so refund percentages (Section 3) always arrive alongside semester tuition fees (Section 1). | [`helpdesk/search.py`](helpdesk/search.py) |
| **Hallucination & action requests** | Enforces Pydantic structured output (`HelpDeskResponse`), validates cited `(doc, page)` pairs against retrieved chunks, and sets `dont_know: true` for missing facts, predictions, or grade-change requests. | [`helpdesk/pipeline.py`](helpdesk/pipeline.py) |
| **Transient API 503/429 spikes** | Caches the index and Gemini client, and automatically falls back across configured Gemini models on transient errors. | [`helpdesk/pipeline.py`](helpdesk/pipeline.py) |

---

## ⚡ Quickstart

### 1. Clone & enter the repository
```powershell
cd c:\Users\lenovo\Downloads\campus_capstone_pack\student__help_desk
```

### 2. Create a virtual environment & install pinned dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
> **macOS / Linux:** `source .venv/bin/activate`

### 3. Configure your Gemini API key
```powershell
copy .env.example .env
```
Edit `.env` and add your key (never commit `.env`):
```env
GEMINI_API_KEY=your_real_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 4. Place the data pack
Unzip `campus_capstone_pack.zip` into `data/` so `data/documents/`, `data/questions/sample_questions.json`, and `data/score.py` are available locally (`data/` is gitignored).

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

Sample terminal output:
```text
$ python ask.py "9.3"
Answer: For a second offence of malpractice in examinations, the examinations of all the courses of that semester are cancelled.
Sources: nfit_academic_regulations_r2024.pdf (page 3)
Dont know: False
```

Run batch questions & official scorer:
```powershell
python run_questions.py data/questions/sample_questions.json results.json
python data/score.py data/questions/sample_questions.json results.json
```

Run offline retrieval ablations & full evaluation:
```powershell
python eval/evaluate.py --retrieval-only
python eval/evaluate.py
python eval/evaluate.py --ablation
```

---

## 📊 Measured Benchmarks

### End-to-End `score.py` Results (Live Gemini API — `gemini-3.5-flash-lite`)

| Evaluation Set | Questions | Correct (30) | Sources (10) | Decline (10) | Total (50) |
|---|---:|---:|---:|---:|---:|
| Baseline (`fixed` chunks + `tfidf`) on `sample_questions.json` | 10 | 26.2 | 10.0 | 10.0 | `46.2` |
| **Final (`section` chunks + `hybrid`) on `sample_questions.json`** | **10** | **30.0** | **10.0** | **10.0** | **`50.0`** |
| **Final (`section` chunks + `hybrid`) on `eval/test_set.json`** | **30** | **30.0** | **10.0** | **10.0** | **`50.0`** |

### Retrieval Ablation (All 34 Answerable Questions: `sample_questions.json` + `eval/test_set.json`)

| Configuration | Chunks | Recall@5 | Hit@1 | Circular@1 | Kept? |
|---|---:|---:|---:|---:|---|
| Baseline (`fixed` 450-char chunks + `tfidf`) | 37 | 100.0% | 85.3% | 40.0% | Baseline |
| Clause & Table-Aware `section` chunks + `tfidf` | 27 | 100.0% | 88.2% | 60.0% | Intermediate |
| Clause & Table-Aware `section` chunks + `bm25` | 27 | 100.0% | 88.2% | 40.0% | Combined |
| **Final (`section` chunks + `hybrid`)** | **27** | **100.0%** | **94.1%** | **80.0%** | **✅ Final** |

See [`eval/experiments.md`](eval/experiments.md) for the full analysis of each change.

---

## 📁 Project Structure

```text
student__help_desk/
├── .env.example              # Environment variable template (GEMINI_API_KEY, GEMINI_MODEL)
├── .gitignore                # Excludes .env, .venv/, data/, __pycache__/, results.json
├── README.md                 # Project overview, quickstart, architecture, and scores
├── requirements.txt          # Pinned Python dependencies
├── ask.py                    # Single-question terminal CLI (--json optional)
├── run_questions.py          # Batch runner: python run_questions.py <questions> <results>
├── helpdesk/
│   ├── __init__.py           # Package export for ask()
│   ├── ingest.py             # PDF parsing, date/clause extraction, intact Markdown tables
│   ├── search.py             # BM25 + TF-IDF + exact clause + cross-link + precedence search
│   └── pipeline.py           # ask(question) implementation with Gemini structured JSON
├── eval/
│   ├── test_set.json         # 30 custom evaluation questions (26 document + 4 decline)
│   ├── evaluate.py           # Offline retrieval ablation & live score.py runner
│   └── experiments.md        # Before-and-after experiment log and metrics
└── data/                     # Local-only unzipped campus_capstone_pack (never committed)
```

---

<div align="center">

Built with zero hardcoded answers — all rules, fees, dates, and tables are extracted directly from the PDF pack at runtime.

</div>
