"""PDF ingestion and clause/table-aware chunking for NFIT documents."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pdfplumber

DEFAULT_DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"

BOILERPLATE_PATTERNS = (
    re.compile(r"^Northfield Institute of Technology is a fictional institute", re.IGNORECASE),
    re.compile(r"^(?:Academic Regulations R2024|Fee and Refund Policy [\d-]+|Circular [A-Z0-9/-]+)\s*-\s*page\s+\d+$", re.IGNORECASE),
)

DATE_PATTERNS = (
    re.compile(
        r"(?:Date:\s*|Issued\s+on\s+|Approved\s+by\s+[^.\n]*?\s+on\s+)(\d{1,2}\s+[A-Za-z]+\s+\d{4})",
        re.IGNORECASE,
    ),
)

CLAUSE_RE = re.compile(r"\b(\d+\.\d+)\b")
DEFINED_CLAUSE_RE = re.compile(r"(?:^|\n)\s*(\d+\.\d+)\b")
SECTION_HEADING_RE = re.compile(r"^(\d+)\.\s+([A-Z].+)$")
REPLACES_PHRASE_RE = re.compile(
    r"replaces\s+(?:the\s+first\s+sentence\s+of\s+)?clauses?\s+([0-9]+(?:\.[0-9]+)?(?:\s*(?:,|and)\s*[0-9]+(?:\.[0-9]+)?)*)",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    """A retrievable unit of text anchored to a source document, page, and date."""

    chunk_id: str
    doc: str
    page: int
    date: str
    doc_type: str
    doc_title: str
    section: str
    text: str
    clauses: list[str] = field(default_factory=list)
    defined_clauses: list[str] = field(default_factory=list)
    replaces_clauses: list[str] = field(default_factory=list)


def _clean_cell(cell: str | None) -> str:
    if not cell:
        return ""
    return re.sub(r"\s+", " ", cell).strip()


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    cleaned = [[_clean_cell(c) for c in row] for row in rows if any(_clean_cell(c) for c in row)]
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    normalized = [r + [""] * (width - len(r)) for r in cleaned]
    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join("---" for _ in range(width)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in normalized[1:]]
    return "\n".join([header, separator, *body])


def _is_boilerplate(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    return any(pat.search(stripped) for pat in BOILERPLATE_PATTERNS)


def _extract_page_blocks(page: pdfplumber.page.Page) -> list[tuple[float, str, str]]:
    """Extract ordered (top_y, kind, content) blocks from a PDF page, keeping tables whole."""
    tables = page.find_tables()
    table_bboxes = [t.bbox for t in tables]
    blocks: list[tuple[float, str, str]] = []

    for table in tables:
        md = _table_to_markdown(table.extract())
        if md:
            blocks.append((table.bbox[1], "table", md))

    def _outside_tables(obj: dict) -> bool:
        x0 = obj.get("x0", 0)
        x1 = obj.get("x1", 0)
        top = obj.get("top", 0)
        bottom = obj.get("bottom", 0)
        cx = (x0 + x1) / 2
        cy = (top + bottom) / 2
        for bx0, btop, bx1, bbottom in table_bboxes:
            if bx0 - 1 <= cx <= bx1 + 1 and btop - 1 <= cy <= bbottom + 1:
                return False
        return True

    filtered_page = page.filter(_outside_tables) if table_bboxes else page
    words = filtered_page.extract_words(keep_blank_chars=False, use_text_flow=True)

    # Group words into visual lines by vertical coordinate.
    lines: list[tuple[float, list[str]]] = []
    for word in words:
        w_top = float(word["top"])
        w_text = word["text"]
        if lines and abs(w_top - lines[-1][0]) <= 3.5:
            lines[-1][1].append(w_text)
        else:
            lines.append((w_top, [w_text]))

    for line_top, line_words in lines:
        text = " ".join(line_words).strip()
        if not _is_boilerplate(text):
            blocks.append((line_top, "text", text))

    blocks.sort(key=lambda b: b[0])
    return blocks


def _merge_wrapped_lines(blocks: list[tuple[float, str, str]]) -> list[tuple[str, str]]:
    """Join soft-wrapped lines into logical lines/paragraphs while preserving tables and list items."""
    merged: list[tuple[str, str]] = []
    item_start_re = re.compile(r"^(?:\d+\.\d+|\d+\.)\s+")

    for _, kind, content in blocks:
        if kind == "table":
            merged.append(("table", content))
            continue

        if (
            merged
            and merged[-1][0] == "text"
            and not item_start_re.match(content)
            and not SECTION_HEADING_RE.match(content)
            and not content.startswith(("Subject:", "To:", "Date:", "Approved ", "Issued ", "Clauses "))
            and not merged[-1][1].endswith((".", ":", ";"))
            and len(merged[-1][1]) > 35
        ):
            merged[-1] = ("text", f"{merged[-1][1]} {content}")
        else:
            merged.append(("text", content))

    return merged


def parse_document_date(text: str) -> str:
    """Parse the document approval, issue, or circular date as ISO YYYY-MM-DD."""
    for pat in DATE_PATTERNS:
        match = pat.search(text)
        if match:
            raw_date = re.sub(r"\s+", " ", match.group(1)).strip()
            for fmt in ("%d %B %Y", "%d %b %Y"):
                try:
                    return datetime.strptime(raw_date, fmt).strftime("%Y-%m-%d")
                except ValueError:
                    continue
    return "unknown"


def detect_doc_type(filename: str, text: str) -> str:
    lower_name = filename.lower()
    lower_text = text.lower()
    if "circular" in lower_name or "circular no." in lower_text:
        return "circular"
    if "fee" in lower_name or "refund" in lower_name:
        return "policy"
    return "regulations"


def extract_doc_title(lines: Iterable[str], fallback: str) -> str:
    for line in lines:
        clean = line.strip()
        if not clean:
            continue
        if clean.upper().startswith("NORTHFIELD INSTITUTE") or clean.startswith("Office of"):
            continue
        return clean
    return fallback


def extract_clause_numbers(text: str) -> list[str]:
    seen: list[str] = []
    for m in CLAUSE_RE.finditer(text):
        val = m.group(1)
        if val not in seen:
            seen.append(val)
    return seen


def extract_defined_clauses(text: str) -> list[str]:
    seen: list[str] = []
    for m in DEFINED_CLAUSE_RE.finditer(text):
        val = m.group(1)
        if val not in seen:
            seen.append(val)
    return seen


def extract_replaced_clauses(text: str) -> list[str]:
    replaced: list[str] = []
    for match in REPLACES_PHRASE_RE.finditer(text):
        for num in CLAUSE_RE.findall(match.group(1)):
            if num not in replaced:
                replaced.append(num)
    return replaced


def _chunk_page_sections(
    doc: str,
    page_num: int,
    date: str,
    doc_type: str,
    doc_title: str,
    items: list[tuple[str, str]],
) -> list[Chunk]:
    """Group page blocks into section/item chunks while keeping every table whole."""
    chunks: list[Chunk] = []

    if doc_type == "circular":
        header_lines: list[str] = []
        numbered_items: list[tuple[str, list[str]]] = []
        trailing_lines: list[str] = []
        current_item_title = ""
        current_item_lines: list[str] = []

        for kind, content in items:
            m = re.match(r"^(\d+)\.\s+(.+)$", content)
            if kind == "text" and m and not numbered_items and not current_item_lines:
                current_item_title = f"Item {m.group(1)}"
                current_item_lines = [content]
            elif kind == "text" and m:
                numbered_items.append((current_item_title, current_item_lines))
                current_item_title = f"Item {m.group(1)}"
                current_item_lines = [content]
            elif current_item_lines:
                if kind == "text" and content.startswith(("Clauses ", "Dean ", "Controller ", "Northfield Institute")):
                    trailing_lines.append(content)
                else:
                    current_item_lines.append(content)
            else:
                header_lines.append(content)

        if current_item_lines:
            numbered_items.append((current_item_title, current_item_lines))

        header_prefix = "\n".join(header_lines).strip()
        if not numbered_items:
            full_text = "\n".join(c for _, c in items).strip()
            chunks.append(
                Chunk(
                    chunk_id=f"{doc}:p{page_num}:s0",
                    doc=doc,
                    page=page_num,
                    date=date,
                    doc_type=doc_type,
                    doc_title=doc_title,
                    section=doc_title,
                    text=full_text,
                    clauses=extract_clause_numbers(full_text),
                    replaces_clauses=extract_replaced_clauses(full_text),
                )
            )
            return chunks

        footer_note = "\n".join(trailing_lines).strip()
        for idx, (sec_label, sec_lines) in enumerate(numbered_items):
            body = "\n".join(sec_lines).strip()
            parts = [p for p in (header_prefix, body, footer_note) if p]
            chunk_text = "\n\n".join(parts)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc}:p{page_num}:c{idx}",
                    doc=doc,
                    page=page_num,
                    date=date,
                    doc_type=doc_type,
                    doc_title=doc_title,
                    section=sec_label,
                    text=chunk_text,
                    clauses=extract_clause_numbers(body),
                    replaces_clauses=extract_replaced_clauses(body),
                )
            )
        return chunks

    # Non-circular documents: group by top-level section heading ("N. Title").
    preamble: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    current_sec = ""
    current_lines: list[str] = []

    for kind, content in items:
        sec_match = SECTION_HEADING_RE.match(content) if kind == "text" else None
        if sec_match:
            if current_lines:
                sections.append((current_sec, current_lines))
            current_sec = content
            current_lines = [content]
        elif current_lines:
            current_lines.append(content)
        else:
            preamble.append(content)

    if current_lines:
        sections.append((current_sec, current_lines))

    if not sections:
        body = "\n".join(c for _, c in items).strip()
        if body:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc}:p{page_num}:s0",
                    doc=doc,
                    page=page_num,
                    date=date,
                    doc_type=doc_type,
                    doc_title=doc_title,
                    section=f"{doc_title} (cont.)",
                    text=body,
                    clauses=extract_clause_numbers(body),
                    defined_clauses=extract_defined_clauses(body),
                    replaces_clauses=extract_replaced_clauses(body),
                )
            )
        return chunks

    # If a page starts with continuation clauses from a previous page's section, keep them as a chunk.
    if preamble:
        # Check if preamble has real clauses (not just document title/header).
        preamble_text = "\n".join(preamble).strip()
        if extract_clause_numbers(preamble_text) or any(
            not line.startswith(("NORTHFIELD", "Office of", "Academic Regulations", "Fee and Refund", "Approved ", "Issued "))
            for line in preamble
        ):
            # If the preamble is only doc header lines on page 1, prepend it to the first section instead.
            if page_num == 1 and not extract_clause_numbers(preamble_text):
                sections[0] = (sections[0][0], [*preamble, *sections[0][1]])
            else:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc}:p{page_num}:cont",
                        doc=doc,
                        page=page_num,
                        date=date,
                        doc_type=doc_type,
                        doc_title=doc_title,
                        section="Continuation",
                        text=preamble_text,
                        clauses=extract_clause_numbers(preamble_text),
                        defined_clauses=extract_defined_clauses(preamble_text),
                        replaces_clauses=extract_replaced_clauses(preamble_text),
                    )
                )

    for idx, (sec_name, sec_lines) in enumerate(sections):
        sec_text = "\n".join(sec_lines).strip()
        chunks.append(
            Chunk(
                chunk_id=f"{doc}:p{page_num}:s{idx}",
                doc=doc,
                page=page_num,
                date=date,
                doc_type=doc_type,
                doc_title=doc_title,
                section=sec_name,
                text=sec_text,
                clauses=extract_clause_numbers(sec_text),
                defined_clauses=extract_defined_clauses(sec_text),
                replaces_clauses=extract_replaced_clauses(sec_text),
            )
        )

    return chunks


def _chunk_page_fixed(
    doc: str,
    page_num: int,
    date: str,
    doc_type: str,
    doc_title: str,
    items: list[tuple[str, str]],
    chunk_size: int = 450,
    overlap: int = 80,
) -> list[Chunk]:
    """Fixed-size character chunking baseline (for ablation comparison)."""
    full_text = "\n".join(c for _, c in items).strip()
    if not full_text:
        return []

    chunks: list[Chunk] = []
    start = 0
    idx = 0
    step = max(1, chunk_size - overlap)
    while start < len(full_text):
        piece = full_text[start : start + chunk_size].strip()
        if piece:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc}:p{page_num}:f{idx}",
                    doc=doc,
                    page=page_num,
                    date=date,
                    doc_type=doc_type,
                    doc_title=doc_title,
                    section=f"Page {page_num} slice {idx}",
                    text=piece,
                    clauses=extract_clause_numbers(piece),
                    replaces_clauses=extract_replaced_clauses(piece),
                )
            )
            idx += 1
        start += step
    return chunks


def load_chunks(
    docs_dir: Path | str | None = None,
    chunk_strategy: str = "section",
    chunk_size: int = 450,
    overlap: int = 80,
) -> list[Chunk]:
    """Load and chunk every PDF in docs_dir into clean, metadata-rich Chunks."""
    directory = Path(docs_dir) if docs_dir else DEFAULT_DOCS_DIR
    pdf_paths = sorted(directory.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {directory}")

    all_chunks: list[Chunk] = []
    for pdf_path in pdf_paths:
        with pdfplumber.open(pdf_path) as pdf:
            page_blocks_list = [_merge_wrapped_lines(_extract_page_blocks(page)) for page in pdf.pages]

        first_page_text = "\n".join(c for _, c in page_blocks_list[0]) if page_blocks_list else ""
        doc_date = parse_document_date(first_page_text)
        doc_type = detect_doc_type(pdf_path.name, first_page_text)
        doc_title = extract_doc_title(
            (c for _, c in page_blocks_list[0]) if page_blocks_list else [],
            fallback=pdf_path.stem,
        )

        for page_num, items in enumerate(page_blocks_list, start=1):
            if chunk_strategy == "fixed":
                page_chunks = _chunk_page_fixed(
                    pdf_path.name,
                    page_num,
                    doc_date,
                    doc_type,
                    doc_title,
                    items,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
            elif chunk_strategy == "section":
                page_chunks = _chunk_page_sections(
                    pdf_path.name,
                    page_num,
                    doc_date,
                    doc_type,
                    doc_title,
                    items,
                )
            else:
                raise ValueError(f"Unknown chunk_strategy: {chunk_strategy}")

            all_chunks.extend(page_chunks)

    return all_chunks


if __name__ == "__main__":
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks")
    for ch in chunks:
        print(f"- {ch.chunk_id} | date={ch.date} | clauses={ch.clauses} | replaces={ch.replaces_clauses} | len={len(ch.text)}")
