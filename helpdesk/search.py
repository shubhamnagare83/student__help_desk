"""Hybrid search over NFIT document chunks (BM25 + TF-IDF + exact clause matching)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from helpdesk.ingest import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", re.IGNORECASE)
CLAUSE_QUERY_RE = re.compile(r"\b(\d+\.\d+)\b")
EXPLICIT_CLAUSE_RE = re.compile(
    r"(?:clause|clauses|section|sec\.?)\s+(\d+(?:\.\d+)?)", re.IGNORECASE
)
CIRCULAR_CODE_RE = re.compile(r"\b([A-Z]{2}-\d{2}[/-]\d{4})\b", re.IGNORECASE)
SEE_SECTION_RE = re.compile(r"\bsee\s+section\s+(\d+)\b", re.IGNORECASE)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "get", "had", "has", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "me", "my", "need", "of", "on", "or", "our", "say", "so",
    "that", "the", "their", "them", "there", "these", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "will", "with", "you",
    "your",
}


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text while keeping clause numbers (4.3) and circular codes intact."""
    raw = TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw:
        if remove_stopwords and tok in STOPWORDS:
            continue
        tokens.append(tok)
        if "-" in tok or "/" in tok:
            for part in re.split(r"[-/]", tok):
                if part and (not remove_stopwords or part not in STOPWORDS):
                    tokens.append(part)
    return tokens


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class HybridIndex:
    """Search index supporting tfidf, bm25, and hybrid retrieval."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b

        corpus_texts = [f"{c.doc_title}\n{c.section}\n{c.text}" for c in chunks]

        # Word-level TF-IDF
        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[a-zA-Z0-9]+(?:[./-][a-zA-Z0-9]+)*\b",
        )
        self.word_matrix = self.word_vectorizer.fit_transform(corpus_texts)

        # Character n-gram TF-IDF (helps with morphological variants like refund/refunded)
        self.char_vectorizer = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
        )
        self.char_matrix = self.char_vectorizer.fit_transform(corpus_texts)

        # Pure-Python BM25 structures
        self.doc_tokens = [tokenize(t) for t in corpus_texts]
        self.doc_freqs: Counter[str] = Counter()
        for toks in self.doc_tokens:
            self.doc_freqs.update(set(toks))
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avg_dl = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 1.0
        self.n_docs = len(chunks)

        # Map (target_doc_type, replaced_clause) -> list of superseding circular chunk indices
        self.replacements_by_clause: dict[tuple[str, str], list[int]] = {}
        for idx, chunk in enumerate(chunks):
            if chunk.doc_type != "circular":
                continue
            target_type = "policy" if "fee" in chunk.text.lower() and "regulations" not in chunk.text.lower() else "regulations"
            for clause_id in chunk.replaces_clauses:
                self.replacements_by_clause.setdefault((target_type, clause_id), []).append(idx)

        # Map (doc, section_num) -> chunk index and reverse "see section N" cross-links
        self.section_index: dict[tuple[str, str], int] = {}
        self.cross_links: dict[int, list[int]] = {}
        for idx, chunk in enumerate(chunks):
            sec_m = re.match(r"^(\d+)\.", chunk.section.strip())
            if sec_m:
                self.section_index[(chunk.doc, sec_m.group(1))] = idx

        for idx, chunk in enumerate(chunks):
            for ref_sec in SEE_SECTION_RE.findall(chunk.text):
                target_idx = self.section_index.get((chunk.doc, ref_sec))
                if target_idx is not None and target_idx != idx:
                    self.cross_links.setdefault(idx, []).append(target_idx)
                    self.cross_links.setdefault(target_idx, []).append(idx)

    def _bm25_scores(self, query: str) -> np.ndarray:
        q_tokens = tokenize(query)
        scores = np.zeros(self.n_docs, dtype=float)
        if not q_tokens:
            return scores

        for term in q_tokens:
            df = self.doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for idx, toks in enumerate(self.doc_tokens):
                tf = toks.count(term)
                if tf == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    @staticmethod
    def _minmax(arr: np.ndarray) -> np.ndarray:
        max_v = float(np.max(arr)) if arr.size else 0.0
        if max_v <= 0:
            return np.zeros_like(arr)
        return arr / max_v

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        expand_replacements: bool = True,
    ) -> list[SearchResult]:
        """Return top_k ranked SearchResults for query."""
        word_q = self.word_vectorizer.transform([query])
        word_sim = cosine_similarity(word_q, self.word_matrix).ravel()

        if mode == "tfidf":
            scores = word_sim
        elif mode == "bm25":
            scores = self._bm25_scores(query)
        elif mode == "hybrid":
            char_q = self.char_vectorizer.transform([query])
            char_sim = cosine_similarity(char_q, self.char_matrix).ravel()
            bm25 = self._bm25_scores(query)

            scores = (
                0.50 * self._minmax(bm25)
                + 0.35 * self._minmax(word_sim)
                + 0.15 * self._minmax(char_sim)
            )

            # Distinguish explicit clause lookups ("clause 4.3" or short bare "9.3")
            # from incidental numbers inside longer questions ("My CGPA is 8.2").
            explicit_clauses = EXPLICIT_CLAUSE_RE.findall(query)
            all_dotted = CLAUSE_QUERY_RE.findall(query)
            is_short_code_query = len(query.split()) <= 5

            strong_clauses = set(explicit_clauses)
            if is_short_code_query:
                strong_clauses.update(all_dotted)
            weak_clauses = set(all_dotted) - strong_clauses

            q_circulars = [c.upper().replace("-", "/") for c in CIRCULAR_CODE_RE.findall(query)]

            for idx, chunk in enumerate(self.chunks):
                for cl in strong_clauses:
                    if cl in chunk.replaces_clauses:
                        scores[idx] += 1.5
                    elif cl in chunk.defined_clauses:
                        scores[idx] += 1.2
                    elif cl in chunk.clauses:
                        scores[idx] += 0.5

                for cl in weak_clauses:
                    if cl in chunk.defined_clauses:
                        scores[idx] += 0.15

                norm_text = chunk.text.upper().replace("-", "/")
                for circ in q_circulars:
                    if circ in norm_text:
                        scores[idx] += 1.0

                # Slight recency preference for circulars when lexical scores are strong.
                if chunk.doc_type == "circular" and scores[idx] > 0.25:
                    scores[idx] += 0.05
        else:
            raise ValueError(f"Unknown search mode: {mode}")

        ranked_indices = np.argsort(-scores).tolist()
        selected: list[int] = []
        top_score = float(scores[ranked_indices[0]]) if ranked_indices else 0.0
        min_ratio = 0.35 if top_score >= 1.5 else 0.25

        for idx in ranked_indices:
            if len(selected) >= top_k:
                break
            if selected and (scores[idx] <= 0 or scores[idx] < min_ratio * top_score):
                break
            selected.append(idx)

        if expand_replacements and mode == "hybrid" and selected:
            top_score = float(scores[selected[0]])
            extra: list[int] = []

            # Expand superseding circulars for the top-scoring relevant chunks.
            for idx in selected[:3]:
                if scores[idx] < 0.35 * top_score:
                    continue
                chunk = self.chunks[idx]
                for cl in chunk.defined_clauses:
                    for rep_idx in self.replacements_by_clause.get((chunk.doc_type, cl), []):
                        if rep_idx not in selected and rep_idx not in extra:
                            extra.append(rep_idx)

            # Follow explicit same-document cross-links (e.g. Section 1 <-> Section 3) for top 2 hits.
            linked_boost: dict[int, float] = {}
            for idx in selected[:2]:
                if scores[idx] < 0.50 * top_score:
                    continue
                for linked_idx in self.cross_links.get(idx, []):
                    linked_boost[linked_idx] = max(linked_boost.get(linked_idx, 0.0), 0.75 * float(scores[idx]))
                    if linked_idx not in selected and linked_idx not in extra:
                        extra.append(linked_idx)

            if extra:
                # Keep top hits and append/include expansions cleanly within max budget.
                combined = list(selected)
                for e_idx in extra:
                    if e_idx not in combined:
                        combined.append(e_idx)
                selected = combined[: max(top_k + 2, len(selected))]
                selected.sort(key=lambda i: (-max(float(scores[i]), linked_boost.get(i, 0.0)), i))

            # Precedence re-rank: if a selected newer circular explicitly supersedes
            # a clause in an older selected chunk and is strongly relevant, rank it ahead.
            boosted_scores = {i: float(scores[i]) for i in selected}
            for i in selected:
                c_new = self.chunks[i]
                if c_new.doc_type != "circular" or not c_new.replaces_clauses:
                    continue
                for j in selected:
                    if i == j:
                        continue
                    c_old = self.chunks[j]
                    if c_old.doc_type == "circular" or c_new.date < c_old.date:
                        continue
                    if any(cl in c_new.replaces_clauses for cl in c_old.defined_clauses):
                        if scores[i] >= 0.65 * scores[j]:
                            boosted_scores[i] = max(boosted_scores[i], boosted_scores[j] + 0.05)
            selected.sort(key=lambda i: (-boosted_scores[i], i))

        return [SearchResult(chunk=self.chunks[idx], score=float(scores[idx])) for idx in selected]
