"""Hybrid Bhagavad Gita verse retriever with explicit citation parsing & optional dense RRF."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from slm_gita.core.config import settings
from slm_gita.core.logging import get_logger
from slm_gita.core.telemetry import get_metrics, get_tracer
from slm_gita.data.corpus import load_chapters, load_corpus, lookup_verse
from slm_gita.data.schema import GitaChapter, GitaVerse, extract_inline_citations
from slm_gita.retrieval.bm25 import BM25FIndex

logger = get_logger(__name__)

_CHAPTER_ONLY_RE = re.compile(r"\b(?:chapter|ch\.?|adhyay|adhyaya)\s*(\d{1,2})\b", re.IGNORECASE)


class RetrievedVerse(BaseModel):
    """A retrieved Bhagavad Gita verse with hybrid relevance scoring metadata."""

    verse: GitaVerse
    score: float
    bm25_score: float = 0.0
    dense_score: float | None = None
    match_reason: str = "bm25f"


class GitaRetriever:
    """Hybrid retriever combining explicit citation parsing, BM25F, and optional dense embeddings."""

    def __init__(
        self,
        verses: list[GitaVerse],
        chapters: list[GitaChapter] | None = None,
        *,
        embedding_model: str | None = None,
        embedding_weight: float = 0.45,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        index_cache_dir: str | Path = "./data/index",
    ):
        self.verses = list(verses)
        self.chapters = {ch.chapter: ch for ch in (chapters or [])}
        self.embedding_model = embedding_model
        self.embedding_weight = embedding_weight
        self.index_cache_dir = Path(index_cache_dir)

        self._verse_by_id: dict[str, int] = {v.verse_id: i for i, v in enumerate(self.verses)}
        docs = [self._verse_to_bm25_doc(v) for v in self.verses]
        self._bm25 = BM25FIndex(docs, k1=bm25_k1, b=bm25_b)

        self._embedder: Any = None
        self._dense_matrix: Any = None
        if self.embedding_model:
            self._init_dense_index()

    @classmethod
    def from_corpus_files(
        cls,
        corpus_path: str | Path | None = None,
        chapters_path: str | Path | None = None,
        *,
        embedding_model: str | None = None,
        embedding_weight: float | None = None,
    ) -> GitaRetriever:
        """Construct a retriever directly from canonical JSONL corpus files."""
        verses = load_corpus(corpus_path or settings.corpus_path)
        chapters = load_chapters(chapters_path or settings.chapters_path)
        eff_embed = embedding_model if embedding_model is not None else settings.embedding_model
        eff_weight = embedding_weight if embedding_weight is not None else settings.embedding_weight
        return cls(
            verses=verses,
            chapters=chapters,
            embedding_model=eff_embed,
            embedding_weight=eff_weight,
        )

    @staticmethod
    def _verse_to_bm25_doc(v: GitaVerse) -> dict[str, str]:
        return {
            "translation": v.translation,
            "themes": " ".join(t.replace("_", " ") for t in v.themes),
            "hindi_romanized": v.hindi_romanized or "",
            "alt_translations": " ".join(v.alt_translations.values()),
            "word_meanings": v.word_meanings or "",
            "chapter_title": f"{v.chapter_title} {v.chapter_transliterated or ''}",
            "transliteration": v.transliteration,
            "speaker": v.speaker or "",
        }

    @staticmethod
    def _verse_to_dense_text(v: GitaVerse) -> str:
        parts = [f"{v.verse_id} Chapter {v.chapter} ({v.chapter_title})"]
        if v.speaker:
            parts.append(f"Speaker: {v.speaker}")
        parts.append(v.translation)
        if v.hindi_romanized:
            parts.append(v.hindi_romanized)
        if v.themes:
            parts.append("Themes: " + ", ".join(t.replace("_", " ") for t in v.themes))
        return " | ".join(parts)

    def _corpus_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(str(self.embedding_model).encode("utf-8"))
        for v in self.verses:
            h.update(f"{v.verse_id}:{v.translation}\n".encode())
        return h.hexdigest()[:16]

    def _init_dense_index(self) -> None:
        """Load optional SentenceTransformer model and cached verse embeddings safely."""
        if not self.embedding_model or not self.verses:
            return
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model)
            cache_key = self._corpus_fingerprint()
            cache_file = self.index_cache_dir / f"embeddings_{cache_key}.npy"
            if cache_file.exists():
                matrix = np.load(cache_file)
                if matrix.shape[0] == len(self.verses):
                    self._dense_matrix = matrix
                    return

            texts = [self._verse_to_dense_text(v) for v in self.verses]
            matrix = self._embedder.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
            self._dense_matrix = np.asarray(matrix, dtype="float32")
            self.index_cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, self._dense_matrix)
        except Exception as exc:
            logger.warning(
                "Dense embedding index unavailable — continuing with BM25F retrieval",
                extra={"embedding_model": self.embedding_model, "error": str(exc)},
            )
            self._embedder = None
            self._dense_matrix = None

    def get_verse(self, verse_ref: str) -> GitaVerse | None:
        """Look up a verse by canonical reference ('BG 2.47', '2.47', '2:47')."""
        return lookup_verse(self.verses, verse_ref)

    def get_chapter(self, chapter_num: int) -> GitaChapter | None:
        return self.chapters.get(chapter_num)

    def _extract_query_verse_refs(self, query: str) -> list[str]:
        """Extract explicit verse citations like 'BG 2.47', '2.47', or 'Chapter 2 Verse 47'."""
        refs = extract_inline_citations(query)
        # Also match bare numeric verse IDs such as "What is 2.47?" or "explain 18:66"
        for m in re.finditer(r"(?<![\d.])(\d{1,2})\s*[.:]\s*(\d{1,3})(?![\d.])", query):
            ch, vs = int(m.group(1)), int(m.group(2))
            if 1 <= ch <= 18 and 1 <= vs <= 100:
                vid = f"BG {ch}.{vs}"
                if vid not in refs:
                    refs.append(vid)
        return refs

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        *,
        chapter: int | None = None,
        speaker: str | None = None,
    ) -> list[RetrievedVerse]:
        """Retrieve top-k canonical Bhagavad Gita verses grounded for ``query``."""
        start = time.perf_counter()
        tracer = get_tracer(__name__)
        otel_metrics = get_metrics()

        with tracer.start_as_current_span("slm.gita.retrieve") as span:
            span.set_attribute("slm.query.length", len(query))
            span.set_attribute("slm.retrieval.top_k", top_k)

            if not self.verses or top_k <= 0:
                return []

            explicit_ids = self._extract_query_verse_refs(query)
            chapter_mentions = [
                int(m.group(1))
                for m in _CHAPTER_ONLY_RE.finditer(query)
                if 1 <= int(m.group(1)) <= 18
            ]

            raw_bm25 = self._bm25.score_all(query)
            norm_bm25 = [BM25FIndex.normalize_score(s) for s in raw_bm25]

            dense_scores: list[float] | None = None
            if self._embedder is not None and self._dense_matrix is not None:
                import numpy as np

                q_vec = self._embedder.encode(
                    [query], normalize_embeddings=True, show_progress_bar=False
                )[0]
                sims = np.asarray(self._dense_matrix @ q_vec, dtype="float32")
                dense_scores = [max(0.0, float(x)) for x in sims]

            # Build Reciprocal Rank Fusion signals
            bm25_order = sorted(range(len(self.verses)), key=lambda i: raw_bm25[i], reverse=True)
            bm25_rrf = {idx: 1.0 / (60.0 + rank + 1) for rank, idx in enumerate(bm25_order)}

            dense_rrf: dict[int, float] = {}
            if dense_scores is not None:
                dense_order = sorted(
                    range(len(self.verses)), key=lambda i: dense_scores[i], reverse=True
                )
                dense_rrf = {idx: 1.0 / (60.0 + rank + 1) for rank, idx in enumerate(dense_order)}

            candidates: list[RetrievedVerse] = []
            for idx, verse in enumerate(self.verses):
                if chapter is not None and verse.chapter != chapter:
                    continue
                if speaker is not None and (verse.speaker or "").lower() != speaker.lower():
                    continue

                b_score = norm_bm25[idx]
                d_score = dense_scores[idx] if dense_scores is not None else None

                if verse.verse_id in explicit_ids:
                    rank_bonus = 0.05 * (len(explicit_ids) - explicit_ids.index(verse.verse_id))
                    final_score = min(1.0, 0.95 + rank_bonus)
                    reason = "explicit_citation"
                elif d_score is not None:
                    w = self.embedding_weight
                    rrf_boost = 15.0 * ((1.0 - w) * bm25_rrf[idx] + w * dense_rrf[idx])
                    final_score = min(0.94, (1.0 - w) * b_score + w * d_score + 0.15 * rrf_boost)
                    reason = "hybrid"
                else:
                    final_score = b_score
                    reason = "bm25f"

                if verse.chapter in chapter_mentions and reason != "explicit_citation":
                    # Mild boost when the user specifically asks about a chapter
                    final_score = min(0.94, final_score + 0.12)
                    if b_score == 0.0 and d_score is None:
                        reason = "chapter_topic"

                candidates.append(
                    RetrievedVerse(
                        verse=verse,
                        score=round(final_score, 4),
                        bm25_score=round(b_score, 4),
                        dense_score=round(d_score, 4) if d_score is not None else None,
                        match_reason=reason,
                    )
                )

            candidates.sort(
                key=lambda item: (
                    item.score,
                    item.bm25_score,
                    -item.verse.chapter,
                    -item.verse.verse,
                ),
                reverse=True,
            )
            results = candidates[:top_k]

            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            span.set_attribute("slm.retrieval.hits", len(results))
            span.set_attribute("slm.retrieval.top_score", results[0].score if results else 0.0)
            otel_metrics.retrieval_duration_ms.record(
                elapsed_ms, attributes={"mode": "hybrid" if dense_scores is not None else "bm25f"}
            )
            return results

    @staticmethod
    def is_in_scope(
        retrieved: list[RetrievedVerse],
        min_score: float = 0.15,
    ) -> bool:
        """Return True when top retrieved verse clears the grounding score threshold."""
        if not retrieved:
            return False
        return retrieved[0].score >= min_score

    @staticmethod
    def format_context(
        retrieved: list[RetrievedVerse],
        *,
        include_sanskrit: bool = False,
        include_word_meanings: bool = False,
        max_chars: int = 3600,
    ) -> str:
        """Format retrieved verses into a bounded, citation-labeled grounding context."""
        if not retrieved:
            return "(No Bhagavad Gita verses retrieved.)"

        blocks: list[str] = []
        total = 0
        for item in retrieved:
            block = item.verse.to_context_block(
                include_sanskrit=include_sanskrit,
                include_word_meanings=include_word_meanings,
            )
            if blocks and total + len(block) + 2 > max_chars:
                break
            blocks.append(block)
            total += len(block) + 2
        return "\n\n".join(blocks)
