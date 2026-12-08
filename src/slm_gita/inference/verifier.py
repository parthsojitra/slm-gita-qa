"""Deterministic post-generation grounding and citation verification."""

from __future__ import annotations

import re

from slm_gita.data.schema import (
    Citation,
    GitaVerse,
    GroundedAnswer,
    GroundingVerification,
    extract_inline_citations,
)
from slm_gita.retrieval.bm25 import fold_diacritics


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold_diacritics(text).lower())


def compute_quote_overlap(quote: str, verse: GitaVerse) -> float:
    """Measure lexical grounding of ``quote`` against a canonical retrieved verse."""
    clean_quote = re.sub(r"\s+", " ", quote).strip()
    if not clean_quote:
        return 1.0

    haystack_parts = [
        verse.translation,
        verse.hindi_romanized or "",
        verse.hindi_translation or "",
        *verse.alt_translations.values(),
        verse.transliteration,
        verse.word_meanings or "",
    ]
    haystack_norm = fold_diacritics(" ".join(haystack_parts)).lower()
    quote_norm = fold_diacritics(clean_quote).lower()
    if quote_norm in haystack_norm:
        return 1.0

    q_words = _norm_words(clean_quote)
    if not q_words:
        return 0.0
    v_words = set(_norm_words(haystack_norm))
    hits = sum(1 for w in q_words if w in v_words)
    return round(hits / len(q_words), 4)


def verify_grounding(
    answer: GroundedAnswer,
    retrieved_verses: list[GitaVerse],
    *,
    min_quote_overlap: float = 0.25,
    strip_hallucinated: bool = True,
) -> tuple[GroundedAnswer, GroundingVerification]:
    """Verify inline and structured citations strictly against retrieved verses.

    - Flags any citation not present in ``retrieved_verses`` as hallucinated.
    - Optionally strips hallucinated citations from ``GroundedAnswer.citations`` and
      promotes valid inline citations into structured ``Citation`` objects.
    - Scores quote overlap against the retrieved canonical translation/text.
    """
    retrieved_map: dict[str, GitaVerse] = {v.verse_id: v for v in retrieved_verses}

    inline_cits = extract_inline_citations(answer.answer) if answer.grounded else []
    structured_cits = [c.verse_id for c in answer.citations]

    all_cited: list[str] = []
    for vid in [*inline_cits, *structured_cits]:
        if vid not in all_cited:
            all_cited.append(vid)

    valid_cits = [vid for vid in all_cited if vid in retrieved_map]
    hallucinated_cits = [vid for vid in all_cited if vid not in retrieved_map]
    unlisted_inline = [
        vid for vid in inline_cits if vid in retrieved_map and vid not in structured_cits
    ]

    warnings: list[str] = []
    if hallucinated_cits:
        warnings.append(
            f"Cited verse(s) not found in retrieved context: {', '.join(hallucinated_cits)}"
        )

    repaired = answer.model_copy(deep=True)
    if strip_hallucinated:
        repaired.citations = [c for c in repaired.citations if c.verse_id in retrieved_map]
        existing_ids = {c.verse_id for c in repaired.citations}
        for vid in unlisted_inline:
            if vid not in existing_ids:
                verse_obj = retrieved_map[vid]
                repaired.citations.append(
                    Citation(
                        verse_id=vid,
                        quote=verse_obj.translation[:180].strip(),
                        relevance="Matched inline citation from retrieved passage.",
                    )
                )
                existing_ids.add(vid)

    quote_scores: dict[str, float] = {}
    for cit in repaired.citations:
        verse_obj = retrieved_map.get(cit.verse_id)
        if verse_obj is None:
            continue
        overlap = compute_quote_overlap(cit.quote, verse_obj)
        quote_scores[cit.verse_id] = overlap
        if cit.quote and overlap < min_quote_overlap:
            warnings.append(
                f"Low quote overlap ({overlap:.2f}) for {cit.verse_id} against retrieved verse text."
            )

    if repaired.grounded and not valid_cits:
        warnings.append("Grounded answer lacks any valid citation from retrieved passages.")

    total_cited = len(all_cited)
    if total_cited > 0:
        citation_precision = round(len(valid_cits) / total_cited, 4)
    else:
        citation_precision = 1.0 if not repaired.grounded else 0.0

    if quote_scores:
        avg_quote_overlap = sum(quote_scores.values()) / len(quote_scores)
    elif not repaired.grounded and not hallucinated_cits:
        avg_quote_overlap = 1.0
    else:
        avg_quote_overlap = 0.0

    grounding_score = round(0.65 * citation_precision + 0.35 * avg_quote_overlap, 4)

    quotes_ok = all(score >= min_quote_overlap for score in quote_scores.values())
    is_verified = (
        len(hallucinated_cits) == 0 and quotes_ok and (not repaired.grounded or len(valid_cits) > 0)
    )

    verification = GroundingVerification(
        is_verified=is_verified,
        inline_citations=inline_cits,
        structured_citations=structured_cits,
        valid_citations=valid_cits,
        hallucinated_citations=hallucinated_cits,
        unlisted_inline_citations=unlisted_inline,
        quote_overlap_scores=quote_scores,
        citation_precision=citation_precision,
        grounding_score=grounding_score,
        warnings=warnings,
    )
    return repaired, verification
