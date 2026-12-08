"""Unit tests for post-generation grounding and citation verification."""

from __future__ import annotations

from slm_gita.data.schema import Citation, GroundedAnswer
from slm_gita.inference.verifier import verify_grounding


def test_verifier_passes_grounded_answer(sample_verses):
    ans = GroundedAnswer(
        grounded=True,
        answer="Perform duty without clinging to results [BG 2.47].",
        citations=[
            Citation(
                verse_id="BG 2.47",
                quote="Your right is only to work, but not to its results",
            )
        ],
    )
    repaired, report = verify_grounding(ans, sample_verses)
    assert report.is_verified is True
    assert report.hallucinated_citations == []
    assert report.citation_precision == 1.0
    assert report.grounding_score >= 0.95
    assert len(repaired.citations) == 1


def test_verifier_catches_and_strips_hallucinated_citation(sample_verses):
    ans = GroundedAnswer(
        grounded=True,
        answer="Work selflessly [BG 2.47] and also see [BG 17.28].",
        citations=[
            Citation(verse_id="BG 2.47", quote="Your right is only to work"),
            Citation(verse_id="BG 17.28", quote="Fabricated quote"),
        ],
    )
    repaired, report = verify_grounding(ans, sample_verses, strip_hallucinated=True)
    assert report.is_verified is False
    assert report.hallucinated_citations == ["BG 17.28"]
    assert report.valid_citations == ["BG 2.47"]
    assert [c.verse_id for c in repaired.citations] == ["BG 2.47"]
    assert report.citation_precision == 0.5


def test_verifier_promotes_unlisted_valid_inline_citation(sample_verses):
    ans = GroundedAnswer(
        grounded=True,
        answer="Action is superior to inaction [BG 3.8].",
        citations=[],
    )
    repaired, report = verify_grounding(ans, sample_verses, strip_hallucinated=True)
    assert report.is_verified is True
    assert report.unlisted_inline_citations == ["BG 3.8"]
    assert [c.verse_id for c in repaired.citations] == ["BG 3.8"]


def test_verifier_verifies_hinglish_quote_overlap(sample_verses):
    ans = GroundedAnswer(
        grounded=True,
        language="hinglish",
        answer="Shanti se samjhein [BG 2.47]: karm karne maatr mein tumhara adhikaar hai.",
        citations=[
            Citation(
                verse_id="BG 2.47",
                quote="karm karne maatr mein tumhara adhikaar hai, phal mein kabhi nahin.",
            )
        ],
    )
    _, report = verify_grounding(ans, sample_verses)
    assert report.is_verified is True
    assert report.quote_overlap_scores["BG 2.47"] == 1.0
