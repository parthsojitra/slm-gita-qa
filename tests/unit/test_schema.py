"""Unit tests for verse citation normalization and GroundedAnswer JSON parsing."""

from __future__ import annotations

import pytest

from slm_gita.data.schema import (
    GroundedAnswer,
    extract_inline_citations,
    normalize_verse_id,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("BG 2.47", "BG 2.47"),
        ("bg 2:47", "BG 2.47"),
        ("2.47", "BG 2.47"),
        ("02:047", "BG 2.47"),
        ("Chapter 18, Verse 66", "BG 18.66"),
        ("ch 6 v 35", "BG 6.35"),
    ],
)
def test_normalize_verse_id(raw: str, expected: str):
    assert normalize_verse_id(raw) == expected


def test_normalize_verse_id_rejects_invalid_chapter():
    with pytest.raises(ValueError):
        normalize_verse_id("BG 19.1")
    with pytest.raises(ValueError):
        normalize_verse_id("not a verse")


def test_extract_inline_citations():
    text = (
        "Krishna explains selfless duty in [BG 2.47] and equanimity in BG 2:48. "
        "See also Chapter 3, Verse 8 and [BG 2.47] again."
    )
    assert extract_inline_citations(text) == ["BG 2.47", "BG 2.48", "BG 3.8"]


def test_grounded_answer_from_raw_text_strips_think_and_fences():
    raw = (
        "<think>\nLet me analyze the passages...\n</think>\n"
        "```json\n"
        '{"grounded": true, "answer": "Perform duty without attachment [BG 2.47].", '
        '"citations": [{"verse_id": "2:47", "quote": "Your right is only to work"}], '
        '"themes": ["karma yoga"]}'
        "\n```"
    )
    ans = GroundedAnswer.from_raw_text(raw)
    assert ans.grounded is True
    assert ans.citations[0].verse_id == "BG 2.47"
    assert ans.themes == ["karma_yoga"]


def test_grounded_answer_deduplicates_citations():
    ans = GroundedAnswer(
        grounded=True,
        answer="See [BG 2.47].",
        citations=[
            {"verse_id": "BG 2.47", "quote": "First"},
            {"verse_id": "2:47", "quote": "Duplicate"},
        ],
    )
    assert len(ans.citations) == 1
    assert ans.citations[0].quote == "First"
