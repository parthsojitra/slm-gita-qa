"""Unit tests for bilingual Bhagavad Gita corpus ingestion, romanization, and lookup."""

from __future__ import annotations

import json
from pathlib import Path

from slm_gita.data.corpus import (
    build_corpus_from_raw,
    ingest_corpus,
    load_chapters,
    load_corpus,
    lookup_verse,
    romanize_hindi,
)


def test_romanize_hindi_produces_clean_hinglish():
    raw = "।।2.47।। कर्म करने मात्र में तुम्हारा अधिकार है, फल में कभी नहीं।"
    ro = romanize_hindi(raw)
    assert "karm" in ro.lower()
    assert "mein" in ro.lower()
    assert "phal" in ro.lower() or "fal" in ro.lower()
    assert "nahin" in ro.lower()
    assert "2.47" not in ro


def test_build_corpus_from_fixture_raw_dir(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    chapters_data = [
        {
            "chapter_number": 2,
            "name": "सांख्ययोग",
            "name_transliterated": "Sānkhya Yoga",
            "name_translation": "Sankhya Yoga",
            "name_meaning": "Transcendental Knowledge",
            "verses_count": 2,
            "chapter_summary": "Chapter 2 summary.",
        }
    ]
    verses_data = [
        {
            "id": 4,
            "chapter_number": 2,
            "verse_number": 4,
            "text": "अर्जुन उवाच कथं भीष्ममहं सङ्ख्ये",
            "transliteration": "arjuna uvācha\nkathaṁ bhīṣhmam ahaṁ saṅkhye",
            "word_meanings": "arjunaḥ uvācha—Arjuna said",
        },
        {
            "id": 47,
            "chapter_number": 2,
            "verse_number": 47,
            "text": "श्री भगवानुवाच कर्मण्येवाधिकारस्ते मा फलेषु कदाचन।",
            "transliteration": "śhrī-bhagavān uvācha\nkarmaṇy-evādhikāras te mā phaleṣhu kadāchana",
            "word_meanings": "karmaṇi—in prescribed duties; phaleṣhu—in fruits",
        },
    ]
    trans_data = [
        {
            "verse_id": 4,
            "lang": "english",
            "authorName": "Swami Sivananda",
            "description": "Arjuna said: How shall I fight against Bhishma and Drona with arrows in battle?",
        },
        {
            "verse_id": 47,
            "lang": "english",
            "authorName": "Swami Sivananda",
            "description": "Your right is only to work, but not to its results; do not let attachment to inaction arise.",
        },
        {
            "verse_id": 47,
            "lang": "english",
            "authorName": "Swami Gambirananda",
            "description": "Your right is only to act, not to the results.",
        },
        {
            "verse_id": 47,
            "lang": "hindi",
            "authorName": "Swami Tejomayananda",
            "description": "।।2.47।। कर्म करने मात्र में तुम्हारा अधिकार है, फल में कभी नहीं।",
        },
    ]

    (raw_dir / "chapters.json").write_text(json.dumps(chapters_data), encoding="utf-8")
    (raw_dir / "verse.json").write_text(json.dumps(verses_data), encoding="utf-8")
    (raw_dir / "translation.json").write_text(json.dumps(trans_data), encoding="utf-8")

    chapters, verses = build_corpus_from_raw(raw_dir)
    assert len(chapters) == 1
    assert len(verses) == 2
    assert verses[0].speaker == "Arjuna"
    assert verses[1].speaker == "Sri Krishna"
    assert verses[1].verse_id == "BG 2.47"
    assert verses[1].hindi_translator == "Swami Tejomayananda"
    assert verses[1].hindi_romanized is not None
    assert "karm" in verses[1].hindi_romanized.lower()
    assert "nishkama_karma" in verses[1].themes
    assert "Swami Gambirananda" in verses[1].alt_translations

    v_out = tmp_path / "corpus" / "verses.jsonl"
    c_out = tmp_path / "corpus" / "chapters.jsonl"
    ingest_corpus(
        verses_path=v_out,
        chapters_path=c_out,
        raw_dir=raw_dir,
        download_if_missing=False,
    )
    loaded_v = load_corpus(v_out)
    loaded_c = load_chapters(c_out)
    assert len(loaded_v) == 2
    assert len(loaded_c) == 1
    assert lookup_verse(loaded_v, "2:47") is not None
    assert lookup_verse(loaded_v, "BG 99.1") is None
