"""Unit tests for unsupervised CPT corpus generation and external text blending."""

from __future__ import annotations

from pathlib import Path

from slm_gita.data.dataset import (
    blend_cpt_splits,
    load_raw_cpt_documents,
    normalize_text_for_dedup,
)
from slm_gita.data.generator import GitaCPTCorpusGenerator


def test_cpt_generator_produces_unsupervised_text_splits_without_overlap(
    sample_verses, sample_chapters
):
    gen = GitaCPTCorpusGenerator(sample_verses, sample_chapters, seed=42, window_size=2)
    splits = gen.generate_dataset(val_split=0.15, test_split=0.15, holdout_eval_verses=True)

    assert len(splits["train"]) > 0
    assert len(splits["validation"]) > 0
    assert len(splits["test"]) > 0

    for split_name in ("train", "validation", "test"):
        for rec in splits[split_name]:
            # Pure unsupervised CPT: text field present, no supervised chat messages
            assert "text" in rec and len(rec["text"]) > 20
            assert "messages" not in rec

    train_texts = {normalize_text_for_dedup(r["text"]) for r in splits["train"]}
    val_texts = {normalize_text_for_dedup(r["text"]) for r in splits["validation"]}
    test_texts = {normalize_text_for_dedup(r["text"]) for r in splits["test"]}
    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)

    doc_types = {r["doc_type"] for r in splits["train"]}
    assert "verse_bilingual" in doc_types
    assert "hinglish_contemplation" in doc_types


def test_load_and_blend_external_plain_text_cpt_corpus(
    tmp_path: Path, sample_verses, sample_chapters
):
    import json

    notes = tmp_path / "spiritual_notes.txt"
    notes.write_text(
        "\n\n".join(
            [
                f"Hinglish spiritual reflection {i}: Mann ki shanti aur karm yog se jeevan mein santosh aata hai."
                for i in range(6)
            ]
        ),
        encoding="utf-8",
    )

    txt_docs = load_raw_cpt_documents(notes)
    assert len(txt_docs) >= 1
    assert all(d["doc_type"] == "external_text" for d in txt_docs)

    jsonl_notes = tmp_path / "spiritual_notes.jsonl"
    jsonl_notes.write_text(
        "\n".join(
            json.dumps(
                {
                    "text": f"Hinglish spiritual reflection {i}: Mann ki shanti aur karm yog se jeevan mein santosh aata hai.",
                    "language": "hinglish",
                }
            )
            for i in range(6)
        ),
        encoding="utf-8",
    )
    ext_docs = load_raw_cpt_documents(jsonl_notes)
    assert len(ext_docs) == 6

    gen = GitaCPTCorpusGenerator(sample_verses, sample_chapters, seed=7)
    base_splits = gen.generate_dataset(val_split=0.15, test_split=0.15)
    blended = blend_cpt_splits(ext_docs, base_splits, val_split=0.15, test_split=0.15, seed=7)

    total_base = sum(len(v) for v in base_splits.values())
    total_blended = sum(len(v) for v in blended.values())
    assert total_blended == total_base + 6
