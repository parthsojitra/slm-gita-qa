"""Unit tests for BM25F lexical search, Hinglish concept folding, and hybrid GitaRetriever."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sentence_transformers

from slm_gita.retrieval.bm25 import fold_diacritics, tokenize
from slm_gita.retrieval.retriever import GitaRetriever


def test_diacritic_folding_and_hinglish_tokenization():
    assert fold_diacritics("śhrī-bhagavān Kṛṣṇa") == "shri-bhagavan Krsna"
    toks = tokenize("Kṛṣṇa ke bhakt, chanchal mann aur fal ki chinta kaise kam kare?")
    assert "krsna" in toks
    assert "mann" in toks
    assert "fal" in toks
    assert "chinta" in toks
    # Hinglish stopwords should be stripped
    assert "kaise" not in toks
    assert "aur" not in toks


def test_retriever_pins_explicit_english_and_hinglish_verse_refs(sample_verses, sample_chapters):
    retriever = GitaRetriever(sample_verses, sample_chapters)
    hits = retriever.retrieve("Explain Bhagavad Gita 2:47 in simple terms", top_k=3)
    assert len(hits) == 3
    assert hits[0].verse.verse_id == "BG 2.47"
    assert hits[0].match_reason == "explicit_citation"
    assert hits[0].score >= 0.95

    hi_hits = retriever.retrieve("Adhyay 18 Shlok 66 ka arth batao", top_k=2)
    assert hi_hits[0].verse.verse_id == "BG 18.66"
    assert hi_hits[0].match_reason == "explicit_citation"


def test_retriever_understands_hinglish_queries_and_respects_scope(sample_verses, sample_chapters):
    retriever = GitaRetriever(sample_verses, sample_chapters)

    hits_mind = retriever.retrieve("Chanchal mann ko vash aur shant kaise kare?", top_k=2)
    assert hits_mind[0].verse.verse_id == "BG 6.35"
    assert GitaRetriever.is_in_scope(hits_mind, min_score=0.15) is True

    hits_karma = retriever.retrieve("Fal ki chinta kiye bina karm kaise kare?", top_k=2)
    assert hits_karma[0].verse.verse_id == "BG 2.47"

    ood_hits = retriever.retrieve("What is the Kubernetes pod eviction threshold?", top_k=3)
    assert GitaRetriever.is_in_scope(ood_hits, min_score=0.15) is False


def test_retriever_chapter_and_speaker_filters(sample_verses, sample_chapters):
    retriever = GitaRetriever(sample_verses, sample_chapters)
    hits = retriever.retrieve("duty and surrender", top_k=4, chapter=18)
    assert all(h.verse.chapter == 18 for h in hits)
    assert hits[0].verse.verse_id == "BG 18.66"


def test_retriever_hybrid_dense_index_and_cache(
    tmp_path: Path, monkeypatch, sample_verses, sample_chapters
):
    corpus_encode_calls = 0

    class _FakeEmbedder:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
            nonlocal corpus_encode_calls
            if len(texts) > 1:
                corpus_encode_calls += 1
            vecs = []
            for t in texts:
                lower = t.lower()
                v = np.array(
                    [
                        1.0 if ("duty" in lower or "results" in lower or "2.47" in lower) else 0.1,
                        1.0 if ("mind" in lower or "restless" in lower or "6.35" in lower) else 0.1,
                        0.2,
                    ],
                    dtype="float32",
                )
                if normalize_embeddings:
                    v = v / np.linalg.norm(v)
                vecs.append(v)
            return np.vstack(vecs)

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _FakeEmbedder)

    ret1 = GitaRetriever(
        sample_verses,
        sample_chapters,
        embedding_model="mock-bge",
        index_cache_dir=tmp_path,
    )
    assert corpus_encode_calls == 1
    hits = ret1.retrieve("duty without attachment to results", top_k=2)
    assert hits[0].match_reason == "hybrid"
    assert hits[0].dense_score is not None
    assert hits[0].verse.verse_id == "BG 2.47"

    ret2 = GitaRetriever(
        sample_verses,
        sample_chapters,
        embedding_model="mock-bge",
        index_cache_dir=tmp_path,
    )
    assert corpus_encode_calls == 1
    assert ret2._dense_matrix is not None
