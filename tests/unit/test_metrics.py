"""Unit tests for unsupervised CPT perplexity, grounded RAG, and retrieval metrics."""

from __future__ import annotations

import math

from slm_gita.training.metrics import (
    compute_cpt_metrics,
    compute_grounded_rag_metrics,
    compute_retrieval_metrics,
    is_hinglish_text,
)


def test_compute_cpt_metrics_token_weighted():
    report = compute_cpt_metrics([1.0, 2.0], [10, 30])
    assert report.evaluated_samples == 2
    assert report.total_tokens == 40
    assert abs(report.mean_loss - 1.75) < 1e-6
    assert abs(report.perplexity - math.exp(1.75)) < 1e-4


def test_compute_grounded_rag_metrics_and_hinglish_detection():
    results = [
        {
            "grounded": True,
            "language": "hinglish",
            "answer": "Shanti se samjhein [BG 2.47]: karm karo par phal ki chinta mat karo.",
            "citations": [{"verse_id": "BG 2.47", "quote": "karm"}],
            "verification": {
                "is_verified": True,
                "hallucinated_citations": [],
                "grounding_score": 1.0,
            },
        },
        {
            "grounded": False,
            "language": "hinglish",
            "answer": "Maaf kijiye, is vishay ka ullekh shlokon mein nahin hai.",
            "citations": [],
            "verification": {
                "is_verified": True,
                "hallucinated_citations": [],
                "grounding_score": 1.0,
            },
        },
    ]
    report = compute_grounded_rag_metrics(results)
    assert report.total_queries == 2
    assert report.grounded_count == 1
    assert report.abstained_count == 1
    assert report.verified_rate == 1.0
    assert report.hallucinated_citation_rate == 0.0
    assert report.hinglish_response_rate == 1.0
    assert is_hinglish_text("Mann ko shant kaise kare?") is True
    assert is_hinglish_text("How do I find peace?") is False


def test_compute_retrieval_metrics():
    retrieved = [
        ["BG 2.47", "BG 2.48", "BG 3.8"],
        ["BG 2.20", "BG 6.35", "BG 18.66"],
    ]
    expected = [{"BG 2.47", "BG 3.8"}, {"BG 6.35"}]

    report = compute_retrieval_metrics(retrieved, expected, k=3)
    assert report.total_queries == 2
    assert report.hit_rate == 1.0
    assert report.recall_at_k == 1.0
    assert report.mrr == 0.75
