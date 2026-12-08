"""Evaluation metrics for unsupervised CPT perplexity, grounded RAG, and retrieval."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from slm_gita.data.schema import GroundedAnswer, GroundingVerification, normalize_verse_id

_HINGLISH_MARKERS = frozenset(
    {
        "aap",
        "apna",
        "apne",
        "aur",
        "batao",
        "bheetar",
        "chinta",
        "dharm",
        "dhyan",
        "dukh",
        "fal",
        "hai",
        "hain",
        "har",
        "ho",
        "hum",
        "humein",
        "is",
        "ishwar",
        "jab",
        "jeevan",
        "jo",
        "ka",
        "kar",
        "kare",
        "karm",
        "karna",
        "ke",
        "ki",
        "kisi",
        "ko",
        "kyunki",
        "lekin",
        "liye",
        "mann",
        "mein",
        "na",
        "nahin",
        "par",
        "phal",
        "prem",
        "sada",
        "samajh",
        "santosh",
        "shanti",
        "shlok",
        "shloka",
        "sukoon",
        "tab",
        "toh",
        "yeh",
    }
)


def is_hinglish_text(text: str) -> bool:
    """Heuristically detect whether Latin-script response text uses Hinglish vocabulary."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    return len(words & _HINGLISH_MARKERS) >= 2


@dataclass
class CPTMetricsReport:
    """Unsupervised Continued Pre-Training language-modeling benchmark report."""

    evaluated_samples: int = 0
    total_tokens: int = 0
    mean_loss: float = 0.0
    perplexity: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluated_samples": self.evaluated_samples,
            "total_tokens": self.total_tokens,
            "mean_loss": round(self.mean_loss, 4),
            "perplexity": round(self.perplexity, 4),
        }


@dataclass
class GroundedRAGMetricsReport:
    """Reference-free grounding & Hinglish quality report for RAG + citation verification."""

    total_queries: int = 0
    grounded_count: int = 0
    abstained_count: int = 0
    verified_count: int = 0
    hallucinated_citation_count: int = 0
    hinglish_count: int = 0
    grounding_rate: float = 0.0
    verified_rate: float = 0.0
    hallucinated_citation_rate: float = 0.0
    avg_grounding_score: float = 0.0
    hinglish_response_rate: float = 0.0
    abstention_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_queries": self.total_queries,
            "grounded_count": self.grounded_count,
            "abstained_count": self.abstained_count,
            "verified_rate": round(self.verified_rate, 4),
            "grounding_rate": round(self.grounding_rate, 4),
            "hallucinated_citation_rate": round(self.hallucinated_citation_rate, 4),
            "avg_grounding_score": round(self.avg_grounding_score, 4),
            "hinglish_response_rate": round(self.hinglish_response_rate, 4),
            "abstention_rate": round(self.abstention_rate, 4),
        }


@dataclass
class RetrievalMetricsReport:
    total_queries: int = 0
    k: int = 4
    hit_rate: float = 0.0
    recall_at_k: float = 0.0
    mrr: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_queries": self.total_queries,
            "k": self.k,
            "hit_rate": round(self.hit_rate, 4),
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr": round(self.mrr, 4),
        }


def compute_cpt_metrics(
    sample_losses: list[float],
    token_counts: list[int] | None = None,
) -> CPTMetricsReport:
    """Compute token-weighted mean cross-entropy loss and perplexity for unsupervised CPT."""
    if not sample_losses:
        return CPTMetricsReport()

    if token_counts and len(token_counts) == len(sample_losses) and sum(token_counts) > 0:
        total_tokens = sum(token_counts)
        weighted_loss = sum(loss * cnt for loss, cnt in zip(sample_losses, token_counts))
        mean_loss = weighted_loss / total_tokens
    else:
        total_tokens = len(sample_losses)
        mean_loss = sum(sample_losses) / len(sample_losses)

    ppl = math.exp(min(mean_loss, 20.0))
    return CPTMetricsReport(
        evaluated_samples=len(sample_losses),
        total_tokens=total_tokens,
        mean_loss=mean_loss,
        perplexity=ppl,
    )


def compute_grounded_rag_metrics(results: list[dict[str, Any]]) -> GroundedRAGMetricsReport:
    """Aggregate grounding, citation verification, and Hinglish rate across ``ask()`` results."""
    n = len(results)
    report = GroundedRAGMetricsReport(total_queries=n)
    if n == 0:
        return report

    score_sum = 0.0
    for item in results:
        ans = GroundedAnswer(
            grounded=bool(item.get("grounded", True)),
            answer=str(item.get("answer", "")),
            citations=item.get("citations") or [],
            themes=item.get("themes") or [],
            language=str(item.get("language") or "hinglish"),
            abstention_reason=item.get("abstention_reason"),
        )
        ver_raw = item.get("verification") or {}
        ver = GroundingVerification(**ver_raw) if isinstance(ver_raw, dict) and ver_raw else None

        if ans.grounded:
            report.grounded_count += 1
        else:
            report.abstained_count += 1

        if ver is not None:
            if ver.is_verified:
                report.verified_count += 1
            if ver.hallucinated_citations:
                report.hallucinated_citation_count += 1
            score_sum += ver.grounding_score
        elif not ans.grounded or ans.citations:
            report.verified_count += 1
            score_sum += 1.0

        if is_hinglish_text(ans.answer):
            report.hinglish_count += 1

    report.grounding_rate = report.grounded_count / n
    report.verified_rate = report.verified_count / n
    report.hallucinated_citation_rate = report.hallucinated_citation_count / n
    report.avg_grounding_score = score_sum / n
    report.hinglish_response_rate = report.hinglish_count / n
    report.abstention_rate = report.abstained_count / n
    return report


def compute_retrieval_metrics(
    retrieved_lists: list[list[str]],
    expected_verse_ids: list[set[str]],
    *,
    k: int = 4,
) -> RetrievalMetricsReport:
    """Evaluate retrieval quality (Hit@k, Recall@k, MRR) over expected cited verses."""
    pairs = [
        (ret[:k], {normalize_verse_id(v) for v in exp})
        for ret, exp in zip(retrieved_lists, expected_verse_ids)
        if exp
    ]
    report = RetrievalMetricsReport(total_queries=len(pairs), k=k)
    if not pairs:
        return report

    hits = 0
    recall_sum = 0.0
    mrr_sum = 0.0
    for ret_ids, exp_ids in pairs:
        norm_ret = [normalize_verse_id(v) for v in ret_ids]
        matched = set(norm_ret) & exp_ids
        if matched:
            hits += 1
        recall_sum += len(matched) / len(exp_ids)
        for rank, vid in enumerate(norm_ret, start=1):
            if vid in exp_ids:
                mrr_sum += 1.0 / rank
                break

    report.hit_rate = hits / len(pairs)
    report.recall_at_k = recall_sum / len(pairs)
    report.mrr = mrr_sum / len(pairs)
    return report
