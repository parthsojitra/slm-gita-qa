#!/usr/bin/env python3
"""Evaluate unsupervised CPT perplexity, Hinglish retrieval Recall@k, and citation grounding."""

import argparse

from slm_gita.core.config import settings, to_relative_path
from slm_gita.data.dataset import load_jsonl
from slm_gita.inference.engine import GitaQAEngine
from slm_gita.training.metrics import compute_grounded_rag_metrics, compute_retrieval_metrics

DEFAULT_PROBE_SUITE: list[tuple[str, set[str]]] = [
    ("BG 2.47 ka matlab kya hai?", {"BG 2.47"}),
    ("Fal ki chinta kiye bina karm kaise kare?", {"BG 2.47", "BG 2.48", "BG 3.8"}),
    ("Chanchal mann ko shant aur control kaise kare?", {"BG 6.35", "BG 6.26"}),
    ("Aatma amar hai aur maut se darr kyun nahin lagna chahiye?", {"BG 2.20", "BG 2.22"}),
    ("Gussa aur krodh se kaise bache?", {"BG 2.62", "BG 2.63", "BG 16.21"}),
    ("Bhakti aur sharanagati se dukh kaise door hota hai?", {"BG 18.66", "BG 9.22"}),
    ("How to find inner peace and equanimity in success and failure?", {"BG 2.48", "BG 2.71"}),
    ("How do I configure Kubernetes pod autoscaling?", set()),
]


def main():
    parser = argparse.ArgumentParser(description="Evaluate CPT perplexity & Hinglish grounded RAG")
    parser.add_argument("--test_file", type=str, default="./data/test.jsonl", help="CPT test JSONL")
    parser.add_argument(
        "--corpus_path", type=str, default=settings.corpus_path, help="Canonical verses JSONL"
    )
    parser.add_argument(
        "--chapters_path", type=str, default=settings.chapters_path, help="Chapters JSONL"
    )
    parser.add_argument("--model_id", type=str, default=settings.model_id, help="Model ID")
    parser.add_argument("--adapter_path", type=str, default=None, help="CPT LoRA adapter directory")
    parser.add_argument("--max_samples", type=int, default=100, help="Max CPT test chunks")
    parser.add_argument("--top_k", type=int, default=4, help="Top-k for retrieval evaluation")
    parser.add_argument(
        "--language", type=str, default=settings.response_language, help="hinglish | english | auto"
    )
    parser.add_argument(
        "--use_4bit",
        action=argparse.BooleanOptionalAction,
        default=settings.inference_use_4bit,
        help="Load evaluation base model in 4-bit NF4 quantization",
    )
    parser.add_argument(
        "--no_model",
        action="store_true",
        help="Skip loading SLM weights and evaluate retrieval + grounded Hinglish fallback",
    )
    args = parser.parse_args()

    rel_test = to_relative_path(args.test_file) or args.test_file
    rel_adapter = to_relative_path(args.adapter_path) if args.adapter_path else None
    print(f"Loading engine with model='{args.model_id}', adapter='{rel_adapter}'...")
    engine = GitaQAEngine(
        model_id_or_path=args.model_id,
        adapter_path=args.adapter_path,
        corpus_path=args.corpus_path,
        chapters_path=args.chapters_path,
        response_language=args.language,
        use_4bit=args.use_4bit,
        load_model_weights=not args.no_model,
    )

    if not args.no_model and engine.model is not None:
        print(f"Computing unsupervised CPT perplexity on {rel_test} (max {args.max_samples})...")
        records = load_jsonl(args.test_file)[: args.max_samples]
        texts = [rec["text"] for rec in records if isinstance(rec.get("text"), str)]
        cpt_report = engine.evaluate_cpt_perplexity(texts)
        print("\n" + "=" * 56)
        print("UNSUPERVISED CPT PERPLEXITY RESULTS")
        print("=" * 56)
        for k, v in cpt_report.to_dict().items():
            print(f"  {k:28s}: {v}")

    rag_results = [
        engine.ask(q, top_k=args.top_k, language=args.language, include_sources=False)
        for q, _ in DEFAULT_PROBE_SUITE
    ]
    rag_report = compute_grounded_rag_metrics(rag_results)
    print("\n" + "=" * 56)
    print("GROUNDED HINGLISH RAG & CITATION RESULTS")
    print("=" * 56)
    for k, v in rag_report.to_dict().items():
        print(f"  {k:28s}: {v}")

    if engine.retriever is not None:
        in_domain = [(q, exp) for q, exp in DEFAULT_PROBE_SUITE if exp]
        ret_lists = [
            [h.verse.verse_id for h in engine.retriever.retrieve(q, top_k=args.top_k)]
            for q, _ in in_domain
        ]
        ret_report = compute_retrieval_metrics(
            ret_lists, [exp for _, exp in in_domain], k=args.top_k
        )
        print("-" * 56)
        print(f"HINGLISH + ENGLISH RETRIEVER (Top-{args.top_k})")
        for k, v in ret_report.to_dict().items():
            print(f"  {k:28s}: {v}")
    print("=" * 56)


if __name__ == "__main__":
    main()
