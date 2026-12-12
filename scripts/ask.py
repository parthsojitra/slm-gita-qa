#!/usr/bin/env python3
"""Ask a question and receive peaceful, grounded Hinglish Bhagavad Gita guidance with citations."""

import argparse
import json

from slm_gita.core.config import settings
from slm_gita.inference.engine import GitaQAEngine


def main():
    parser = argparse.ArgumentParser(description="Ask a grounded Bhagavad Gita question")
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        default="Fal ki chinta kiye bina karm kaise kare aur mann ko shanti kaise mile?",
        help="Question in Hinglish or English",
    )
    parser.add_argument("--top_k", "-k", type=int, default=4, help="Verses to retrieve")
    parser.add_argument("--chapter", type=int, default=None, help="Optional chapter filter")
    parser.add_argument("--speaker", type=str, default=None, help="Optional speaker filter")
    parser.add_argument(
        "--language",
        "-l",
        type=str,
        default=settings.response_language,
        help="Response language: hinglish | english | auto",
    )
    parser.add_argument("--model_id", type=str, default=settings.model_id, help="Model ID")
    parser.add_argument("--adapter_path", type=str, default=None, help="CPT LoRA adapter directory")
    parser.add_argument(
        "--corpus_path", type=str, default=settings.corpus_path, help="Canonical verses JSONL"
    )
    parser.add_argument(
        "--use_4bit",
        action=argparse.BooleanOptionalAction,
        default=settings.inference_use_4bit,
        help="Load inference base model in 4-bit NF4 quantization",
    )
    parser.add_argument(
        "--no_model",
        action="store_true",
        help="Run retrieval + peaceful extractive fallback without loading SLM weights",
    )
    args = parser.parse_args()

    print(f"\nQuestion:\n  {args.question}\n")
    engine = GitaQAEngine(
        model_id_or_path=args.model_id,
        adapter_path=args.adapter_path,
        corpus_path=args.corpus_path,
        top_k=args.top_k,
        response_language=args.language,
        use_4bit=args.use_4bit,
        load_model_weights=not args.no_model,
    )
    result = engine.ask(
        args.question,
        top_k=args.top_k,
        chapter=args.chapter,
        speaker=args.speaker,
        language=args.language,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
