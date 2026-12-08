#!/usr/bin/env python3
"""Script to ingest and normalize the bilingual canonical Bhagavad Gita verse corpus."""

import argparse

from slm_gita.core.config import load_yaml_config
from slm_gita.data.corpus import (
    DEFAULT_HINDI_AUTHOR,
    DEFAULT_HINDI_FALLBACKS,
    DEFAULT_PRIMARY_AUTHOR,
    DEFAULT_RAW_BASE_URL,
    DEFAULT_SECONDARY_AUTHORS,
    ingest_corpus,
)


def main():
    parser = argparse.ArgumentParser(description="Ingest canonical Bhagavad Gita corpus")
    parser.add_argument(
        "--config", type=str, default=None, help="Optional YAML config (config/corpus_config.yaml)"
    )
    parser.add_argument("--raw_dir", type=str, default="./data/raw", help="Raw JSON directory")
    parser.add_argument(
        "--input_path",
        type=str,
        default=None,
        help="Optional custom verse file (.jsonl/.json/.csv)",
    )
    parser.add_argument(
        "--verses_path",
        type=str,
        default="./data/corpus/gita_verses.jsonl",
        help="Output canonical verses JSONL",
    )
    parser.add_argument(
        "--chapters_path",
        type=str,
        default="./data/corpus/gita_chapters.jsonl",
        help="Output chapter metadata JSONL",
    )
    parser.add_argument(
        "--primary_author",
        type=str,
        default=DEFAULT_PRIMARY_AUTHOR,
        help="Primary English translation author",
    )
    parser.add_argument(
        "--hindi_author",
        type=str,
        default=DEFAULT_HINDI_AUTHOR,
        help="Primary Hindi translation author",
    )
    parser.add_argument(
        "--no_download",
        action="store_true",
        help="Fail instead of downloading raw JSON if missing",
    )
    args = parser.parse_args()

    base_url = DEFAULT_RAW_BASE_URL
    secondary = list(DEFAULT_SECONDARY_AUTHORS)
    hindi_fallbacks = list(DEFAULT_HINDI_FALLBACKS)
    if args.config:
        cfg = load_yaml_config(args.config)
        src = cfg.get("source", {})
        out = cfg.get("output", {})
        args.raw_dir = str(src.get("raw_dir", args.raw_dir))
        base_url = str(src.get("base_url", base_url))
        args.primary_author = str(src.get("primary_author", args.primary_author))
        secondary = list(src.get("secondary_authors", secondary))
        args.hindi_author = str(src.get("hindi_author", args.hindi_author))
        hindi_fallbacks = list(src.get("hindi_fallbacks", hindi_fallbacks))
        args.verses_path = str(out.get("verses_path", args.verses_path))
        args.chapters_path = str(out.get("chapters_path", args.chapters_path))

    v_path, c_path, count = ingest_corpus(
        verses_path=args.verses_path,
        chapters_path=args.chapters_path,
        raw_dir=args.raw_dir,
        input_path=args.input_path,
        download_if_missing=not args.no_download,
        primary_author=args.primary_author,
        secondary_authors=secondary,
        hindi_author=args.hindi_author,
        hindi_fallbacks=hindi_fallbacks,
        base_url=base_url,
    )
    print(f"Successfully ingested {count} bilingual Bhagavad Gita verses -> {v_path}")
    if c_path:
        print(f"Saved chapter metadata -> {c_path}")


if __name__ == "__main__":
    main()
