#!/usr/bin/env python3
"""Script to build unsupervised CPT plain-text splits from canonical Bhagavad Gita data."""

import argparse
from pathlib import Path

from slm_gita.core.config import load_yaml_config
from slm_gita.data.corpus import load_chapters, load_corpus
from slm_gita.data.dataset import blend_cpt_splits, load_raw_cpt_documents, save_jsonl
from slm_gita.data.generator import GitaCPTCorpusGenerator


def main():
    parser = argparse.ArgumentParser(description="Generate unsupervised CPT Bhagavad Gita splits")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config (config/generation_config.yaml)",
    )
    parser.add_argument(
        "--corpus_path", type=str, default="./data/corpus/gita_verses.jsonl", help="Verses JSONL"
    )
    parser.add_argument(
        "--chapters_path",
        type=str,
        default="./data/corpus/gita_chapters.jsonl",
        help="Chapters JSONL",
    )
    parser.add_argument("--output_dir", "-o", type=str, default="./data", help="Output directory")
    parser.add_argument("--val_split", type=float, default=0.10, help="Validation split ratio")
    parser.add_argument("--test_split", type=float, default=0.10, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--window_size", type=int, default=3, help="Verses per sequence chunk")
    parser.add_argument(
        "--external_text_path",
        type=str,
        default=None,
        help="Optional external plain-text or JSONL corpus (.txt/.md/.jsonl/.csv) to blend",
    )
    parser.add_argument(
        "--no_holdout_verses",
        action="store_true",
        help="Disable verse-disjoint holdout between train and validation/test splits",
    )
    args = parser.parse_args()

    distribution = None
    holdout_verses = not args.no_holdout_verses
    external_text_path = args.external_text_path

    if args.config:
        raw_cfg = load_yaml_config(args.config)
        ds_cfg = raw_cfg.get("dataset", {})
        distribution = raw_cfg.get("distribution") or None
        args.corpus_path = str(ds_cfg.get("corpus_path", args.corpus_path))
        args.chapters_path = str(ds_cfg.get("chapters_path", args.chapters_path))
        args.output_dir = str(ds_cfg.get("output_dir", args.output_dir))
        args.val_split = float(ds_cfg.get("val_split", args.val_split))
        args.test_split = float(ds_cfg.get("test_split", args.test_split))
        args.seed = int(ds_cfg.get("seed", args.seed))
        args.window_size = int(ds_cfg.get("window_size", args.window_size))
        if not args.no_holdout_verses:
            holdout_verses = bool(ds_cfg.get("holdout_eval_verses", holdout_verses))
        if external_text_path is None:
            external_text_path = ds_cfg.get("external_text_path")

    verses = load_corpus(args.corpus_path)
    chapters = load_chapters(args.chapters_path)
    out_path = Path(args.output_dir)

    print(f"Building unsupervised CPT corpus from {len(verses)} verses into {out_path}...")
    generator = GitaCPTCorpusGenerator(
        verses=verses,
        chapters=chapters,
        seed=args.seed,
        window_size=args.window_size,
        distribution=distribution,
    )
    splits = generator.generate_dataset(
        val_split=args.val_split,
        test_split=args.test_split,
        holdout_eval_verses=holdout_verses,
    )

    if external_text_path:
        ext_records = load_raw_cpt_documents(external_text_path)
        print(f"Blending {len(ext_records)} external CPT text chunks from {external_text_path}...")
        splits = blend_cpt_splits(
            external_records=ext_records,
            corpus_splits=splits,
            val_split=args.val_split,
            test_split=args.test_split,
            seed=args.seed,
        )

    train_file = save_jsonl(splits["train"], out_path / "train.jsonl")
    val_file = save_jsonl(splits["validation"], out_path / "val.jsonl")
    test_file = save_jsonl(splits["test"], out_path / "test.jsonl")

    print("Successfully built unsupervised CPT splits:")
    print(f"  - Train:      {len(splits['train'])} docs -> {train_file}")
    print(f"  - Validation: {len(splits['validation'])} docs -> {val_file}")
    print(f"  - Test:       {len(splits['test'])} docs -> {test_file}")


if __name__ == "__main__":
    main()
