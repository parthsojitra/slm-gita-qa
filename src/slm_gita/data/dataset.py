"""Unsupervised CPT dataset utilities for saving, loading, deduplicating, and blending raw text."""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict

from slm_gita.core.config import to_relative_path
from slm_gita.data.schema import CPTDocument


def save_jsonl(samples: list[dict[str, Any]], filepath: str | Path) -> Path:
    """Save records to a JSONL file and return a portable workspace-relative path."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(sample, ensure_ascii=False) + "\n" for sample in samples)
    return Path(to_relative_path(path) or str(path))


def load_jsonl(filepath: str | Path) -> list[dict[str, Any]]:
    """Load records from a JSONL file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def normalize_text_for_dedup(text: str) -> str:
    """Normalize whitespace and case for cross-split CPT deduplication."""
    return re.sub(r"\s+", " ", text.strip().lower())


def _chunk_plain_text(raw_text: str, max_chars: int = 1400) -> list[str]:
    """Split raw .txt/.md spiritual text into clean paragraph chunks."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", raw_text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for para in paragraphs:
        if current and current_len + len(para) + 2 > max_chars:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += len(para) + 2
    if current:
        chunks.append("\n\n".join(current))
    return [c for c in chunks if len(c) >= 10]


def _row_to_cpt_record(row: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize an external raw text row into a CPTDocument dict."""
    text = row.get("text") or row.get("content") or row.get("passage") or row.get("body")
    if not isinstance(text, str) or len(text.strip()) < 10:
        raise ValueError("Row must contain a non-empty 'text' field (>= 10 characters).")

    verse_ids = row.get("verse_ids") or []
    if isinstance(verse_ids, str):
        verse_ids = [v.strip() for v in verse_ids.split(",") if v.strip()]

    chapter_raw = row.get("chapter")
    chapter = int(chapter_raw) if chapter_raw not in (None, "") else None

    doc = CPTDocument(
        text=text.strip(),
        doc_type=row.get("doc_type") or "external_text",
        chapter=chapter,
        verse_ids=verse_ids,
        language=str(row.get("language") or "hinglish"),
    )
    return doc.model_dump(exclude_none=True)


def load_raw_cpt_documents(filepath: str | Path) -> list[dict[str, Any]]:
    """Load unsupervised CPT text documents from ``.jsonl``, ``.json``, ``.csv``, ``.txt``, or ``.md``."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"CPT text file not found at {path}")

    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        chunks = _chunk_plain_text(path.read_text(encoding="utf-8"))
        return [
            CPTDocument(text=chunk, doc_type="external_text", language="hinglish").model_dump(
                exclude_none=True
            )
            for chunk in chunks
        ]

    raw_rows: list[dict[str, Any]]
    if suffix == ".jsonl":
        raw_rows = load_jsonl(path)
    elif suffix == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"Expected a JSON array of records in {path}")
        raw_rows = loaded
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
    else:
        raise ValueError(
            f"Unsupported CPT corpus format {suffix!r}; use .jsonl, .json, .csv, .txt, or .md"
        )

    validated: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows, start=1):
        try:
            validated.append(_row_to_cpt_record(row))
        except Exception as exc:
            raise ValueError(f"Invalid CPT record at row {idx} of {path}: {exc}") from exc
    return validated


def deduplicate_cpt_records(
    records: list[dict[str, Any]],
    seen_texts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Remove records whose normalized text already appeared, preserving order."""
    seen = seen_texts if seen_texts is not None else set()
    unique: list[dict[str, Any]] = []
    for rec in records:
        key = normalize_text_for_dedup(str(rec["text"]))
        if key not in seen:
            seen.add(key)
            unique.append(rec)
    return unique


def blend_cpt_splits(
    external_records: list[dict[str, Any]],
    corpus_splits: dict[str, list[dict[str, Any]]],
    val_split: float = 0.10,
    test_split: float = 0.10,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split external plain-text CPT records and blend cleanly without cross-split duplicates."""
    rng = random.Random(seed)
    ext_pool = deduplicate_cpt_records(list(external_records))
    rng.shuffle(ext_pool)

    n_ext = len(ext_pool)
    n_test = int(n_ext * test_split)
    if n_ext >= 5 and test_split > 0 and n_test == 0:
        n_test = 1
    n_val = int(n_ext * val_split)
    if n_ext >= 4 and val_split > 0 and n_val == 0:
        n_val = 1

    ext_test = ext_pool[:n_test]
    ext_val = ext_pool[n_test : n_test + n_val]
    ext_train = ext_pool[n_test + n_val :]

    seen: set[str] = {normalize_text_for_dedup(str(rec["text"])) for rec in ext_pool}

    base_train = deduplicate_cpt_records(corpus_splits.get("train", []), seen)
    base_val = deduplicate_cpt_records(corpus_splits.get("validation", []), seen)
    base_test = deduplicate_cpt_records(corpus_splits.get("test", []), seen)

    merged_train = ext_train + base_train
    merged_val = ext_val + base_val
    merged_test = ext_test + base_test
    rng.shuffle(merged_train)
    rng.shuffle(merged_val)
    rng.shuffle(merged_test)

    return {
        "train": merged_train,
        "validation": merged_val,
        "test": merged_test,
    }


def build_hf_dataset(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]] | None = None,
    test_records: list[dict[str, Any]] | None = None,
) -> DatasetDict:
    """Convert raw CPT ``{\"text\": ...}`` dicts into a Hugging Face DatasetDict."""
    dataset_dict = {"train": Dataset.from_list(train_records)}
    if val_records:
        dataset_dict["validation"] = Dataset.from_list(val_records)
    if test_records:
        dataset_dict["test"] = Dataset.from_list(test_records)
    return DatasetDict(dataset_dict)


def load_hf_dataset_from_dir(data_dir: str | Path) -> DatasetDict:
    """Load train.jsonl, val.jsonl, test.jsonl from directory into Hugging Face DatasetDict."""
    d = Path(data_dir)
    train_path = d / "train.jsonl"
    val_path = d / "val.jsonl"
    test_path = d / "test.jsonl"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing train.jsonl at {train_path}")

    train_data = load_jsonl(train_path)
    val_data = load_jsonl(val_path) if val_path.exists() else None
    test_data = load_jsonl(test_path) if test_path.exists() else None

    return build_hf_dataset(train_data, val_data, test_data)
