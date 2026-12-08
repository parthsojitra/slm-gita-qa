"""Canonical Bhagavad Gita corpus ingestion, Hindi->Hinglish romanization, and theme enrichment."""

from __future__ import annotations

import csv
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from slm_gita.core.config import to_relative_path
from slm_gita.core.logging import get_logger
from slm_gita.data.schema import GitaChapter, GitaVerse, normalize_verse_id, parse_verse_ref

logger = get_logger(__name__)

DEFAULT_RAW_BASE_URL = "https://raw.githubusercontent.com/gita/gita/main/data"
DEFAULT_PRIMARY_AUTHOR = "Swami Sivananda"
DEFAULT_SECONDARY_AUTHORS = ("Swami Gambirananda", "Dr. S. Sankaranarayan")
DEFAULT_HINDI_AUTHOR = "Swami Tejomayananda"
DEFAULT_HINDI_FALLBACKS = ("Swami Ramsukhdas",)

_CANONICAL_RANGE_THEMES: list[tuple[int, int, int, tuple[str, ...]]] = [
    (1, 1, 20, ("kurukshetra", "war_setting", "dialogue_opening")),
    (1, 21, 47, ("arjuna_grief", "compassion", "moral_dilemma")),
    (2, 11, 30, ("atman_immortality", "self_realization", "jnana_yoga")),
    (2, 31, 38, ("dharma_duty", "courage", "equanimity")),
    (2, 39, 53, ("karma_yoga", "nishkama_karma", "detachment", "equanimity")),
    (2, 54, 72, ("sthitaprajna", "mind_control", "desire_anger", "peace")),
    (3, 1, 43, ("karma_yoga", "duty", "selfless_action", "desire_anger")),
    (4, 1, 15, ("avatar", "dharma_protection", "divine_action")),
    (4, 16, 42, ("jnana_yoga", "karma_yoga", "knowledge", "sacrifice")),
    (5, 1, 29, ("renunciation", "karma_yoga", "equanimity", "peace")),
    (6, 1, 47, ("dhyana_yoga", "meditation", "mind_control", "equanimity")),
    (7, 1, 30, ("divine_nature", "jnana_yoga", "bhakti_yoga")),
    (8, 1, 28, ("meditation", "remembrance_at_death", "moksha")),
    (9, 1, 34, ("bhakti_yoga", "devotion", "surrender", "divine_grace")),
    (10, 1, 42, ("vibhuti", "divine_manifestation", "devotion")),
    (11, 1, 55, ("vishvarupa", "cosmic_form", "awe", "devotion")),
    (12, 1, 20, ("bhakti_yoga", "devotion", "compassion", "equanimity")),
    (13, 1, 35, ("kshetra_kshetrajna", "prakriti_purusha", "jnana_yoga")),
    (14, 1, 27, ("gunas", "sattva_rajas_tamas", "transcendence")),
    (15, 1, 20, ("purushottama", "detachment", "supreme_self")),
    (16, 1, 24, ("divine_qualities", "daivi_asuri", "virtue", "desire_anger")),
    (17, 1, 28, ("faith", "gunas", "austerity", "charity")),
    (18, 1, 40, ("renunciation", "tyaga", "gunas", "duty")),
    (18, 41, 60, ("svadharma", "duty", "work_as_worship")),
    (18, 61, 78, ("surrender", "moksha", "bhakti_yoga", "grace")),
]

_KEYWORD_THEMES: dict[str, tuple[str, ...]] = {
    "karma_yoga": ("action", "work", "deed", "karma", "prescribed duty", "fruits"),
    "nishkama_karma": ("fruits of action", "fruits", "attachment to action", "reward", "motive"),
    "bhakti_yoga": ("devotion", "devotee", "worship", "love me", "refuge", "surrender"),
    "jnana_yoga": ("knowledge", "wisdom", "knower", "ignorance", "discernment"),
    "dhyana_yoga": ("meditation", "meditate", "yogi", "concentrate", "steadfast"),
    "mind_control": ("mind", "senses", "restless", "self-control", "restraint"),
    "desire_anger": ("desire", "anger", "wrath", "greed", "lust", "delusion"),
    "equanimity": (
        "pleasure and pain",
        "success and failure",
        "heat and cold",
        "even-minded",
        "equal",
    ),
    "atman_immortality": (
        "soul",
        "self",
        "unborn",
        "eternal",
        "immortal",
        "indestructible",
        "slain",
    ),
    "gunas": ("guna", "sattva", "rajas", "tamas", "purity", "passion", "inertia", "qualities"),
    "dharma_duty": ("duty", "righteousness", "dharma", "svadharma"),
    "peace": ("peace", "tranquil", "calm", "serene", "contentment"),
    "moksha": ("liberation", "freedom", "moksha", "supreme abode", "salvation"),
    "fear_grief": ("fear", "grief", "sorrow", "despair", "grieve"),
}

# Lightweight Devanagari -> natural Hinglish transliteration tables
_DEV_VOWELS: dict[str, str] = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "ee",
    "उ": "u",
    "ऊ": "oo",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "अं": "an",
    "अः": "ah",
    "ऑ": "o",
}

_DEV_MATRAS: dict[str, str] = {
    "ा": "aa",
    "ि": "i",
    "ी": "ee",
    "ु": "u",
    "ू": "oo",
    "ृ": "ri",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ॉ": "o",
}

_DEV_CONSONANTS: dict[str, str] = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "ng",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "ny",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
    "क़": "q",
    "ख़": "kh",
    "ग़": "gh",
    "ज़": "z",
    "ड़": "r",
    "ढ़": "rh",
    "फ़": "f",
    "य़": "y",
}

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def romanize_hindi(text: str) -> str:
    """Convert Devanagari Hindi prose into readable Latin-script Hinglish."""
    if not text:
        return ""

    # Clean traditional verse number prefixes like "।।2.47।।" and normalize punctuation
    cleaned = re.sub(r"।+\s*\d+\.\d+\s*।+", " ", text)
    cleaned = cleaned.replace("।।", ". ").replace("।", ". ")
    cleaned = cleaned.translate(_DEV_DIGITS)

    out: list[str] = []
    n = len(cleaned)
    i = 0
    while i < n:
        ch = cleaned[i]
        # Handle nukta two-char consonant forms (e.g., ज़, फ़)
        if i + 1 < n and cleaned[i + 1] == "़" and (ch + "़") in _DEV_CONSONANTS:
            cons = _DEV_CONSONANTS[ch + "़"]
            i += 2
            nxt = cleaned[i] if i < n else ""
            if nxt == "्":
                out.append(cons)
                i += 1
            elif nxt in _DEV_MATRAS:
                out.append(cons + _DEV_MATRAS[nxt])
                i += 1
            else:
                # Word-final implicit schwa drop for Hindi readability
                end_of_word = i >= n or not ("\u0900" <= cleaned[i] <= "\u097f")
                out.append(cons if end_of_word else cons + "a")
            continue

        if ch in _DEV_CONSONANTS:
            cons = _DEV_CONSONANTS[ch]
            i += 1
            nxt = cleaned[i] if i < n else ""
            if nxt == "्":
                out.append(cons)
                i += 1
            elif nxt in _DEV_MATRAS:
                out.append(cons + _DEV_MATRAS[nxt])
                i += 1
            else:
                end_of_word = i >= n or not ("\u0900" <= cleaned[i] <= "\u097f")
                # Keep trailing 'a' for single-consonant words like न -> na
                is_single_cons = (len(out) == 0 or out[-1] == " ") and end_of_word
                out.append(cons + "a" if (not end_of_word or is_single_cons) else cons)
            continue

        if ch in _DEV_VOWELS:
            out.append(_DEV_VOWELS[ch])
            i += 1
            continue

        if ch in _DEV_MATRAS:
            out.append(_DEV_MATRAS[ch])
            i += 1
            continue

        if ch in ("ं", "ँ"):
            out.append("n")
            i += 1
            continue

        if ch == "ः":
            out.append("h")
            i += 1
            continue

        if ch == "्" or ch == "़":
            i += 1
            continue

        out.append(ch)
        i += 1

    joined = "".join(out)
    joined = re.sub(r"\s+", " ", joined).strip()
    joined = re.sub(r"\s+([.,!?;:])", r"\1", joined)
    joined = re.sub(r"([a-z])aa\b", r"\1a", joined)

    # Natural Hinglish spelling normalizations for smooth readability & search
    replacements = (
        (r"\bmen\b", "mein"),
        (r"\bnaheen\b", "nahin"),
        (r"\bbhee\b", "bhi"),
        (r"\bkisee\b", "kisi"),
        (r"\bmeree\b", "meri"),
        (r"\btumhaaree\b", "tumhari"),
        (r"\btumhaara\b", "tumhara"),
        (r"\bkarane\b", "karne"),
        (r"\bkarake\b", "karke"),
        (r"\bkahate\b", "kehte"),
        (r"\bsakata\b", "sakta"),
        (r"\bsakatee\b", "sakti"),
        (r"\bmarata\b", "marta"),
        (r"\bisaka\b", "iska"),
        (r"\bvaala\b", "wala"),
        (r"\bvaale\b", "wale"),
        (r"\bshreebhagavaan\b", "Sri Bhagavan"),
        (r"\bkarmaphal\b", "karmfal"),
        (r"\bshaashvat\b", "shashvat"),
        (r"\bkyaa\b", "kya"),
    )
    for pattern, repl in replacements:
        joined = re.sub(pattern, repl, joined)

    cleaned_end = joined.strip(" .")
    if not cleaned_end:
        return ""
    if cleaned_end.endswith(("!", "?")):
        return cleaned_end
    return f"{cleaned_end}."


def _clean_multiline(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def _clean_hindi_translation(text: str | None) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"।+\s*\d+\.\d+\s*।+", " ", text)
    cleaned = re.sub(r"\(टिप्पणी[^)]*\)", "", cleaned)
    return _clean_multiline(cleaned)


def _detect_speaker(transliteration: str, current_speaker: str) -> str:
    """Update the active dialogue speaker from traditional Sanskrit 'uvaca' markers."""
    lower = transliteration.strip().lower()
    if lower.startswith("dhṛitarāśhtra uvācha") or lower.startswith("dhrtarastra uvaca"):
        return "Dhritarashtra"
    if lower.startswith("sañjaya uvācha") or lower.startswith("sanjaya uvaca"):
        return "Sanjaya"
    if lower.startswith("arjuna uvācha") or lower.startswith("arjuna uvaca"):
        return "Arjuna"
    if (
        lower.startswith("śhrī-bhagavān uvācha")
        or lower.startswith("śhrī bhagavān uvācha")
        or lower.startswith("sri bhagavan uvaca")
    ):
        return "Sri Krishna"
    if lower.startswith("tam-uvācha") or lower.startswith("tam uvaca"):
        return "Sanjaya"
    return current_speaker


def infer_verse_themes(
    chapter: int,
    verse: int,
    translation: str,
    word_meanings: str | None = None,
) -> list[str]:
    """Derive canonical philosophical theme tags for a verse."""
    themes: list[str] = []
    for ch, start_v, end_v, tags in _CANONICAL_RANGE_THEMES:
        if chapter == ch and start_v <= verse <= end_v:
            themes.extend(tags)

    haystack = f"{translation} {word_meanings or ''}".lower()
    for theme, keywords in _KEYWORD_THEMES.items():
        if any(kw in haystack for kw in keywords):
            themes.append(theme)

    return list(dict.fromkeys(themes))


def _is_valid_translation(text: str | None) -> bool:
    if not text:
        return False
    cleaned = _clean_multiline(text)
    if len(cleaned) < 15:
        return False
    lower = cleaned.lower()
    invalid_markers = (
        "has not translated this verse",
        "no changes needed",
        "nothing to fix",
        "not a sentence",
    )
    return not any(marker in lower for marker in invalid_markers)


def download_raw_gita_data(
    raw_dir: str | Path = "./data/raw",
    base_url: str = DEFAULT_RAW_BASE_URL,
    *,
    force: bool = False,
) -> Path:
    """Download public-domain Gita JSON files from ``gita/gita`` into ``raw_dir``."""
    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    files = ("chapters.json", "verse.json", "translation.json", "authors.json", "languages.json")

    for filename in files:
        dest = target_dir / filename
        if dest.exists() and dest.stat().st_size > 0 and not force:
            continue
        url = f"{base_url.rstrip('/')}/{filename}"
        logger.info("Downloading Gita raw corpus file", extra={"url": url, "dest": str(dest)})
        with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310
            dest.write_bytes(resp.read())

    return target_dir


def build_corpus_from_raw(
    raw_dir: str | Path = "./data/raw",
    *,
    primary_author: str = DEFAULT_PRIMARY_AUTHOR,
    secondary_authors: tuple[str, ...] | list[str] = DEFAULT_SECONDARY_AUTHORS,
    hindi_author: str = DEFAULT_HINDI_AUTHOR,
    hindi_fallbacks: tuple[str, ...] | list[str] = DEFAULT_HINDI_FALLBACKS,
) -> tuple[list[GitaChapter], list[GitaVerse]]:
    """Transform raw ``gita/gita`` JSON files into bilingual chapter & verse models."""
    root = Path(raw_dir)
    chapters_raw = json.loads((root / "chapters.json").read_text(encoding="utf-8"))
    verses_raw = json.loads((root / "verse.json").read_text(encoding="utf-8"))
    translations_raw = json.loads((root / "translation.json").read_text(encoding="utf-8"))

    chapters: list[GitaChapter] = []
    chapter_map: dict[int, dict[str, Any]] = {}
    for ch in sorted(chapters_raw, key=lambda x: int(x["chapter_number"])):
        ch_num = int(ch["chapter_number"])
        chapter_map[ch_num] = ch
        chapters.append(
            GitaChapter(
                chapter=ch_num,
                name=_clean_multiline(ch.get("name")),
                name_transliterated=_clean_multiline(ch.get("name_transliterated")),
                name_translation=_clean_multiline(ch.get("name_translation")),
                name_meaning=_clean_multiline(ch.get("name_meaning")),
                verses_count=int(ch.get("verses_count", 0)),
                summary=_clean_multiline(ch.get("chapter_summary")),
            )
        )

    eng_by_vid: dict[int, dict[str, str]] = {}
    hi_by_vid: dict[int, dict[str, str]] = {}
    for tr in translations_raw:
        lang = str(tr.get("lang", "")).lower()
        vid = int(tr["verse_id"])
        author = str(tr.get("authorName") or "").strip()
        if lang == "english":
            desc = _clean_multiline(tr.get("description"))
            if author and _is_valid_translation(desc):
                eng_by_vid.setdefault(vid, {})[author] = desc
        elif lang == "hindi":
            desc = _clean_hindi_translation(tr.get("description"))
            if author and _is_valid_translation(desc):
                hi_by_vid.setdefault(vid, {})[author] = desc

    verses_sorted = sorted(
        verses_raw,
        key=lambda x: (int(x["chapter_number"]), int(x["verse_number"])),
    )

    verses: list[GitaVerse] = []
    current_speaker = "Dhritarashtra"
    for row in verses_sorted:
        ch_num = int(row["chapter_number"])
        vs_num = int(row["verse_number"])
        vid = int(row["id"])
        translit = _clean_multiline(row.get("transliteration"))
        sanskrit = _clean_multiline(row.get("text"))
        word_meanings = _clean_multiline(row.get("word_meanings")) or None
        current_speaker = _detect_speaker(translit, current_speaker)

        author_map = eng_by_vid.get(vid, {})
        chosen_author: str | None = None
        chosen_text: str | None = None
        for candidate_author in (primary_author, *secondary_authors, *author_map.keys()):
            if candidate_author in author_map:
                chosen_author = candidate_author
                chosen_text = author_map[candidate_author]
                break

        if not chosen_text:
            raise ValueError(
                f"No valid English translation found for BG {ch_num}.{vs_num} (id={vid})"
            )

        hi_map = hi_by_vid.get(vid, {})
        chosen_hi_author: str | None = None
        chosen_hi_text: str | None = None
        for candidate_hi in (hindi_author, *hindi_fallbacks, *hi_map.keys()):
            if candidate_hi in hi_map:
                chosen_hi_author = candidate_hi
                chosen_hi_text = hi_map[candidate_hi]
                break

        hindi_romanized = romanize_hindi(chosen_hi_text) if chosen_hi_text else None

        alt_translations = {
            author: text
            for author, text in author_map.items()
            if author != chosen_author and author in (primary_author, *secondary_authors)
        }

        ch_meta = chapter_map.get(ch_num, {})
        ch_title = _clean_multiline(
            ch_meta.get("name_translation")
            or ch_meta.get("name_transliterated")
            or f"Chapter {ch_num}"
        )
        ch_translit = _clean_multiline(ch_meta.get("name_transliterated")) or None
        themes = infer_verse_themes(ch_num, vs_num, chosen_text, word_meanings)

        verses.append(
            GitaVerse(
                verse_id=f"BG {ch_num}.{vs_num}",
                chapter=ch_num,
                verse=vs_num,
                chapter_title=ch_title,
                chapter_transliterated=ch_translit,
                speaker=current_speaker,
                sanskrit=sanskrit,
                transliteration=translit,
                word_meanings=word_meanings,
                translation=chosen_text,
                translator=chosen_author,
                hindi_translation=chosen_hi_text,
                hindi_translator=chosen_hi_author,
                hindi_romanized=hindi_romanized,
                alt_translations=alt_translations,
                themes=themes,
            )
        )

    return chapters, verses


def load_custom_verses(filepath: str | Path) -> list[GitaVerse]:
    """Load and validate custom Bhagavad Gita verses from ``.jsonl``, ``.json``, or ``.csv``."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Verse file not found at {path}")

    suffix = path.suffix.lower()
    rows: list[dict[str, Any]]
    if suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif suffix == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"Expected JSON array in {path}")
        rows = loaded
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise ValueError(
            f"Unsupported corpus file format {suffix!r}; expected .jsonl, .json, or .csv"
        )

    validated: list[GitaVerse] = []
    for idx, row in enumerate(rows, start=1):
        try:
            validated.append(GitaVerse(**row))
        except Exception as exc:
            raise ValueError(f"Invalid GitaVerse record at row {idx} of {path}: {exc}") from exc
    return validated


def save_corpus(
    verses: list[GitaVerse],
    verses_path: str | Path = "./data/corpus/gita_verses.jsonl",
    chapters: list[GitaChapter] | None = None,
    chapters_path: str | Path = "./data/corpus/gita_chapters.jsonl",
) -> tuple[Path, Path | None]:
    """Write normalized GitaVerse and GitaChapter records to JSONL files."""
    v_out = Path(verses_path)
    v_out.parent.mkdir(parents=True, exist_ok=True)
    with v_out.open("w", encoding="utf-8") as handle:
        for verse in verses:
            handle.write(json.dumps(verse.model_dump(exclude_none=True), ensure_ascii=False) + "\n")

    c_rel: Path | None = None
    if chapters is not None:
        c_out = Path(chapters_path)
        c_out.parent.mkdir(parents=True, exist_ok=True)
        with c_out.open("w", encoding="utf-8") as handle:
            for ch in chapters:
                handle.write(
                    json.dumps(ch.model_dump(exclude_none=True), ensure_ascii=False) + "\n"
                )
        c_rel = Path(to_relative_path(c_out) or str(c_out))

    return Path(to_relative_path(v_out) or str(v_out)), c_rel


def ingest_corpus(
    *,
    verses_path: str | Path = "./data/corpus/gita_verses.jsonl",
    chapters_path: str | Path = "./data/corpus/gita_chapters.jsonl",
    raw_dir: str | Path = "./data/raw",
    input_path: str | Path | None = None,
    download_if_missing: bool = True,
    primary_author: str = DEFAULT_PRIMARY_AUTHOR,
    secondary_authors: tuple[str, ...] | list[str] = DEFAULT_SECONDARY_AUTHORS,
    hindi_author: str = DEFAULT_HINDI_AUTHOR,
    hindi_fallbacks: tuple[str, ...] | list[str] = DEFAULT_HINDI_FALLBACKS,
    base_url: str = DEFAULT_RAW_BASE_URL,
) -> tuple[Path, Path | None, int]:
    """Ingest and normalize Bhagavad Gita verses from custom file or raw JSON."""
    if input_path is not None:
        verses = load_custom_verses(input_path)
        v_rel, c_rel = save_corpus(verses, verses_path=verses_path, chapters=None)
        return v_rel, c_rel, len(verses)

    raw_path = Path(raw_dir)
    required = ("chapters.json", "verse.json", "translation.json")
    if any(not (raw_path / f).exists() for f in required):
        if not download_if_missing:
            raise FileNotFoundError(
                f"Missing raw Gita files in {raw_path}; pass download_if_missing=True or --input-path."
            )
        download_raw_gita_data(raw_path, base_url=base_url)

    chapters, verses = build_corpus_from_raw(
        raw_path,
        primary_author=primary_author,
        secondary_authors=secondary_authors,
        hindi_author=hindi_author,
        hindi_fallbacks=hindi_fallbacks,
    )
    v_rel, c_rel = save_corpus(
        verses,
        verses_path=verses_path,
        chapters=chapters,
        chapters_path=chapters_path,
    )
    return v_rel, c_rel, len(verses)


def load_corpus(verses_path: str | Path = "./data/corpus/gita_verses.jsonl") -> list[GitaVerse]:
    """Load canonical GitaVerse corpus from JSONL."""
    path = Path(verses_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Bhagavad Gita corpus not found at {path}. Run `slm-gita ingest` or `make ingest-corpus`."
        )
    verses: list[GitaVerse] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                verses.append(GitaVerse(**json.loads(line)))
    return verses


def load_chapters(
    chapters_path: str | Path = "./data/corpus/gita_chapters.jsonl",
) -> list[GitaChapter]:
    """Load GitaChapter metadata from JSONL (returns empty list if optional file is absent)."""
    path = Path(chapters_path)
    if not path.exists():
        return []
    chapters: list[GitaChapter] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                chapters.append(GitaChapter(**json.loads(line)))
    return chapters


def lookup_verse(verses: list[GitaVerse], verse_ref: str) -> GitaVerse | None:
    """Look up a single canonical verse by reference (e.g. 'BG 2.47', '2.47', '2:47')."""
    try:
        target_id = normalize_verse_id(verse_ref)
    except ValueError:
        return None
    ch, vs = parse_verse_ref(target_id)
    for item in verses:
        if item.chapter == ch and item.verse == vs:
            return item
    return None
