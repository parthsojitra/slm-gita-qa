"""Pydantic schemas and citation utilities for grounded Bhagavad Gita QA and CPT."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_VERSE_REF_PATTERN = re.compile(
    r"(?:"
    r"\[(?:BG|Bg|bg|Gita)?\s*(\d{1,2})\s*[.:]\s*(\d{1,3})\]"
    r"|"
    r"\b(?:BG|Bhagavad\s+Gita|Gita)\s*(\d{1,2})\s*[.:]\s*(\d{1,3})\b"
    r"|"
    r"\b(?:Chapter|Ch\.?|Adhyay|Adhyaya)\s*(\d{1,2})\s*(?:,|and)?\s*(?:Verse|Shloka|Sloka|Shlok|V\.?)\s*(\d{1,3})\b"
    r")",
    re.IGNORECASE,
)

_SINGLE_ID_PATTERN = re.compile(
    r"^(?:BG|Bhagavad\s+Gita|Gita)?\s*(\d{1,2})\s*[.:]\s*(\d{1,3})$",
    re.IGNORECASE,
)

_CHAPTER_VERSE_WORDS_PATTERN = re.compile(
    r"^(?:Chapter|Ch\.?|Adhyay|Adhyaya)\s*(\d{1,2})\s*(?:,|and)?\s*(?:Verse|Shloka|Sloka|Shlok|V\.?)\s*(\d{1,3})$",
    re.IGNORECASE,
)


def parse_verse_ref(raw: Any) -> tuple[int, int]:
    """Parse a verse reference like 'BG 2.47', '2:47', or 'Chapter 2 Verse 47'."""
    if isinstance(raw, tuple) and len(raw) == 2:
        chapter, verse = int(raw[0]), int(raw[1])
    else:
        text = str(raw).strip()
        match = _SINGLE_ID_PATTERN.match(text) or _CHAPTER_VERSE_WORDS_PATTERN.match(text)
        if not match:
            raise ValueError(
                f"Invalid Bhagavad Gita verse reference {raw!r}; expected 'BG <chapter>.<verse>'."
            )
        chapter, verse = int(match.group(1)), int(match.group(2))

    if not (1 <= chapter <= 18):
        raise ValueError(f"Bhagavad Gita chapter must be between 1 and 18 (got {chapter}).")
    if verse < 1 or verse > 100:
        raise ValueError(f"Invalid Bhagavad Gita verse number: {verse}.")
    return chapter, verse


def normalize_verse_id(raw: Any) -> str:
    """Normalize a Bhagavad Gita verse reference to canonical 'BG <chapter>.<verse>'."""
    chapter, verse = parse_verse_ref(raw)
    return f"BG {chapter}.{verse}"


def extract_inline_citations(text: str) -> list[str]:
    """Extract normalized canonical verse IDs ('BG c.v') cited in prose text."""
    if not text:
        return []
    seen: set[str] = set()
    found: list[str] = []
    for match in _VERSE_REF_PATTERN.finditer(text):
        groups = [g for g in match.groups() if g is not None]
        if len(groups) != 2:
            continue
        chapter, verse = int(groups[0]), int(groups[1])
        if 1 <= chapter <= 18 and 1 <= verse <= 100:
            vid = f"BG {chapter}.{verse}"
            if vid not in seen:
                seen.add(vid)
                found.append(vid)
    return found


class GitaChapter(BaseModel):
    """Metadata for one of the 18 chapters of the Bhagavad Gita."""

    chapter: int = Field(..., ge=1, le=18)
    name: str
    name_transliterated: str
    name_translation: str
    name_meaning: str = ""
    verses_count: int = Field(..., ge=1)
    summary: str = ""


class GitaVerse(BaseModel):
    """Canonical verse record stored in the grounded Bhagavad Gita corpus."""

    verse_id: str = Field(default="", description="Canonical ID like 'BG 2.47'")
    chapter: int = Field(..., ge=1, le=18)
    verse: int = Field(..., ge=1, le=100)
    chapter_title: str = Field(..., description="English or transliterated chapter title")
    chapter_transliterated: str | None = None
    speaker: str | None = Field(
        default=None,
        description="Dialogue speaker (Sri Krishna, Arjuna, Sanjaya, Dhritarashtra)",
    )
    sanskrit: str = Field(..., min_length=1)
    transliteration: str = Field(..., min_length=1)
    word_meanings: str | None = None
    translation: str = Field(..., min_length=1)
    translator: str | None = None
    hindi_translation: str | None = None
    hindi_translator: str | None = None
    hindi_romanized: str | None = None
    alt_translations: dict[str, str] = Field(default_factory=dict)
    commentary: str | None = None
    themes: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _ensure_verse_id_and_coords(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        raw_id = str(payload.get("verse_id") or "").strip()
        if raw_id:
            ch, vs = parse_verse_ref(raw_id)
            payload["verse_id"] = f"BG {ch}.{vs}"
            payload.setdefault("chapter", ch)
            payload.setdefault("verse", vs)
        elif "chapter" in payload and "verse" in payload:
            ch = int(payload["chapter"])
            vs = int(payload["verse"])
            payload["verse_id"] = normalize_verse_id((ch, vs))
        return payload

    @field_validator(
        "sanskrit",
        "transliteration",
        "translation",
        "chapter_title",
        "hindi_translation",
        "hindi_romanized",
        mode="before",
    )
    @classmethod
    def _clean_text_field(cls, v: Any) -> Any:
        if v is None:
            return None
        return re.sub(r"\s+", " ", str(v)).strip()

    @field_validator("themes", mode="before")
    @classmethod
    def _clean_themes(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            items = [x.strip().lower().replace(" ", "_") for x in v.split(",") if x.strip()]
        else:
            items = [str(x).strip().lower().replace(" ", "_") for x in v if str(x).strip()]
        return list(dict.fromkeys(items))

    def to_context_block(
        self,
        *,
        include_sanskrit: bool = False,
        include_word_meanings: bool = False,
        include_hindi: bool = True,
    ) -> str:
        """Render a compact, citation-ready passage block for grounded generation."""
        header = f"[{self.verse_id}] Chapter {self.chapter} ({self.chapter_title})"
        if self.speaker:
            header += f" | Speaker: {self.speaker}"
        lines = [header]
        if include_sanskrit and self.sanskrit:
            lines.append(f"Sanskrit: {self.sanskrit}")
        if self.transliteration:
            lines.append(f"Transliteration: {self.transliteration}")
        if include_word_meanings and self.word_meanings:
            lines.append(f"Word Meanings: {self.word_meanings}")
        lines.append(f"Translation (English): {self.translation}")
        if include_hindi and self.hindi_romanized:
            lines.append(f"Bhavarth (Hinglish): {self.hindi_romanized}")
        if self.themes:
            lines.append(f"Themes: {', '.join(self.themes)}")
        return "\n".join(lines)


class Citation(BaseModel):
    """Structured verse citation supporting a grounded claim."""

    verse_id: str = Field(..., description="Canonical verse ID, e.g. 'BG 2.47'")
    quote: str = Field(
        default="",
        description="Verbatim supporting excerpt from the retrieved verse text",
    )
    relevance: str | None = Field(
        default=None,
        description="Brief note on how this verse supports the answer",
    )

    @field_validator("verse_id", mode="before")
    @classmethod
    def _normalize_id(cls, v: Any) -> str:
        return normalize_verse_id(v)

    @field_validator("quote", "relevance", mode="before")
    @classmethod
    def _clean_str(cls, v: Any) -> Any:
        if v is None:
            return None
        return re.sub(r"\s+", " ", str(v)).strip()


class GroundedAnswer(BaseModel):
    """Structured grounded answer validated at inference time."""

    grounded: bool = Field(
        default=True,
        description="True when supported by retrieved Bhagavad Gita verses; False if abstaining",
    )
    answer: str = Field(
        ...,
        min_length=1,
        description="Grounded spiritual response with inline [BG c.v] citations",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Structured citations backing the answer",
    )
    themes: list[str] = Field(
        default_factory=list,
        description="Relevant Bhagavad Gita philosophical themes",
    )
    language: str = Field(
        default="hinglish",
        description="Response language/style (hinglish or english)",
    )
    abstention_reason: str | None = Field(
        default=None,
        description="Explanation when grounded=false because retrieved passages do not answer",
    )

    @field_validator("answer", "abstention_reason", "language", mode="before")
    @classmethod
    def _clean_answer_str(cls, v: Any) -> Any:
        if v is None:
            return None
        return re.sub(r"\s+", " ", str(v)).strip()

    @field_validator("citations", mode="before")
    @classmethod
    def _coerce_citations(cls, v: Any) -> list[Any]:
        if v is None:
            return []
        if not isinstance(v, list):
            raise ValueError("citations must be a list")
        normalized: list[Any] = []
        for item in v:
            if isinstance(item, str):
                normalized.append({"verse_id": item, "quote": ""})
            else:
                normalized.append(item)
        return normalized

    @field_validator("themes", mode="before")
    @classmethod
    def _clean_themes(cls, v: Any) -> list[str]:
        if v is None:
            return []
        items = [str(x).strip().lower().replace(" ", "_") for x in v if str(x).strip()]
        return list(dict.fromkeys(items))

    @model_validator(mode="after")
    def _dedup_citations(self) -> GroundedAnswer:
        seen: set[str] = set()
        deduped: list[Citation] = []
        for c in self.citations:
            if c.verse_id not in seen:
                seen.add(c.verse_id)
                deduped.append(c)
        self.citations = deduped
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)

    @classmethod
    def from_raw_text(cls, text: str) -> GroundedAnswer:
        """Parse raw model output containing markdown fences or raw JSON."""
        clean_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        markdown_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean_text)
        if markdown_match:
            clean_text = markdown_match.group(1).strip()

        decoder = json.JSONDecoder()
        try:
            data = json.loads(clean_text)
            if isinstance(data, dict):
                return cls(**data)
        except json.JSONDecodeError:
            pass

        idx = 0
        while True:
            start = clean_text.find("{", idx)
            if start == -1:
                break
            try:
                data, _ = decoder.raw_decode(clean_text, start)
                if isinstance(data, dict):
                    return cls(**data)
            except json.JSONDecodeError:
                pass
            idx = start + 1

        data = json.loads(clean_text)
        return cls(**data)


class GroundingVerification(BaseModel):
    """Deterministic audit of whether a GroundedAnswer strictly matches retrieved verses."""

    is_verified: bool
    inline_citations: list[str] = Field(default_factory=list)
    structured_citations: list[str] = Field(default_factory=list)
    valid_citations: list[str] = Field(default_factory=list)
    hallucinated_citations: list[str] = Field(default_factory=list)
    unlisted_inline_citations: list[str] = Field(default_factory=list)
    quote_overlap_scores: dict[str, float] = Field(default_factory=dict)
    citation_precision: float = 1.0
    grounding_score: float = 1.0
    warnings: list[str] = Field(default_factory=list)


class CPTDocument(BaseModel):
    """Unsupervised Continued Pre-Training (CPT) plain-text document."""

    text: str = Field(..., min_length=10, description="Raw unsupervised training text chunk")
    doc_type: Literal[
        "verse_bilingual",
        "chapter_sequence",
        "chapter_summary",
        "hinglish_contemplation",
        "external_text",
    ] = Field(default="verse_bilingual")
    chapter: int | None = Field(default=None, ge=1, le=18)
    verse_ids: list[str] = Field(default_factory=list)
    language: str = Field(default="hinglish")

    @field_validator("text", mode="before")
    @classmethod
    def _clean_text(cls, v: Any) -> str:
        return str(v).strip()
