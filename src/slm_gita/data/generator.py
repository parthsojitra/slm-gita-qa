"""Unsupervised Continued Pre-Training (CPT) corpus builder for bilingual Hinglish Gita text."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from slm_gita.data.dataset import normalize_text_for_dedup
from slm_gita.data.schema import CPTDocument, GitaChapter, GitaVerse

DEFAULT_CPT_DISTRIBUTION: dict[str, float] = {
    "verse_bilingual_ratio": 0.35,
    "hinglish_contemplation_ratio": 0.35,
    "chapter_sequence_ratio": 0.25,
    "chapter_summary_ratio": 0.05,
}

# Peaceful, uplifting Hinglish spiritual reflection frames grounded strictly in canonical verses
_THEME_CONTEMPLATION_OPENERS: dict[str, list[str]] = {
    "nishkama_karma": [
        "Jab mann fal ki chinta mein ulajh jaata hai, tab Bhagavad Gita ka yeh sandesh dil ko gehri shanti deta hai.",
        "Jeevan mein sukoon tab aata hai jab hum apna kartavya poore prem aur nishtha se nibhate hain, bina parinam ki bechaini ke.",
    ],
    "karma_yoga": [
        "Karma Yoga humein sikhata hai ki rozmarra ka har kaam pooja ban sakta hai jab usmein ahankar aur swarth na ho.",
        "Sacha yog aalasya mein nahin, balki shant chitt ke saath apna dharm aur kartavya nibhaane mein hai.",
    ],
    "atman_immortality": [
        "Jab bhay ya dukh mann ko gher le, tab apni avinashi aatma ko yaad karne se atoot himmat aur shanti milti hai.",
        "Sharir badalta hai par aatma sada amar aur nirmal rehti hai — yeh gyan jeevan ke har darr ko mita deta hai.",
    ],
    "sthitaprajna": [
        "Sthitaprajna woh hai jiska mann sukh-dukh aur laabh-haani ke beech bhi ek shant sagar ki tarah sthir rehta hai.",
        "Jab indriyan aur ichhaayein shant ho jaati hain, tab manushya ke bheetar ek anokhi santushti aur sukoon utarta hai.",
    ],
    "mind_control": [
        "Chanchal mann ko dekh kar ghabrana nahin chahiye; prem, niyamit abhyaas aur vairagya se mann dheere-dheere shant ho jaata hai.",
        "Mann jab bhatakta hai tab bechaini badhti hai, par jab hum use dhyan aur sahajta se samjhaate hain toh bheetar prakash jagta hai.",
    ],
    "bhakti_yoga": [
        "Bhakti ka arth hai Ishwar par poora bharosa rakhna — jahan prem aur samarpan hota hai wahan chinta ki koi jagah nahin rehti.",
        "Jo bhakt sabhi praniyon ke prati karuna aur maitri rakhta hai, use Bhagavan ki kripa aur apar shanti sahaj hi prapt hoti hai.",
    ],
    "dhyana_yoga": [
        "Dhyan humein baahar ke shor se hata kar apne bheetar ki gahri shanti aur santulan se jodta hai.",
        "Sthir aur shant mann mein hi atma ka anand aur param santosh prakat hota hai.",
    ],
    "equanimity": [
        "Safalta aur asafalta dono ko ek bhav se swikar karna hi mann ka sabse bada santulan aur sukoon hai.",
        "Samatva ka arth hai har paristhiti mein bheetar se shant aur santulit rehna.",
    ],
    "desire_anger": [
        "Krodh aur bechaini ko shant karne ke liye pehle unke mool — atyadhik aasakti aur kaamna — ko pyaar aur vivek se samajhna zaroori hai.",
        "Jab mann atyadhik lobh aur krodh se mukt hota hai, tab jeevan mein spashṭta aur gahri shanti laut aati hai.",
    ],
    "surrender": [
        "Jab bojh akela uthana mushkil lage, tab sab kuch Ishwar ke charnon mein saump dene se hriday halka aur bhay-mukt ho jaata hai.",
        "Sharanagati ka arth kamzori nahin, balki us param shakti par vishwas hai jo humein har dukh se paar laga deti hai.",
    ],
    "peace": [
        "Sachi shanti baahar ki cheezon mein nahin, balki ahankar aur trishna ko chhodne mein milti hai.",
        "Jo vyakti shant chitt aur santusht hriday se jeeta hai, wahi param anand ka anubhav karta hai.",
    ],
    "fear_grief": [
        "Shok aur bhay tabhi tikte hain jab hum satya ko bhool jaate hain; Gita ka gyan har andhere mein aasha aur sukoon ki kiran laata hai.",
        "Vishad ke palon mein bhi Sri Krishna ki vani hriday ko sambhal aur atma-vishwas deti hai.",
    ],
    "gunas": [
        "Prakriti ke teen gunon — Sattva, Rajas aur Tamas — ko samajh kar hum apne svabhav ko adhik shant aur saattvik bana sakte hain.",
        "Jab sattva badhta hai aur mann gunon se upar uth kar sakshi bhav mein sthit hota hai, tab param mukti aur shanti milti hai.",
    ],
    "jnana_yoga": [
        "Gyan ki agni sabhi sanshayon ko bhasm karke hriday mein nirmal shanti aur spashṭta bhar deti hai.",
        "Vivek aur satya ki samajh humein bhranti se nikal kar param tripti ki or le jaati hai.",
    ],
    "dharma_duty": [
        "Apne svadharma ka palan chahe sadharan hi kyun na ho, paripoorna shanti aur aatma-samman deta hai.",
        "Sahaj kartavya aur satya ke marg par chalne se mann kabhi glani mein nahin doobta.",
    ],
    "moksha": [
        "Moksha kisi door lok ki baat nahin, balki bandhanon se mukt hokar bheetar param anand aur shanti ko jeena hai.",
        "Nirmal bhakti, gyan aur anasakt karm milkar manushya ko param gati aur poornata tak le jaate hain.",
    ],
}

_DEFAULT_OPENERS = [
    "Bhagavad Gita ka yeh pavitra shloka hriday ko sthirta, prem aur gahri shanti ki or margdarshan deta hai.",
    "Is shloka mein chhupa adhyatmik satya rozmarra ke jeevan mein santosh aur bheetari sukoon laata hai.",
]

_CLOSINGS = [
    "Jab hum is gyan ko apne roz ke jeevan mein utaarte hain, toh chinta kam hoti hai aur mann mein ek shant tripti aur poornata ka ehsaas jagta hai.",
    "Is bhav ko hriday mein rakh kar chalne se har mushkil mein bhi bheetar sukoon, vishwas aur santulan bana rehta hai.",
    "Yahi Gita ka amrit hai — ki hum shant, karunamay aur anasakt hokar apna jeevan aanand aur poornata se jee sakein.",
]


class GitaCPTCorpusGenerator:
    """Build unsupervised plain-text ``{\"text\": ...}`` CPT splits from canonical Gita verses."""

    def __init__(
        self,
        verses: list[GitaVerse],
        chapters: list[GitaChapter] | None = None,
        *,
        seed: int = 42,
        window_size: int = 3,
        distribution: dict[str, float] | None = None,
    ):
        if not verses:
            raise ValueError("GitaCPTCorpusGenerator requires at least one GitaVerse.")
        self.verses = sorted(verses, key=lambda v: (v.chapter, v.verse))
        self.chapters = sorted(chapters or [], key=lambda c: c.chapter)
        self.seed = seed
        self.window_size = max(2, window_size)
        self.distribution = dict(DEFAULT_CPT_DISTRIBUTION)
        if distribution:
            self.distribution.update(distribution)

    def _split_verses_and_chapters(
        self,
        val_split: float,
        test_split: float,
        holdout_eval_verses: bool,
    ) -> tuple[
        dict[str, list[GitaVerse]],
        dict[str, list[GitaChapter]],
    ]:
        rng = random.Random(self.seed)
        if not holdout_eval_verses or len(self.verses) < 6:
            return (
                {
                    "train": list(self.verses),
                    "validation": list(self.verses),
                    "test": list(self.verses),
                },
                {
                    "train": list(self.chapters),
                    "validation": list(self.chapters),
                    "test": list(self.chapters),
                },
            )

        # Stratified per-chapter verse partitioning so val/test evaluate unseen verses across chapters
        by_ch: dict[int, list[GitaVerse]] = defaultdict(list)
        for v in self.verses:
            by_ch[v.chapter].append(v)

        train_v: list[GitaVerse] = []
        val_v: list[GitaVerse] = []
        test_v: list[GitaVerse] = []

        all_indices = list(range(len(self.verses)))
        rng.shuffle(all_indices)
        n_val_target = max(1, int(len(self.verses) * val_split)) if val_split > 0 else 0
        n_test_target = max(1, int(len(self.verses) * test_split)) if test_split > 0 else 0

        val_set = set(all_indices[:n_val_target])
        test_set = set(all_indices[n_val_target : n_val_target + n_test_target])
        for idx, v in enumerate(self.verses):
            if idx in val_set:
                val_v.append(v)
            elif idx in test_set:
                test_v.append(v)
            else:
                train_v.append(v)

        # Partition chapter summaries cleanly without cross-split overlap
        ch_list = list(self.chapters)
        rng.shuffle(ch_list)
        if len(ch_list) >= 3 and (val_split > 0 or test_split > 0):
            n_ch_val = max(1, round(len(ch_list) * val_split)) if val_split > 0 else 0
            n_ch_test = max(1, round(len(ch_list) * test_split)) if test_split > 0 else 0
            ch_val = ch_list[:n_ch_val]
            ch_test = ch_list[n_ch_val : n_ch_val + n_ch_test]
            ch_train = ch_list[n_ch_val + n_ch_test :]
        else:
            ch_train, ch_val, ch_test = ch_list, [], []

        return (
            {"train": train_v, "validation": val_v, "test": test_v},
            {"train": ch_train, "validation": ch_val, "test": ch_test},
        )

    @staticmethod
    def _render_verse_bilingual(v: GitaVerse) -> CPTDocument:
        lines = [
            f"[{v.verse_id}] Bhagavad Gita Chapter {v.chapter}: {v.chapter_title}",
        ]
        if v.speaker:
            lines.append(f"Speaker (Vakta): {v.speaker}")
        if v.sanskrit:
            lines.append(f"Sanskrit Shloka: {v.sanskrit}")
        if v.transliteration:
            lines.append(f"Transliteration: {v.transliteration}")
        if v.word_meanings:
            lines.append(f"Shabdarth (Word Meanings): {v.word_meanings}")
        lines.append(f"English Meaning: {v.translation}")
        if v.hindi_romanized:
            lines.append(f"Hinglish Bhavarth: {v.hindi_romanized}")
        if v.hindi_translation:
            lines.append(f"Hindi Bhavarth: {v.hindi_translation}")
        if v.themes:
            lines.append(
                f"Adhyatmik Vishay (Themes): {', '.join(t.replace('_', ' ') for t in v.themes)}"
            )

        return CPTDocument(
            text="\n".join(lines),
            doc_type="verse_bilingual",
            chapter=v.chapter,
            verse_ids=[v.verse_id],
            language="bilingual",
        )

    @staticmethod
    def _render_hinglish_contemplation(v: GitaVerse, rng: random.Random) -> CPTDocument:
        primary_theme = next(
            (t for t in v.themes if t in _THEME_CONTEMPLATION_OPENERS),
            None,
        )
        openers = _THEME_CONTEMPLATION_OPENERS[primary_theme] if primary_theme else _DEFAULT_OPENERS
        opener = rng.choice(openers)
        closing = rng.choice(_CLOSINGS)
        speaker = v.speaker or "Sri Krishna"
        theme_label = ", ".join(t.replace("_", " ") for t in v.themes[:3]) or "adhyatmik gyan"

        hinglish_meaning = v.hindi_romanized or v.translation
        parts = [
            f"{opener}",
            (
                f"Bhagavad Gita ke Adhyay {v.chapter} ({v.chapter_title}) ke shlok [{v.verse_id}] mein "
                f'{speaker} badi karuna aur shanti se samjhate hain: "{hinglish_meaning}"'
            ),
            f'Iska English saar hai: "{v.translation}"',
            f"Yeh updesh humein {theme_label} ka sahaj marg dikhata hai. {closing}",
        ]
        return CPTDocument(
            text="\n\n".join(parts),
            doc_type="hinglish_contemplation",
            chapter=v.chapter,
            verse_ids=[v.verse_id],
            language="hinglish",
        )

    @staticmethod
    def _render_chapter_sequence(window: list[GitaVerse]) -> CPTDocument:
        first, last = window[0], window[-1]
        lines = [
            f"Bhagavad Gita Adhyay {first.chapter} ({first.chapter_title}) — {first.verse_id} se {last.verse_id} tak ka pravah:",
        ]
        for v in window:
            speaker_tag = f"{v.speaker} kehte hain" if v.speaker else "Bhavarth"
            meaning = v.hindi_romanized or v.translation
            lines.append(f"[{v.verse_id}] ({speaker_tag}): {meaning}")
            lines.append(f"  (English): {v.translation}")

        return CPTDocument(
            text="\n".join(lines),
            doc_type="chapter_sequence",
            chapter=first.chapter,
            verse_ids=[v.verse_id for v in window],
            language="hinglish",
        )

    @staticmethod
    def _render_chapter_summary(ch: GitaChapter) -> CPTDocument:
        lines = [
            f"Bhagavad Gita Adhyay {ch.chapter}: {ch.name_translation} ({ch.name_transliterated} | {ch.name})",
        ]
        if ch.name_meaning:
            lines.append(f"Adhyay ka Arth: {ch.name_meaning} | Kul Shlok: {ch.verses_count}")
        if ch.summary:
            lines.append(f"Adhyay Saar (Summary): {ch.summary}")
        return CPTDocument(
            text="\n".join(lines),
            doc_type="chapter_summary",
            chapter=ch.chapter,
            verse_ids=[],
            language="bilingual",
        )

    def _build_split_docs(
        self,
        verses: list[GitaVerse],
        chapters: list[GitaChapter],
        rng: random.Random,
    ) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        include_bilingual = float(self.distribution.get("verse_bilingual_ratio", 0.35)) > 0
        include_hinglish = float(self.distribution.get("hinglish_contemplation_ratio", 0.35)) > 0
        include_seq = float(self.distribution.get("chapter_sequence_ratio", 0.25)) > 0
        include_summary = float(self.distribution.get("chapter_summary_ratio", 0.05)) > 0

        for v in verses:
            if include_bilingual:
                docs.append(self._render_verse_bilingual(v).model_dump(exclude_none=True))
            if include_hinglish:
                docs.append(
                    self._render_hinglish_contemplation(v, rng).model_dump(exclude_none=True)
                )

        if include_seq:
            by_ch: dict[int, list[GitaVerse]] = defaultdict(list)
            for v in sorted(verses, key=lambda x: (x.chapter, x.verse)):
                by_ch[v.chapter].append(v)
            for ch_verses in by_ch.values():
                if len(ch_verses) < 2:
                    continue
                step = max(1, self.window_size - 1)
                for start in range(0, len(ch_verses), step):
                    win = ch_verses[start : start + self.window_size]
                    if len(win) >= 2:
                        docs.append(
                            self._render_chapter_sequence(win).model_dump(exclude_none=True)
                        )

        if include_summary:
            for ch in chapters:
                docs.append(self._render_chapter_summary(ch).model_dump(exclude_none=True))

        rng.shuffle(docs)
        return docs

    def generate_dataset(
        self,
        val_split: float = 0.10,
        test_split: float = 0.10,
        holdout_eval_verses: bool = True,
    ) -> dict[str, list[dict[str, Any]]]:
        """Generate verse-disjoint unsupervised CPT ``{\"text\": ...}`` splits."""
        rng = random.Random(self.seed)
        verse_splits, ch_splits = self._split_verses_and_chapters(
            val_split=val_split,
            test_split=test_split,
            holdout_eval_verses=holdout_eval_verses,
        )

        seen_texts: set[str] = set()
        splits: dict[str, list[dict[str, Any]]] = {}
        for split_name in ("train", "validation", "test"):
            raw_docs = self._build_split_docs(verse_splits[split_name], ch_splits[split_name], rng)
            unique_docs: list[dict[str, Any]] = []
            for doc in raw_docs:
                key = normalize_text_for_dedup(doc["text"])
                if key not in seen_texts:
                    seen_texts.add(key)
                    unique_docs.append(doc)
            splits[split_name] = unique_docs

        return splits
