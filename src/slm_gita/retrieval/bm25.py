"""Field-weighted BM25F lexical search with Sanskrit diacritic & Hinglish concept folding."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

_STOPWORDS = frozenset(
    {
        # English stopwords
        "a",
        "about",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "explain",
        "for",
        "from",
        "gita",
        "bhagavad",
        "bhagvat",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "say",
        "says",
        "shloka",
        "sloka",
        "shlok",
        "slok",
        "should",
        "so",
        "some",
        "such",
        "teach",
        "teaches",
        "teaching",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "us",
        "verse",
        "verses",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        # Hinglish conversational stopwords
        "aap",
        "adhyay",
        "adhyaya",
        "agar",
        "aise",
        "apna",
        "apne",
        "apni",
        "arth",
        "aur",
        "baare",
        "bare",
        "bataiye",
        "batao",
        "bhi",
        "bina",
        "chahiye",
        "ek",
        "hai",
        "hain",
        "ho",
        "hona",
        "hota",
        "hoti",
        "hum",
        "hume",
        "humein",
        "is",
        "iska",
        "iske",
        "iski",
        "jab",
        "kaise",
        "ka",
        "kab",
        "kahan",
        "kare",
        "karen",
        "karna",
        "karke",
        "karo",
        "kaun",
        "ke",
        "ki",
        "kis",
        "kisi",
        "kiye",
        "ko",
        "koi",
        "kuch",
        "kya",
        "kyu",
        "kyun",
        "liye",
        "mat",
        "matlab",
        "me",
        "mein",
        "mera",
        "mere",
        "meri",
        "milta",
        "milti",
        "milega",
        "mujhe",
        "na",
        "nahi",
        "nahin",
        "par",
        "rakhna",
        "rakhe",
        "rahe",
        "samjhao",
        "samjhaiye",
        "se",
        "tab",
        "toh",
        "tum",
        "tumhara",
        "tumhari",
        "us",
        "uska",
        "uske",
        "uski",
        "vaise",
        "wala",
        "wale",
        "wali",
        "woh",
        "ya",
        "yeh",
    }
)

# Canonical Sanskrit / English / Hinglish domain synonyms folded into query expansion
_CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "krishna": ("krsna", "krisna", "bhagavan", "bhagwan", "govinda", "kesava", "madhava", "lord"),
    "krsna": ("krishna", "bhagavan", "bhagwan", "lord"),
    "bhagwan": ("krishna", "bhagavan", "lord", "ishwar", "shreebhagavan"),
    "ishwar": ("krishna", "bhagavan", "lord", "supreme"),
    "soul": ("atman", "atma", "aatma", "self", "eternal", "immortal", "unborn", "embodied"),
    "atman": ("soul", "aatma", "self", "eternal", "immortal"),
    "aatma": ("atman", "atma", "soul", "self", "eternal", "immortal"),
    "duty": ("dharma", "dharm", "svadharma", "kartavya", "prescribed", "action", "karma"),
    "dharma": ("duty", "dharm", "righteousness", "svadharma", "kartavya"),
    "dharm": ("dharma", "duty", "righteousness", "svadharma"),
    "kartavya": ("duty", "dharma", "karma", "prescribed", "action"),
    "action": ("karma", "karm", "karam", "kaam", "work", "deed", "fruits", "perform"),
    "karma": ("action", "karm", "karam", "work", "duty", "fruits", "deed"),
    "karm": ("karma", "action", "work", "duty", "fruits"),
    "karam": ("karma", "karm", "action", "work", "duty", "fruits"),
    "kaam": ("action", "karma", "work", "desire", "kama"),
    "attachment": (
        "desire",
        "clinging",
        "fruits",
        "detachment",
        "sanga",
        "aasakti",
        "moh",
        "lagav",
    ),
    "aasakti": ("attachment", "sanga", "clinging", "detachment"),
    "moh": ("attachment", "delusion", "moha", "clinging"),
    "lagav": ("attachment", "aasakti", "sanga"),
    "detachment": ("renunciation", "unattached", "fruits", "tyaga", "tyag", "vairagya", "vairaagy"),
    "tyag": ("renunciation", "tyaga", "detachment", "vairagya"),
    "vairagya": ("detachment", "vairaagy", "renunciation", "dispassion"),
    "results": (
        "fruits",
        "fruit",
        "fal",
        "phal",
        "karmfal",
        "reward",
        "outcome",
        "success",
        "failure",
    ),
    "fruit": ("fruits", "fal", "phal", "results", "outcome"),
    "fal": ("fruits", "fruit", "phal", "karmfal", "results", "reward"),
    "phal": ("fruits", "fruit", "fal", "karmfal", "results", "reward"),
    "anxiety": ("fear", "grief", "worry", "chinta", "tension", "restless", "peace", "agitated"),
    "chinta": ("anxiety", "worry", "grief", "fear", "tension", "shok"),
    "tension": ("anxiety", "chinta", "stress", "restless", "peace", "shanti"),
    "stress": ("grief", "fear", "chinta", "agitated", "peace", "equanimity"),
    "fear": ("fearless", "grief", "sorrow", "abhaya", "darr", "bhay", "bhaya"),
    "darr": ("fear", "bhay", "fearless", "grief"),
    "bhay": ("fear", "darr", "fearless", "grief"),
    "grief": ("sorrow", "lament", "despair", "mourn", "dukh", "shok"),
    "dukh": ("grief", "sorrow", "pain", "suffering", "shok"),
    "shok": ("grief", "sorrow", "dukh", "lament"),
    "sukh": ("pleasure", "happiness", "joy", "anand", "equanimity"),
    "khushi": ("pleasure", "joy", "sukh", "anand", "contentment"),
    "anger": ("wrath", "krodha", "krodh", "gussa", "desire", "delusion", "lust"),
    "gussa": ("anger", "wrath", "krodha", "krodh"),
    "krodh": ("anger", "wrath", "krodha", "gussa"),
    "desire": ("lust", "kama", "kaamna", "ichha", "longing", "craving", "passion"),
    "ichha": ("desire", "longing", "craving", "kama"),
    "mind": ("manas", "man", "mann", "senses", "restless", "chanchal", "buddhi", "controlled"),
    "mann": ("mind", "man", "manas", "chanchal", "restless", "vash", "control"),
    "man": ("mind", "mann", "manas", "chanchal", "restless"),
    "chanchal": ("restless", "unsteady", "mind", "mann", "wavering"),
    "control": ("restrain", "master", "vash", "abhyas", "abhyaas", "detachment"),
    "meditation": ("dhyana", "dhyan", "dhyaan", "meditate", "yoga", "yogi", "concentrate"),
    "dhyan": ("meditation", "dhyana", "dhyaan", "meditate", "yogi"),
    "devotion": ("bhakti", "bhakt", "devotee", "love", "prem", "worship", "surrender", "refuge"),
    "bhakti": ("devotion", "devotee", "worship", "surrender", "prem"),
    "prem": ("love", "devotion", "bhakti", "compassion"),
    "surrender": ("refuge", "sharan", "sharanam", "sharanagati", "abandon", "devotion"),
    "sharan": ("refuge", "surrender", "sharanam", "sharanagati"),
    "sharanagati": ("surrender", "refuge", "sharan", "sharanam", "grieve", "devotion"),
    "knowledge": ("jnana", "gyan", "gyaan", "wisdom", "wise", "knower", "discernment"),
    "gyan": ("knowledge", "jnana", "wisdom", "gyaan"),
    "wisdom": ("knowledge", "jnana", "gyan", "sthitaprajna", "steady", "sage"),
    "peace": ("shanti", "shaanti", "sukoon", "santosh", "tranquil", "calm", "serenity", "content"),
    "shanti": ("peace", "shaanti", "sukoon", "tranquil", "calm", "santosh"),
    "sukoon": ("peace", "shanti", "santosh", "calm", "serenity"),
    "santosh": ("contentment", "peace", "shanti", "tripti", "satisfaction"),
    "liberation": ("moksha", "mukti", "mukt", "freedom", "supreme", "abode"),
    "moksha": ("liberation", "mukti", "mukt", "freedom", "salvation"),
    "mukti": ("liberation", "moksha", "mukt", "freedom"),
    "equanimity": ("equal", "even", "balanced", "pleasure", "pain", "samatva", "sukh", "dukh"),
    "gunas": ("guna", "gun", "sattva", "rajas", "tamas", "modes", "nature"),
    "sattva": ("goodness", "purity", "guna", "saattvik"),
    "rajas": ("passion", "activity", "guna"),
    "tamas": ("ignorance", "inertia", "darkness", "guna"),
    "death": ("die", "dying", "mortal", "body", "slain", "birth", "maut", "mrityu", "naash"),
    "maut": ("death", "die", "mortal", "mrityu", "naash"),
    "jeevan": ("life", "living", "soul", "world", "dharma"),
    "zindagi": ("life", "jeevan", "living"),
    "work": ("action", "karma", "karm", "karam", "duty", "perform"),
    "pariksha": ("exam", "test", "effort", "duty", "results", "failure", "success"),
    "safalta": ("success", "victory", "failure", "equanimity", "fruits"),
    "asafalta": ("failure", "defeat", "success", "equanimity", "fruits"),
}


def fold_diacritics(text: str) -> str:
    """Strip combining diacritics so IAST Sanskrit terms match ASCII spellings."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Normalize and tokenize text with diacritic folding and light suffix stripping."""
    folded = fold_diacritics(text).lower()
    raw_tokens = re.findall(r"[a-z0-9]+", folded)
    tokens: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in _STOPWORDS:
            continue
        if len(tok) > 4 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        if remove_stopwords and tok in _STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


def expand_query_tokens(query: str) -> list[tuple[str, float]]:
    """Return weighted query tokens: exact tokens (1.0) plus concept synonyms (0.35)."""
    base_tokens = tokenize(query, remove_stopwords=True)
    if not base_tokens:
        base_tokens = tokenize(query, remove_stopwords=False)

    weights: dict[str, float] = {}
    for tok in base_tokens:
        weights[tok] = max(weights.get(tok, 0.0), 1.0)
        for syn in _CONCEPT_SYNONYMS.get(tok, ()):
            for syn_tok in tokenize(syn, remove_stopwords=True):
                if syn_tok not in weights:
                    weights[syn_tok] = 0.35
    return list(weights.items())


class BM25FIndex:
    """Field-weighted BM25F lexical retriever for structured bilingual verse documents."""

    def __init__(
        self,
        documents: list[dict[str, str]],
        field_weights: dict[str, float] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.field_weights = field_weights or {
            "translation": 3.0,
            "themes": 2.5,
            "hindi_romanized": 2.2,
            "alt_translations": 1.5,
            "word_meanings": 1.3,
            "chapter_title": 1.2,
            "transliteration": 1.0,
            "speaker": 0.8,
        }
        self.k1 = k1
        self.b = b
        self.num_docs = len(documents)

        self._doc_field_tfs: list[dict[str, Counter[str]]] = []
        self._doc_field_lens: list[dict[str, int]] = []
        self._avg_field_lens: dict[str, float] = {}
        self._doc_freqs: Counter[str] = Counter()

        field_len_sums: Counter[str] = Counter()
        for doc in documents:
            field_tfs: dict[str, Counter[str]] = {}
            field_lens: dict[str, int] = {}
            seen_doc_tokens: set[str] = set()

            for field_name in self.field_weights:
                tokens = tokenize(doc.get(field_name, ""), remove_stopwords=True)
                field_tfs[field_name] = Counter(tokens)
                field_lens[field_name] = len(tokens)
                field_len_sums[field_name] += len(tokens)
                seen_doc_tokens.update(tokens)

            for tok in seen_doc_tokens:
                self._doc_freqs[tok] += 1

            self._doc_field_tfs.append(field_tfs)
            self._doc_field_lens.append(field_lens)

        for field_name in self.field_weights:
            self._avg_field_lens[field_name] = (
                field_len_sums[field_name] / self.num_docs if self.num_docs > 0 else 1.0
            ) or 1.0

    def _idf(self, term: str) -> float:
        df = self._doc_freqs.get(term, 0)
        if df == 0 or self.num_docs == 0:
            return 0.0
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def score_all(self, query: str) -> list[float]:
        """Compute raw BM25F scores across all indexed documents for ``query``."""
        if self.num_docs == 0:
            return []
        weighted_terms = expand_query_tokens(query)
        if not weighted_terms:
            return [0.0] * self.num_docs

        term_idfs = [(term, q_weight, self._idf(term)) for term, q_weight in weighted_terms]
        term_idfs = [(t, w, idf) for t, w, idf in term_idfs if idf > 0.0]
        if not term_idfs:
            return [0.0] * self.num_docs

        scores: list[float] = [0.0] * self.num_docs
        for doc_idx in range(self.num_docs):
            field_tfs = self._doc_field_tfs[doc_idx]
            field_lens = self._doc_field_lens[doc_idx]
            doc_score = 0.0
            for term, q_weight, idf in term_idfs:
                pseudo_tf = 0.0
                for field_name, f_weight in self.field_weights.items():
                    tf = field_tfs[field_name].get(term, 0)
                    if tf == 0:
                        continue
                    avg_len = self._avg_field_lens[field_name]
                    norm_tf = tf / (1.0 - self.b + self.b * (field_lens[field_name] / avg_len))
                    pseudo_tf += f_weight * norm_tf
                if pseudo_tf > 0.0:
                    doc_score += q_weight * idf * (pseudo_tf / (self.k1 + pseudo_tf))
            scores[doc_idx] = doc_score

        return scores

    @staticmethod
    def normalize_score(raw_score: float) -> float:
        """Map non-negative raw BM25F score smoothly into [0.0, 1.0)."""
        if raw_score <= 0.0:
            return 0.0
        return raw_score / (raw_score + 5.0)
