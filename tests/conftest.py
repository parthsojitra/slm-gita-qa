"""Shared pytest configuration, offline defaults, and bilingual canonical Gita test fixtures."""

from __future__ import annotations

import os

import pytest

from slm_gita.data.schema import GitaChapter, GitaVerse


@pytest.fixture(autouse=True)
def _offline_test_defaults(monkeypatch: pytest.MonkeyPatch):
    """Ensure fast offline server defaults unless a test explicitly overrides them."""
    if "SLM_LAZY_LOAD" not in os.environ:
        monkeypatch.setenv("SLM_LAZY_LOAD", "true")
    monkeypatch.setenv("SLM_DRAIN_SECONDS", "0")


@pytest.fixture
def sample_chapters() -> list[GitaChapter]:
    return [
        GitaChapter(
            chapter=2,
            name="सांख्ययोग",
            name_transliterated="Sānkhya Yoga",
            name_translation="Sankhya Yoga",
            name_meaning="Transcendental Knowledge",
            verses_count=72,
            summary="Sri Krishna teaches Arjuna about the immortality of the soul and Karma Yoga.",
        ),
        GitaChapter(
            chapter=3,
            name="कर्मयोग",
            name_transliterated="Karma Yoga",
            name_translation="Karma Yoga",
            name_meaning="Path of Selfless Action",
            verses_count=43,
            summary="Sri Krishna explains selfless duty without attachment.",
        ),
        GitaChapter(
            chapter=18,
            name="मोक्षसंन्यासयोग",
            name_transliterated="Mokṣha Sannyāsa Yoga",
            name_translation="Moksha Sanyasa Yoga",
            name_meaning="Liberation through Renunciation",
            verses_count=78,
            summary="Conclusion of the Bhagavad Gita summarizing renunciation and surrender.",
        ),
    ]


@pytest.fixture
def sample_verses() -> list[GitaVerse]:
    return [
        GitaVerse(
            verse_id="BG 2.20",
            chapter=2,
            verse=20,
            chapter_title="Sankhya Yoga",
            speaker="Sri Krishna",
            sanskrit="न जायते म्रियते वा कदाचिन्",
            transliteration="na jāyate mriyate vā kadāchin",
            word_meanings="na—never; jāyate—is born; mriyate—dies",
            translation="The soul is never born nor does it ever die; unborn, eternal, and everlasting, it is not slain when the body is slain.",
            translator="Swami Sivananda",
            hindi_translation="यह आत्मा किसी काल में भी न जन्मता है और न मरता है।",
            hindi_romanized="yah aatma kisi kaal mein bhi na janmata hai aur na marta hai.",
            themes=["atman_immortality", "jnana_yoga"],
        ),
        GitaVerse(
            verse_id="BG 2.47",
            chapter=2,
            verse=47,
            chapter_title="Sankhya Yoga",
            speaker="Sri Krishna",
            sanskrit="कर्मण्येवाधिकारस्ते मा फलेषु कदाचन।",
            transliteration="karmaṇy-evādhikāras te mā phaleṣhu kadāchana",
            word_meanings="karmaṇi—in prescribed duties; eva—only; adhikāraḥ—right",
            translation="Your right is only to work, but not to its results; do not let the results of action be your motive, nor let your attachment be to inaction.",
            translator="Swami Sivananda",
            hindi_translation="कर्म करने मात्र में तुम्हारा अधिकार है, फल में कभी नहीं।",
            hindi_romanized="karm karne maatr mein tumhara adhikaar hai, phal mein kabhi nahin.",
            themes=["karma_yoga", "nishkama_karma", "detachment"],
        ),
        GitaVerse(
            verse_id="BG 2.48",
            chapter=2,
            verse=48,
            chapter_title="Sankhya Yoga",
            speaker="Sri Krishna",
            sanskrit="योगस्थः कुरु कर्माणि सङ्गं त्यक्त्वा धनञ्जय।",
            transliteration="yoga-sthaḥ kuru karmāṇi saṅgaṁ tyaktvā dhanañjaya",
            word_meanings="yoga-sthaḥ—steadfast in yoga; samatvam—evenness of mind",
            translation="Perform action, O Arjuna, being steadfast in Yoga, abandoning attachment, and balanced in success and failure; evenness of mind is called Yoga.",
            translator="Swami Sivananda",
            hindi_translation="हे धनञ्जय! आसक्ति को त्याग कर तथा सिद्धि और असिद्धि में सम होकर योग में स्थित हुए कर्तव्य कर्म करो।",
            hindi_romanized="he dhananjay! aasakti ko tyaag kar tatha siddhi aur asiddhi mein sam hokar yog mein sthit hue kartavya karm karo.",
            themes=["karma_yoga", "equanimity", "detachment"],
        ),
        GitaVerse(
            verse_id="BG 2.62",
            chapter=2,
            verse=62,
            chapter_title="Sankhya Yoga",
            speaker="Sri Krishna",
            sanskrit="ध्यायतो विषयान्पुंसः सङ्गस्तेषूपजायते।",
            transliteration="dhyāyato viṣhayān puṁsaḥ saṅgas teṣhūpajāyate",
            translation="When a person thinks of objects, attachment for them arises; from attachment arises desire; from desire arises anger.",
            translator="Swami Sivananda",
            hindi_translation="विषयों का चिन्तन करने से आसक्ति होती है, आसक्ति से काम और काम से क्रोध उत्पन्न होता है।",
            hindi_romanized="vishayon ka chintan karne se aasakti hoti hai, aasakti se kaam aur kaam se krodh utpann hota hai.",
            themes=["desire_anger", "sthitaprajna", "mind_control"],
        ),
        GitaVerse(
            verse_id="BG 3.8",
            chapter=3,
            verse=8,
            chapter_title="Karma Yoga",
            speaker="Sri Krishna",
            sanskrit="नियतं कुरु कर्म त्वं कर्म ज्यायो ह्यकर्मणः।",
            transliteration="niyataṁ kuru karma tvaṁ karma jyāyo hy akarmaṇaḥ",
            translation="Perform your bounden duty, for action is superior to inaction; even the maintenance of the body would not be possible by inaction.",
            translator="Swami Sivananda",
            hindi_translation="तुम अपना नियत कर्तव्य कर्म करो, क्योंकि कर्म न करने की अपेक्षा कर्म करना श्रेष्ठ है।",
            hindi_romanized="tum apna niyat kartavya karm karo, kyunki karm na karne ki apeksha karm karna shreshth hai.",
            themes=["karma_yoga", "dharma_duty"],
        ),
        GitaVerse(
            verse_id="BG 6.35",
            chapter=6,
            verse=35,
            chapter_title="Dhyana Yoga",
            speaker="Sri Krishna",
            sanskrit="असंशयं महाबाहो मनो दुर्निग्रहं चलम्।",
            transliteration="asaṁśhayaṁ mahā-bāho mano durnigrahaṁ chalam",
            translation="Undoubtedly, O mighty-armed Arjuna, the mind is restless and difficult to restrain, but it can be controlled through practice and detachment.",
            translator="Swami Sivananda",
            hindi_translation="निःसन्देह मन चंचल और कठिनता से वश में होने वाला है; परन्तु अभ्यास और वैराग्य से वश में किया जा सकता है।",
            hindi_romanized="ni:sandeh man chanchal aur kathinata se vash mein hone wala hai; parantu abhyaas aur vairaagy se vash mein kiya ja sakta hai.",
            themes=["mind_control", "dhyana_yoga", "detachment"],
        ),
        GitaVerse(
            verse_id="BG 18.66",
            chapter=18,
            verse=66,
            chapter_title="Moksha Sanyasa Yoga",
            speaker="Sri Krishna",
            sanskrit="सर्वधर्मान्परित्यज्य मामेकं शरणं व्रज।",
            transliteration="sarva-dharmān parityajya mām ekaṁ śharaṇaṁ vraja",
            translation="Abandon all duties and take refuge in Me alone; I will liberate you from all sins; do not grieve.",
            translator="Swami Sivananda",
            hindi_translation="सब धर्मों का परित्याग करके तुम एक मेरी ही शरण में आओ, मैं तुम्हें समस्त पापों से मुक्त कर दूँगा, तुम शोक मत करो।",
            hindi_romanized="sab dharmon ka parityaag karke tum ek meri hi sharan mein aao, main tumhen samast paapon se mukt kar doonga, tum shok mat karo.",
            themes=["surrender", "bhakti_yoga", "moksha", "fear_grief"],
        ),
    ]
