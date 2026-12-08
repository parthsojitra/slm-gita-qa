# Engineering Design Decisions

## 1. Why Unsupervised Continued Pre-Training (CPT) + Grounded RAG?
- **Style, Vocabulary & Spiritual Tone via CPT**: Training directly on raw `{"text": ...}` bilingual verses, consecutive chapter sequences, and serene Hinglish spiritual contemplations adapts `Qwen/Qwen3.5-4B` toward peaceful, reassuring Hinglish expression without maintaining supervised Q&A label pipelines.
- **Factual & Citation Reliability via RAG + Verifier**: Small language models trained purely by unsupervised CPT can still confuse exact verse coordinates (`BG 2.47` vs `BG 2.48`). Grounding every response in top-$k$ retrieved canonical passages and verifying citations with `verify_grounding()` keeps `[BG c.v]` citations and quotes verifiable at inference time.

## 2. Why Lower Learning Rate (`1e-4`) and `max_length: 1024` in CPT?
- **Preserving Base Instruct Capability**: Because the model is NOT supervised fine-tuned afterward on chat completions, CPT uses a gentler `1e-4` learning rate and LoRA (`r=16`) so the base `Qwen3.5-4B` instruction-following ability (respecting system prompts and `GroundedAnswer` JSON formatting at inference time) remains intact while adopting the Hinglish spiritual voice.

## 3. Devanagari-to-Hinglish Romanization & Bilingual Indexing
- Users commonly ask spiritual questions in Latin-script Hinglish (*"fal ki chinta kiye bina karm kaise kare?"*, *"chanchal mann ko shant kaise rakhe?"*).
- `romanize_hindi()` converts clean `Swami Tejomayananda` Hindi translations into natural Hinglish (`hindi_romanized`), feeding both BM25F retrieval and unsupervised CPT text chunks so queries and answers align seamlessly.

## 4. Disabling Qwen3.5 `<think>` Blocks at Inference (`enable_thinking=False`)
- At inference time, `GitaQAEngine.format_prompt()` passes `enable_thinking=False` to `apply_chat_template()` so the model begins writing the grounded Hinglish JSON response immediately instead of spending its token budget inside `<think>` reasoning traces.
