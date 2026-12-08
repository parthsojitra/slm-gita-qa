# SLM-Gita: Unsupervised CPT & Peaceful Hinglish Bhagavad Gita Guidance

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://python.org)
[![uv](https://img.shields.io/badge/Managed%20by-uv-DE5FE9.svg?logo=astral&logoColor=white)](https://github.com/astral-sh/uv)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers%20%7C%20PEFT%20%7C%20TRL-FFD21E.svg?logo=huggingface&logoColor=black)](https://huggingface.co)
[![FastAPI](https://img.shields.io/badge/FastAPI-Microservice-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)

An end-to-end Small Language Model (SLM) grounded spiritual guidance and text-generation system for the **Bhagavad Gita**, built with **Unsupervised Continued Pre-Training (CPT)** on bilingual English/Hindi/Hinglish spiritual prose, **Hybrid Hinglish+English Retrieval (BM25F + optional dense RRF)**, and a **Deterministic Citation & Grounding Verifier**.

Designed so the model speaks in a **calm, peaceful Hinglish spiritual tone** bringing *shanti* and *santosh* while grounding every insight in verifiable `[BG chapter.verse]` citations.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph CorpusAndRetrieval ["Bilingual Canonical Corpus & Hinglish Retrieval"]
        A["Public-Domain Gita JSON (18 Chapters / 701 Verses, EN + HI)"] --> B["Corpus Normalizer + Devanagari->Hinglish Romanizer + Theme Tags"]
        B --> C["data/corpus/gita_verses.jsonl"]
        C --> D["GitaRetriever (Explicit Ref Pinning + Hinglish/Sanskrit BM25F + Optional Dense RRF)"]
    end

    subgraph UnsupervisedCPT ["Unsupervised CPT Pipeline (Zero Q&A Supervision)"]
        C --> E["GitaCPTCorpusGenerator (Verse-Disjoint Plain-Text Splits)"]
        E --> F["train.jsonl / val.jsonl / test.jsonl ({text: ...})"]
        F --> G["GitaCPTTrainingPipeline (Qwen3.5-4B + 4-bit NF4 QLoRA Causal LM)"]
        G --> H["Versioned CPT Adapters (output/qwen-gita-cpt-qlora/runs/<timestamp> & latest)"]
    end

    subgraph GroundedInference ["Grounded Peaceful Hinglish Guidance & Serving"]
        D --> I["GitaQAEngine (Retrieve -> Hinglish Spiritual Prompt -> Generate -> Verify Citations)"]
        H --> I
        I --> J["verify_grounding() (Hallucination Audit + Bilingual Quote Overlap + Peaceful Fallback)"]
        J --> K["FastAPI + ThreadPoolExecutor + OTel Spans/Metrics"]
    end
```

---

## Key Features

- **Bilingual 18-Chapter Bhagavad Gita Corpus ([corpus.py](file:///Users/parthsojitra/Work/Projects/slm-gita-qa/src/slm_gita/data/corpus.py))**:
  - Normalizes public-domain `gita/gita` JSON (`chapters.json`, `verse.json`, `translation.json`) into 701 validated `GitaVerse` records with Sanskrit Devanagari, IAST transliteration, word meanings, English translations (`Swami Sivananda`), Hindi translations (`Swami Tejomayananda`), readable Romanized **Hinglish** (`hindi_romanized`), dialogue speakers, and philosophical theme tags.
- **Unsupervised Continued Pre-Training (CPT) ([generator.py](file:///Users/parthsojitra/Work/Projects/slm-gita-qa/src/slm_gita/data/generator.py), [trainer.py](file:///Users/parthsojitra/Work/Projects/slm-gita-qa/src/slm_gita/training/trainer.py))**:
  - Generates pure plain-text `{"text": ...}` training documents across `verse_bilingual`, `hinglish_contemplation`, `chapter_sequence`, and `chapter_summary` chunks with verse-disjoint `val`/`test` holdouts (no supervised Q&A pairs).
  - Trains `Qwen/Qwen3.5-4B` (or `2B`, `0.8B`, `9B`, `Qwen2.5`) via full-sequence causal LM (`completion_only_loss=False`, `dataset_text_field="text"`, `learning_rate=1e-4`), 4-bit NF4 QLoRA (`target_modules="all-linear"`), versioned run tracking, `latest` symlink, and automatic perplexity reporting (`eval_perplexity`).
- **Hinglish + English Hybrid Retrieval ([bm25.py](file:///Users/parthsojitra/Work/Projects/slm-gita-qa/src/slm_gita/retrieval/bm25.py), [retriever.py](file:///Users/parthsojitra/Work/Projects/slm-gita-qa/src/slm_gita/retrieval/retriever.py))**:
  - Understands natural Hinglish queries (`"fal ki chinta kiye bina karm kaise kare?"`, `"chanchal mann ko shant kaise rakhe?"`, `"BG 2.47 ka matlab kya hai?"`) via Hinglish stopwords, Hinglish↔Sanskrit↔English concept synonyms, diacritic folding, explicit citation pinning, `hindi_romanized` field indexing, and optional dense embeddings (`sentence-transformers`) with RRF fusion.
- **Peaceful Grounded Guidance & Citation Verification ([engine.py](file:///Users/parthsojitra/Work/Projects/slm-gita-qa/src/slm_gita/inference/engine.py), [verifier.py](file:///Users/parthsojitra/Work/Projects/slm-gita-qa/src/slm_gita/inference/verifier.py))**:
  - Defaults to `response_language="hinglish"` (configurable to `english` or `auto`) with a calm, reassuring spiritual guide prompt.
  - `verify_grounding()` verifies all `[BG c.v]` citations against retrieved passages, strips hallucinated citations, and checks quote overlap across English, Hinglish, Hindi, and transliterated verse texts.
  - Extractive fallback responds in warm, peaceful Hinglish when weights are unloaded (`--no-model` / `SLM_LAZY_LOAD=true`).

---

## Quickstart with UV

```bash
cd slm-gita-qa

# 1. Install dependencies (Python 3.12)
uv sync --extra notebook --extra dev

# 2. Verify Python, PyTorch, CUDA/MPS
make check-hw

# 3. Ingest bilingual canonical Bhagavad Gita corpus (701 verses, EN + HI + Hinglish)
make ingest-corpus

# 4. Generate unsupervised CPT plain-text splits ({"text": ...})
make generate-data-config

# 5. Ask a Hinglish question (with --no-model for instant peaceful fallback, or full Qwen model)
uv run slm-gita ask "Fal ki chinta kiye bina karm kaise kare aur mann ko shanti kaise mile?" --no-model

# 6. Run Unsupervised CPT on Qwen3.5-4B with 4-bit QLoRA
make train RUN_DESC="Unsupervised CPT Qwen3.5-4B Hinglish spiritual voice"

# 7. Evaluate CPT perplexity, Hinglish retrieval Recall@k, and citation grounding
make evaluate ADAPTER_PATH=output/qwen-gita-cpt-qlora/latest

# 8. Serve FastAPI microservice
make serve
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Service metadata, `training_mode="unsupervised_cpt"`, `response_language`, corpus size |
| `GET` | `/health/live` | Liveness probe (`200 {"status": "alive"}`) |
| `GET` | `/health/ready` | Readiness probe (`200` when engine loaded, `503` otherwise) |
| `GET` | `/api/v1/verses/{verse_id}` | Canonical verse lookup (e.g. `/api/v1/verses/2.47` or `BG%202.47`) |
| `POST` | `/api/v1/retrieve` | Inspect top-k retrieved verses for Hinglish or English queries |
| `POST` | `/api/v1/ask` | Peaceful grounded Hinglish/English guidance with citations & verification |
| `POST` | `/api/v1/ask/batch` | Micro-batched grounded guidance (`1–20` questions) |

---

## Documentation

See [`docs/README.md`](docs/README.md) for engineering details:
- [`docs/solution_architecture.md`](docs/solution_architecture.md)
- [`docs/design_decisions.md`](docs/design_decisions.md)
- [`docs/parameters_reference.md`](docs/parameters_reference.md)

## Testing & Linting

```bash
make test       # Unit + FastAPI integration tests with coverage
make lint       # Ruff lint + format check
make load-test  # Locust load test suite
```
