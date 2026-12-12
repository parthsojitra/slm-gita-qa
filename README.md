# Grounded Bhagavad Gita Spiritual Guidance & Unsupervised CPT (`slm-gita`)

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![Qwen3.5-4B + 4-Bit QLoRA CPT](https://img.shields.io/badge/Model-Qwen3.5--4B%204--bit%20QLoRA%20CPT-blueviolet.svg)](config/train_config.yaml)
[![FastAPI Microservice](https://img.shields.io/badge/API-FastAPI%20%2B%20Gunicorn-009688.svg)](src/slm_gita/inference/server.py)
[![OpenTelemetry Enabled](https://img.shields.io/badge/Observability-OpenTelemetry%20OTLP-orange.svg)](src/slm_gita/core/telemetry.py)
[![Corpus License: Unlicense](https://img.shields.io/badge/Corpus-gita%2Fgita%20(Unlicense)-lightgrey.svg)](data/raw/LICENSE)

A production-grade, **unsupervised Continued Pre-Training (CPT)** and **grounded Retrieval-Augmented Generation (RAG)** toolkit built around **`Qwen/Qwen3.5-4B`** (defaulting to **4-bit NF4 QLoRA**) that delivers compassionate, peaceful Bhagavad Gita guidance in warm **Hinglish** (and English) with strictly verifiable `[BG chapter.verse]` citations.

> **Documentation Hub**: For complete system blueprints, Colab T4 + Google Drive setup, transformer/QLoRA internals, and every hyperparameter, start in **[docs/README.md](docs/README.md)** — featuring **[Solution Architecture](docs/solution_architecture.md)**, **[Design Decisions](docs/design_decisions.md)**, **[LLM Architecture Guide](docs/llm_architecture_guide.md)**, **[Colab T4 + Drive Guide](docs/colab_training_guide.md)**, and **[Parameters Reference](docs/parameters_reference.md)**.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Key Features](#key-features)
- [Project Directory Layout](#project-directory-layout)
- [Environment Setup (`uv`)](#environment-setup-uv)
- [Configuration & `.env`](#configuration--env)
- [1. Ingesting the Bilingual Bhagavad Gita Corpus](#1-ingesting-the-bilingual-bhagavad-gita-corpus)
- [2. Generating Unsupervised CPT Splits](#2-generating-unsupervised-cpt-splits)
- [3. Running Unsupervised CPT Fine-Tuning (QLoRA Default)](#3-running-unsupervised-cpt-fine-tuning-qlora-default)
- [4. Evaluating CPT Perplexity, Retrieval & Citation Grounding](#4-evaluating-cpt-perplexity-retrieval--citation-grounding)
- [5. Interactive Hinglish CLI (`ask` & `retrieve`)](#5-interactive-hinglish-cli-ask--retrieve)
- [6. Serving the FastAPI Microservice & OpenTelemetry](#6-serving-the-fastapi-microservice--opentelemetry)
- [7. Exporting Merged Weights](#7-exporting-merged-weights)
- [8. Testing, Linting & Load Benchmarking](#8-testing-linting--load-benchmarking)

---

## Architecture Overview

`slm-gita` keeps **domain/tone adaptation** completely separate from **factual verse grounding** — there is no supervised Q&A (`messages`) memorization:

```mermaid
flowchart TD
    subgraph Offline["Offline Data & Unsupervised CPT Plane"]
        RAW["gita/gita Raw JSON\n(701 Verses, 18 Chapters)"] -->|"slm-gita ingest\n+ romanize_hindi()"| CORPUS["data/corpus/gita_verses.jsonl\n+ gita_chapters.jsonl"]
        CORPUS -->|"slm-gita generate\n(holdout_eval_verses=true)"| CPT["data/{train,val,test}.jsonl\n(Plain {'text': ...} docs)"]
        CPT -->|"slm-gita train\n(QLoRA 4-bit NF4, all-linear,\ncompletion_only_loss=false)"| ADAPTER["output/qwen-gita-cpt-qlora/\nruns/<run_id>/ + latest"]
    end

    subgraph Online["Online Retrieval, Grounding & Verification Plane"]
        Q["Question in Hinglish or English\n(e.g. 'mann ko shanti kaise mile?')"] -->|"GitaRetriever\n(Explicit Ref + BM25F + Optional Dense RRF)"| HITS["Top-K Canonical Verses\n(<= 3600 chars context)"]
        HITS -->|"GitaQAEngine\n(Qwen3.5 CPT Adapter, enable_thinking=false\nor Extractive Fallback)"| RAWANS["GroundedAnswer JSON"]
        ADAPTER -.->|"Resolved via latest symlink"| RAWANS
        RAWANS -->|"verify_grounding()\n(Strip Unretrieved Citations\n+ Bilingual Quote Overlap)"| FINAL["Verified Peaceful Response\n+ Citations + OTel Trace/Metrics"]
    end
```

---

## Key Features

- **Pure Unsupervised CPT (`{"text": ...}`) — Zero SFT Q/A Memorization**: Fine-tunes on full-sequence next-token prediction (`completion_only_loss=False`) across `verse_bilingual`, `hinglish_contemplation`, `chapter_sequence`, and `chapter_summary` chunks so the SLM absorbs authentic Gita vocabulary and calm spiritual Hinglish tone (*shanti*, *santosh*, *samatva*, *nishkama karma*) while relying strictly on RAG context for exact citations.
- **4-Bit NF4 QLoRA Default (`--mode qlora`)**: Defaults to `bits=4`, `quant_type="nf4"`, `double_quant=True`, `compute_dtype="auto"`, and `target_modules="all-linear"` (targeting Qwen3.5's 24 GatedDeltaNet + 8 GQA layers + SwiGLU MLPs uniformly). Includes fail-fast `bitsandbytes` device verification (`validate_quantization_support`) and seamless `--mode lora` fallback.
- **Bilingual Hinglish + Sanskrit Hybrid Retrieval**: Pre-romanizes Devanagari Hindi translations (`romanize_hindi`) at ingestion, folds Sanskrit diacritics (`fold_diacritics`), expands Hinglish concepts (*mann*, *shanti*, *fal*, *krodh*, *bhakti*), weights 8 BM25F fields, and optionally fuses cached `SentenceTransformer` embeddings via Reciprocal Rank Fusion (RRF).
- **Deterministic Post-Generation Verification (`verify_grounding`)**: Parses `GroundedAnswer` JSON (`from_raw_text` strips any stray `<think>` tags), detects and strips unretrieved citations, scores lexical/substring quote overlap across bilingual translations (`0.65 * precision + 0.35 * quote_overlap`), and enforces honest abstention (`grounded=false`) for out-of-scope queries.
- **Peaceful Hinglish Extractive Fallback**: Operates deterministically even without model weights loaded (`--no-model` / degraded startup), enabling zero-GPU retrieval + grounding verification and CI testing.
- **Production Microservice & Observability**: FastAPI + `ThreadPoolExecutor`, graceful drain shutdown, micro-batched inference with automatic OOM sequential backoff, Gunicorn single-worker config (`workers=1`), structured JSON logs, W3C trace propagation, and 9 `SLMMetrics` OpenTelemetry instruments.

---

## Project Directory Layout

```text
slm-gita-qa/
├── config/
│   ├── corpus_config.yaml          # gita/gita source authors (Swami Sivananda EN, Tejomayananda HI)
│   ├── generation_config.yaml      # Unsupervised CPT split ratios & 4 document perspective weights
│   ├── retrieval_config.yaml       # BM25F, optional SentenceTransformer dense RRF & grounding rules
│   └── train_config.yaml           # Qwen/Qwen3.5-4B + 4-bit QLoRA + all-linear + CPT hyperparams
├── data/
│   ├── raw/                        # Public-domain gita/gita JSON files & LICENSE
│   ├── corpus/
│   │   ├── gita_verses.jsonl       # 701 canonical normalized GitaVerse records (with hindi_romanized)
│   │   └── gita_chapters.jsonl     # 18 canonical GitaChapter metadata records
│   ├── train.jsonl                 # Unsupervised CPT training split (1,413 plain-text docs)
│   ├── val.jsonl                   # Held-out verse CPT validation split (171 docs)
│   └── test.jsonl                  # Held-out verse CPT test split (173 docs)
├── docs/
│   ├── README.md                   # Documentation hub & 4-step learning path
│   ├── solution_architecture.md    # End-to-end architecture, sequence diagrams & artifact layout
│   ├── design_decisions.md         # Engineering tradeoffs (CPT vs SFT, QLoRA default, grounding)
│   ├── llm_architecture_guide.md   # Qwen3.5 GatedDeltaNet+GQA, NF4 QLoRA, LoRA, padding & prefill/decode
│   ├── colab_training_guide.md     # Google Colab T4 + Google Drive CPT training & local handoff guide
│   └── parameters_reference.md     # Complete reference for configs, env vars, CLI/API flags & debugging
├── notebooks/
│   └── colab_train_cpt_qlora.ipynb # Ready-to-run Colab T4 QLoRA CPT notebook backed by Google Drive
├── scripts/
│   ├── ingest_corpus.py            # Download/normalize 701 Gita verses & Hinglish romanization
│   ├── generate_data.py            # Build verse-disjoint unsupervised CPT splits + external text blend
│   ├── train.py                    # Run Unsupervised CPT QLoRA/LoRA training pipeline
│   ├── evaluate.py                 # Evaluate CPT perplexity, Top-K retrieval & citation grounding
│   ├── ask.py                      # Single-query grounded Hinglish/English QA CLI
│   ├── serve.py                    # Launch FastAPI Uvicorn microservice
│   └── export_merged_model.py      # Merge trained LoRA adapter into standalone Hugging Face weights
├── src/slm_gita/
│   ├── core/                       # config.py (Settings), logging.py, telemetry.py (OTel)
│   ├── data/                       # schema.py, corpus.py, dataset.py, generator.py
│   ├── retrieval/                  # bm25.py (Hinglish BM25F), retriever.py (hybrid + cache + context)
│   ├── models/                     # model_loader.py (resolve_tuning_mode, NF4 QLoRA, all-linear PEFT)
│   ├── training/                   # trainer.py (GitaCPTTrainingPipeline), metrics.py
│   ├── inference/                  # verifier.py (verify_grounding), engine.py (GitaQAEngine), server.py
│   └── cli.py                      # Unified `slm-gita` Typer CLI + console entrypoints
├── tests/
│   ├── conftest.py                 # Shared fixtures & sample verses
│   ├── unit/                       # Unit tests across config, corpus, generator, retriever, verifier, trainer, metrics, engine, telemetry
│   ├── integration/                # FastAPI ASGI HTTP endpoint tests (test_server_integration.py)
│   └── load/locustfile.py          # Locust load benchmark (/api/v1/ask, /ask/batch, /retrieve, /health/live)
├── .env.example                    # Template environment variables
├── gunicorn.conf.py                # Production Gunicorn + UvicornWorker config (workers=1)
├── Makefile                        # Developer task automation
├── pyproject.toml                  # Package metadata, dependencies & tool config
└── uv.lock                         # Locked dependency graph
```

---

## Environment Setup (`uv`)

`slm-gita` targets **Python 3.12 (`>=3.12, <3.13`)** and uses [`uv`](https://docs.astral.sh/uv/) for deterministic installation.

```bash
# Install core runtime (includes PyTorch, Transformers, PEFT, TRL, bitsandbytes, sentence-transformers, FastAPI, OTel) + dev tools
uv sync --extra dev

# Linux NVIDIA CUDA GPU environments (adds CUDA extra):
uv sync --extra cuda --extra dev

# Verify Python, PyTorch, Transformers, PEFT, TRL, CUDA, and Apple Silicon MPS:
make check-hw
```

Alternatively, install editable via pip or inspect CLI entrypoints:

```bash
.venv/bin/slm-gita --help
```

Installed console entrypoints (`pyproject.toml`): `slm-gita`, `slm-gita-ingest`, `slm-gita-generate`, `slm-gita-train`, `slm-gita-evaluate`, `slm-gita-ask`, and `slm-gita-serve`.

---

## Configuration & `.env`

Copy `.env.example` to `.env` before customizing runtime or serving behavior:

```bash
cp .env.example .env
```

Key environment variables (`SLM_*`, `GUNICORN_*`, `OTEL_*`):

| Variable | `Settings` Default | `.env.example` | Purpose |
| :--- | :--- | :--- | :--- |
| `SLM_MODEL_ID` | `Qwen/Qwen3.5-4B` | `Qwen/Qwen3.5-4B` | Base Hugging Face model ID or local merged path |
| `SLM_ADAPTER_PATH` | `None` | Empty | CPT LoRA adapter path or parent directory (auto-resolves `<dir>/latest`) |
| `SLM_TUNING_MODE` | `qlora` | `qlora` | Default training quantization (`qlora` \| `lora` \| `8bit`) |
| `SLM_QLORA_BITS` | `4` | `4` | QLoRA precision (`4` or `8`) |
| `SLM_QLORA_QUANT_TYPE` | `nf4` | `nf4` | 4-bit storage quantization (`nf4` or `fp4`) |
| `SLM_RESPONSE_LANGUAGE` | `hinglish` | `hinglish` | Default answer voice (`hinglish` \| `english` \| `auto`) |
| `SLM_TOP_K` | `4` | `4` | Default verses retrieved per question |
| `SLM_MIN_RETRIEVAL_SCORE` | `0.15` | `0.15` | Scope threshold below which the engine abstains |
| `SLM_EMBEDDING_MODEL` | `None` (`none`) | `none` | Optional `SentenceTransformer` model ID for hybrid dense RRF |
| `SLM_EMBEDDING_WEIGHT` | `0.45` | `0.45` | Dense weight in hybrid fusion |
| `SLM_STRICT_CITATIONS` | `true` | `true` | Strip hallucinated citations in `verify_grounding()` |
| `SLM_MAX_NEW_TOKENS` | `512` | `512` | Maximum decoded tokens per answer |
| `SLM_LAZY_LOAD` | `false` | `false` | Skip startup model loading in API server |
| `GUNICORN_WORKERS` | `1` | `1` | Keep at `1` per GPU/MPS host to prevent duplicate model memory |

*(See [docs/parameters_reference.md](docs/parameters_reference.md) for the complete table of all environment variables, YAML keys, and CLI options.)*

---

## 1. Ingesting the Bilingual Bhagavad Gita Corpus

Ingests raw public-domain `gita/gita` JSON (`data/raw/`), extracts `Swami Sivananda` English + `Swami Tejomayananda` Hindi translations, transliterates Devanagari into Latin-script Hinglish via `romanize_hindi()`, and enriches philosophical themes:

```bash
# Using config/corpus_config.yaml (downloads data/raw/ automatically if missing)
.venv/bin/python scripts/ingest_corpus.py --config config/corpus_config.yaml

# Or using local data/raw/ offline:
.venv/bin/python scripts/ingest_corpus.py --config config/corpus_config.yaml --no_download
# Equivalently via CLI:
.venv/bin/slm-gita ingest --config config/corpus_config.yaml --no-download
```

Produces **`701` verses** in [data/corpus/gita_verses.jsonl](data/corpus/gita_verses.jsonl) and **`18` chapters** in [data/corpus/gita_chapters.jsonl](data/corpus/gita_chapters.jsonl):

```json
{
  "verse_id": "BG 1.1",
  "chapter": 1,
  "verse": 1,
  "chapter_title": "Arjuna Visada Yoga",
  "speaker": "Dhritarashtra",
  "translation": "Dhritarashtra said, \"What did my people and the sons of Pandu do...\"",
  "translator": "Swami Sivananda",
  "hindi_romanized": "dhritaraashtr ne kaha -- he sanjay! dharmabhoomi kurukshetr mein...",
  "themes": ["kurukshetra", "war_setting", "dialogue_opening", "dharma_duty"]
}
```

---

## 2. Generating Unsupervised CPT Splits

Builds verse-disjoint unsupervised `{"text": ...}` splits (`holdout_eval_verses=true`) across `verse_bilingual` (35%), `hinglish_contemplation` (35%), `chapter_sequence` (25%), and `chapter_summary` (5%):

```bash
.venv/bin/python scripts/generate_data.py --config config/generation_config.yaml

# Optionally blend your own raw .txt / .md / .jsonl spiritual Hinglish writings:
.venv/bin/python scripts/generate_data.py --config config/generation_config.yaml \
  --external_text_path path/to/my_hinglish_notes.md
```

Verified split sizes generated from the 701 canonical verses:
- `data/train.jsonl`: **1,413** plain-text CPT documents
- `data/val.jsonl`: **171** held-out validation documents
- `data/test.jsonl`: **173** held-out test documents

Sample document (`doc_type: "hinglish_contemplation"` in `data/train.jsonl`):

```json
{
  "text": "Jab bojh akela uthana mushkil lage, tab sab kuch Ishwar ke charnon mein saump dene se hriday halka aur bhay-mukt ho jaata hai.\n\nBhagavad Gita ke Adhyay 18 (Moksha Sanyaas Yoga) ke shlok [BG 18.68] mein Sri Krishna badi karuna aur shanti se samjhate hain: \"jo purush mujhase param prem (para bhakti) karke is param guhy jnyaan ka upadesh mere bhakton ko deta hai, vah ni:sandeh mujhe hee praapt hota hai.\"\n...",
  "doc_type": "hinglish_contemplation",
  "chapter": 18,
  "verse_ids": ["BG 18.68"],
  "language": "hinglish"
}
```

---

## 3. Running Unsupervised CPT Fine-Tuning (QLoRA Default)

Trains `Qwen/Qwen3.5-4B` using 4-bit NF4 QLoRA, `"all-linear"` PEFT targeting, `completion_only_loss=False`, `learning_rate=1.0e-4`, and `max_length=1024`:

```bash
# Default: Qwen/Qwen3.5-4B with 4-bit NF4 QLoRA (config/train_config.yaml)
make train-model

# Override base model (e.g. lighter 2B / 0.8B for faster Apple Silicon iteration):
.venv/bin/slm-gita train --config config/train_config.yaml \
  --model-id Qwen/Qwen3.5-2B \
  --description "Qwen3.5-2B unsupervised Hinglish CPT QLoRA"

# Fall back cleanly to full-precision FP16/BF16 LoRA if bitsandbytes is undesired:
.venv/bin/slm-gita train --config config/train_config.yaml --mode lora

# Warm-start a new run from the latest CPT adapter (preserves previous run):
.venv/bin/slm-gita train --config config/train_config.yaml \
  --init-adapter ./output/qwen-gita-cpt-qlora \
  --description "Stage 2 CPT on expanded Hinglish commentaries"

# Resume interrupted training exact step/optimizer state:
.venv/bin/slm-gita train --config config/train_config.yaml --resume-from-checkpoint true
```

Inspect all immutable run folders (`output/qwen-gita-cpt-qlora/runs/<run_id>/`) and check which adapter `latest` points to:

```bash
.venv/bin/slm-gita runs
```

> **Training on Google Colab (Free T4 GPU + Google Drive)**: Open [notebooks/colab_train_cpt_qlora.ipynb](notebooks/colab_train_cpt_qlora.ipynb) and follow [docs/colab_training_guide.md](docs/colab_training_guide.md) to keep `data/` and `output/` persisted on Google Drive and pull only the compact ~65 MB LoRA adapter back locally for inference.

---

## 4. Evaluating CPT Perplexity, Retrieval & Citation Grounding

### Zero-Weight Deterministic Evaluation (`--no_model`)

Tests the Hinglish+English retriever and post-generation `verify_grounding()` pipeline immediately without downloading LLM weights:

```bash
.venv/bin/python scripts/evaluate.py --no_model
```

Observed results on the built-in 8-query probe suite (7 in-domain Hinglish/English queries + 1 out-of-scope Kubernetes query):

| Suite | Metric | Observed Value (`--no_model`) |
| :--- | :--- | :---: |
| **Grounded Hinglish RAG** | `verified_rate` | **`1.0`** |
| **Grounded Hinglish RAG** | `grounding_rate` | **`0.875`** (7/8 grounded) |
| **Grounded Hinglish RAG** | `hallucinated_citation_rate` | **`0.0`** |
| **Grounded Hinglish RAG** | `avg_grounding_score` | **`1.0`** |
| **Grounded Hinglish RAG** | `hinglish_response_rate` | **`1.0`** |
| **Grounded Hinglish RAG** | `abstention_rate` | **`0.125`** (abstained on OOD query) |
| **Hinglish + English Retriever (Top-4)** | `hit_rate` (`Hit@4`) | **`1.0`** |
| **Hinglish + English Retriever (Top-4)** | `recall_at_k` (`Recall@4`) | **`0.5952`** |
| **Hinglish + English Retriever (Top-4)** | `mrr` | **`0.8333`** |

### Full Neural Model + CPT Adapter Evaluation

Once your QLoRA CPT adapter is trained, run full-sequence held-out perplexity on `data/test.jsonl` alongside neural generation + verification:

```bash
.venv/bin/python scripts/evaluate.py \
  --test_file ./data/test.jsonl \
  --model_id Qwen/Qwen3.5-4B \
  --adapter_path ./output/qwen-gita-cpt-qlora \
  --max_samples 100
```

---

## 5. Interactive Hinglish CLI (`ask` & `retrieve`)

Inspect BM25F / hybrid verse retrieval scores:

```bash
.venv/bin/slm-gita retrieve "Fal ki chinta kiye bina karm kaise kare aur mann ko shanti kaise mile?"
```

Ask a question directly via `scripts/ask.py` or `slm-gita ask`:

```bash
# Deterministic extractive grounded Hinglish response (no LLM download required):
.venv/bin/python scripts/ask.py --no_model \
  --question "Fal ki chinta kiye bina karm kaise kare aur mann ko shanti kaise mile?"

# With Qwen/Qwen3.5-4B + trained CPT LoRA adapter (auto-resolves latest symlink):
.venv/bin/slm-gita ask "Chanchal mann ko shant kaise kare?" \
  --adapter-path ./output/qwen-gita-cpt-qlora \
  --language hinglish \
  --top-k 4
```

Verified `--no_model` response excerpt (`[BG 5.12]` and `[BG 2.47]`, `grounding_score: 1.0`, `hallucinated_citations: []`):

```json
{
  "grounded": true,
  "language": "hinglish",
  "answer": "Shanti aur prem se samjhein — Bhagavad Gita ke [BG 5.12] (Adhyay 5: Karma Sanyasa Yoga) mein Sri Krishna humein margdarshan dete hain: \"yukt purush karmfal ka tyaag karke param shaanti ko praapt hota hai; aur ayukt purush phal mein aasakt hua kaamana ke dvaara bandhata hai.\" Saath hi [BG 2.47] mein bhi yahi pavitra bhav milta hai: \"karm karne maatr mein tumhara adhikaar hai? phal mein kabhee nahin...\"",
  "citations": [
    {
      "verse_id": "BG 5.12",
      "quote": "yukt purush karmfal ka tyaag karke param shaanti ko praapt hota hai; aur ayukt purush phal mein aasakt hua kaamana ke dvaara bandhata hai.",
      "relevance": "Matched query (bm25f, score=0.56)."
    },
    {
      "verse_id": "BG 2.47",
      "quote": "karm karne maatr mein tumhara adhikaar hai? phal mein kabhee nahin. tum karmfal ke hetu wale mat hona aur akarm mein bhi tumhari aasakti na ho.",
      "relevance": "Matched query (bm25f, score=0.55)."
    }
  ],
  "verification": {
    "is_verified": true,
    "hallucinated_citations": [],
    "citation_precision": 1.0,
    "grounding_score": 1.0
  },
  "fallback_used": true
}
```

---

## 6. Serving the FastAPI Microservice & OpenTelemetry

### Development & Production Startup

```bash
# Development server (auto-reload, reads .env)
make serve

# Production single-worker Gunicorn + UvicornWorker (gunicorn.conf.py, workers=1)
SLM_ADAPTER_PATH=./output/qwen-gita-cpt-qlora \
SLM_LOG_JSON=true \
make serve-prod
```

### Enabling OpenTelemetry + Jaeger Visualization

Start a local Jaeger all-in-one container accepting OTLP HTTP/protobuf on port `4318`:

```bash
docker run --rm --name jaeger \
  -p 16686:16686 \
  -p 4318:4318 \
  jaegertracing/jaeger:latest
```

Run the API with OTLP export enabled (`make serve-otel`):

```bash
SLM_OTEL_EXPORTER=otlp \
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 \
SLM_ADAPTER_PATH=./output/qwen-gita-cpt-qlora \
.venv/bin/python scripts/serve.py --port 8000
```

Open **`http://localhost:16686`** to trace spans across `HTTP POST /api/v1/ask` -> `slm.gita.ask` -> `slm.gita.retrieve` -> `slm.gita.generate`.

### HTTP Endpoint Examples (`curl`)

```bash
# 1. Health & Readiness probes
curl -s http://localhost:8000/health/live
curl -s http://localhost:8000/health/ready

# 2. Canonical single-verse lookup
curl -s http://localhost:8000/api/v1/verses/BG%202.47 | python -m json.tool

# 3. Inspect retrieval hits only (no LLM generation)
curl -s -X POST http://localhost:8000/api/v1/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "mann ko shanti kaise mile", "top_k": 3}' | python -m json.tool

# 4. Ask a grounded Hinglish spiritual question
curl -s -X POST http://localhost:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Fal ki chinta kiye bina karm kaise kare?", "top_k": 4, "language": "hinglish", "include_sources": true}' | python -m json.tool

# 5. Micro-batched endpoint (up to 20 questions, MPS batch_size=2 + OOM backoff)
curl -s -X POST http://localhost:8000/api/v1/ask/batch \
  -H "Content-Type: application/json" \
  -d '{"questions": ["Mann ko shant kaise kare?", "Aatma amar kyun hai?"], "top_k": 3, "language": "hinglish"}' | python -m json.tool
```

---

## 7. Exporting Merged Weights

Fold trained CPT LoRA weights cleanly back into the base Hugging Face model (`PeftModel.merge_and_unload()`) for vLLM, llama.cpp conversion, or zero-PEFT deployment:

```bash
.venv/bin/python scripts/export_merged_model.py \
  --base_model Qwen/Qwen3.5-4B \
  --adapter_path ./output/qwen-gita-cpt-qlora \
  --output_dir ./models/qwen-gita-cpt-merged
```

*(Or simply `make export-model`.)*

---

## 8. Testing, Linting & Load Benchmarking

```bash
# Run full unit + FastAPI ASGI integration test suite with coverage report
make test

# Run Ruff lint & formatting checks
make lint

# Run headless 50-user Locust load benchmark (requires server running on localhost:8000)
make load-test-headless
```
