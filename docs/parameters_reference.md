# Parameters, Configuration & Operational Reference (`slm-gita`)

Complete specification of all YAML configurations, environment variables, CLI/script flags, model/QLoRA/LoRA/CPT hyperparameters, retrieval weights, schemas, evaluation metrics, OpenTelemetry settings, and troubleshooting playbooks in **`slm-gita`**.

---

## 1. Corpus Ingestion Configuration (`config/corpus_config.yaml`)

Controls how public-domain Bhagavad Gita datasets (`gita/gita`, Unlicense) or custom datasets are normalized into `data/corpus/gita_verses.jsonl` and `data/corpus/gita_chapters.jsonl`.

| YAML Path / Flag | Default | Valid Range / Values | Purpose |
| :--- | :--- | :--- | :--- |
| `source.raw_dir` / `--raw-dir` | `"./data/raw"` | Directory path | Stores downloaded `chapters.json`, `verse.json`, `translation.json`, `authors.json`, `languages.json`, `LICENSE` |
| `source.base_url` | `"https://raw.githubusercontent.com/gita/gita/main/data"` | HTTP base URL | Remote mirror used when `raw_dir` files are missing and `--download` is active |
| `source.primary_author` / `--primary-author` | `"Swami Sivananda"` | Author name in `translation.json` | Preferred canonical English verse translation |
| `source.secondary_authors` | `["Swami Gambirananda", "Dr. S. Sankaranarayan"]` | List of author strings | Additional English translations stored in `alt_translations` (used by BM25F & quote verification) |
| `source.hindi_author` / `--hindi-author` | `"Swami Tejomayananda"` | Hindi author string | Primary Hindi verse meaning (auto-romanized via `romanize_hindi()` into `hindi_romanized`) |
| `source.hindi_fallbacks` | `["Swami Ramsukhdas"]` | List of Hindi author strings | Fallback Hindi commentator if primary is absent for a verse |
| `output.verses_path` / `--verses-path` | `"./data/corpus/gita_verses.jsonl"` | File path | Canonical 701-verse JSONL output |
| `output.chapters_path` / `--chapters-path` | `"./data/corpus/gita_chapters.jsonl"` | File path | 18-chapter metadata JSONL output |
| `--input-path` (`-i`) | `None` | `.jsonl` / `.json` / `.csv` | Bypass `gita/gita` JSON and ingest a custom structured verse file |
| `--no-download` / `--no_download` | `False` (`--download` in CLI) | Boolean flag | Fail cleanly if local `raw_dir` is incomplete instead of fetching over network |

---

## 2. Unsupervised CPT Data Generation (`config/generation_config.yaml`)

Controls `GitaCPTCorpusGenerator` (`slm-gita generate` / `scripts/generate_data.py`), producing plain `{"text": ...}` documents (no supervised Q/A pairs) into `train.jsonl`, `val.jsonl`, and `test.jsonl`.

### 2.1 Dataset Section

| YAML Path / Flag | Default | Valid Range | Purpose |
| :--- | :--- | :--- | :--- |
| `dataset.corpus_path` | `"./data/corpus/gita_verses.jsonl"` | JSONL path | Canonical `GitaVerse` input |
| `dataset.chapters_path` | `"./data/corpus/gita_chapters.jsonl"` | JSONL path | Canonical `GitaChapter` input |
| `dataset.output_dir` (`-o`) | `"./data"` | Directory | Destination for `train.jsonl`, `val.jsonl`, `test.jsonl` |
| `dataset.val_split` | `0.10` | `0.0`–`0.5` | Fraction of verses & chapter summaries reserved for validation perplexity |
| `dataset.test_split` | `0.10` | `0.0`–`0.5` | Fraction reserved for held-out test perplexity evaluation |
| `dataset.seed` | `42` | Integer | PRNG seed for deterministic split partitioning and contemplation phrasing |
| `dataset.window_size` | `3` | `>= 2` | Adjacent verses per `chapter_sequence` sliding chunk (`step = max(1, window_size - 1)`) |
| `dataset.holdout_eval_verses` | `true` | Boolean (`--no-holdout-verses` disables) | Ensures zero verse overlap across `train`, `validation`, and `test` splits |
| `dataset.external_text_path` / `--external-text` | `null` | `.txt`, `.md`, `.jsonl`, `.json`, `.csv` | Optional additional spiritual Hinglish/English corpus blended into CPT splits (plain text auto-chunked at `1400` chars) |

### 2.2 CPT Document Distribution Section

Any style with ratio `<= 0` is omitted; all positive entries generate documents deduplicated cross-split via `normalize_text_for_dedup()`.

| YAML Key | Default | Generated Document Type (`doc_type`) | Content |
| :--- | :---: | :--- | :--- |
| `distribution.verse_bilingual_ratio` | `0.35` | `"verse_bilingual"` | Canonical `[BG c.v]`, speaker, Sanskrit, transliteration, English translation, romanized Hinglish *bhavarth*, and themes |
| `distribution.hinglish_contemplation_ratio` | `0.35` | `"hinglish_contemplation"` | Theme-anchored peaceful Hinglish spiritual reflection grounded in the verse's Hindi/English meaning |
| `distribution.chapter_sequence_ratio` | `0.25` | `"chapter_sequence"` | Overlapping 3-verse narrative window within a chapter |
| `distribution.chapter_summary_ratio` | `0.05` | `"chapter_summary"` | Chapter title, Sanskrit/transliterated heading, meaning, and narrative summary |

*(Default 701 verses + 18 chapters with `seed=42`, `val_split=0.10`, `test_split=0.10`, `holdout_eval_verses=true` produces `1,413` train / `171` validation / `173` test documents.)*

---

## 3. Hybrid Retrieval & Grounding Configuration (`config/retrieval_config.yaml` & `SLM_*`)

### 3.1 Retrieval & Grounding Parameters

| YAML Key | Env Variable (`Settings`) | Default | Notes |
| :--- | :--- | :--- | :--- |
| `retrieval.corpus_path` | `SLM_CORPUS_PATH` | `data/corpus/gita_verses.jsonl` | Canonical verse JSONL loaded at retriever startup |
| `retrieval.chapters_path` | `SLM_CHAPTERS_PATH` | `data/corpus/gita_chapters.jsonl` | Chapter metadata JSONL |
| `retrieval.top_k` | `SLM_TOP_K` | `4` | Default top-K passages passed into generation context (`1–10` in API `/ask`, `1–20` in `/retrieve`) |
| `retrieval.min_retrieval_score` | `SLM_MIN_RETRIEVAL_SCORE` | `0.15` | Scope floor (`is_in_scope()`); triggers gentle abstention (`grounded=false`) when `top1.score < 0.15` |
| `retrieval.bm25_k1` | — | `1.5` | BM25F term-frequency saturation parameter |
| `retrieval.bm25_b` | — | `0.75` | BM25F average field length normalization factor |
| `retrieval.embedding_model` | `SLM_EMBEDDING_MODEL` | `"none"` (`None`) | Optional `SentenceTransformer` model ID (e.g., `BAAI/bge-small-en-v1.5`) or `"none"` for fast lexical BM25F-only |
| `retrieval.embedding_weight` | `SLM_EMBEDDING_WEIGHT` | `0.45` | Dense weight $w$ in hybrid score blend & RRF when `embedding_model` is enabled |
| `retrieval.index_cache_dir` | — | `./data/index` | Disk `.npy` embedding cache keyed by SHA-256 of corpus + model name |
| `grounding.response_language` | `SLM_RESPONSE_LANGUAGE` | `"hinglish"` | `"hinglish"` (peaceful Hinglish), `"english"`, or `"auto"` (`is_hinglish_text` query detection) |
| `grounding.strict_citations` | `SLM_STRICT_CITATIONS` | `true` | Strip hallucinated citations not in retrieved verses inside `verify_grounding()` |
| `grounding.min_quote_overlap` | — | `0.25` | Minimum lexical word overlap (`compute_quote_overlap`) required for citation quotes to verify |
| `grounding.strip_hallucinated_citations` | — | `true` | Remove unretrieved verse IDs and promote valid inline `[BG c.v]` citations |

### 3.2 BM25F Field Weights (`slm_gita/retrieval/bm25.py`)

| Indexed `GitaVerse` Field | Weight | Role |
| :--- | :---: | :--- |
| `translation` | `3.0` | Canonical English translation |
| `themes` | `2.5` | Space-separated philosophical tags |
| `hindi_romanized` | `2.2` | Hinglish *bhavarth* transliterated from Swami Tejomayananda |
| `alt_translations` | `1.5` | Secondary English translations |
| `word_meanings` | `1.3` | Word-by-word Sanskrit glossary |
| `chapter_title` | `1.2` | English + Sanskrit transliterated chapter title |
| `transliteration` | `1.0` | IAST romanized Sanskrit verse (diacritic-folded) |
| `speaker` | `0.8` | Dialogue speaker (`Sri Krishna`, `Arjuna`, `Sanjaya`, `Dhritarashtra`) |

**Retrieval Scoring Formulas:**
- Normalized BM25F: $\text{norm} = \frac{\text{raw}}{\text{raw} + 5.0} \in [0, 1)$
- Explicit verse citation in query (e.g. `BG 2.47`): $\min(1.0, 0.95 + 0.05 \times \text{rank\_bonus})$ (`match_reason = "explicit_citation"`)
- Hybrid dense + BM25F: $\min\big(0.94, (1 - w)\cdot b + w \cdot d + 0.15 \cdot [15(\frac{1-w}{60+r_{\text{bm25}}} + \frac{w}{60+r_{\text{dense}}})]\big)$
- Chapter mention boost (`chapter 2`, `adhyay 12`): $+0.12$ (capped at `0.94`).
- Prompt context truncation cap: `GitaRetriever.format_context(max_chars=3600)`.

---

## 4. Model, QLoRA (Default), LoRA & Unsupervised CPT Training (`config/train_config.yaml`)

### 4.1 Model & Quantization Precedence

Quantization resolution order implemented in `resolve_tuning_mode()` & `resolve_quantization_settings_from_config()`:

```text
1. Explicit boolean flags (--4bit / --use_4bit / --8bit / --use_8bit)
2. Explicit mode selector (--mode / --tuning_mode / YAML model.tuning_mode / --qlora-bits)
3. Global environment / Settings default ("qlora", 4-bit NF4, double_quant=True, compute_dtype="auto")
```

Passing conflicting flags (e.g. `--use-4bit` and `--use-8bit` together) raises a `ValueError`. If QLoRA is requested without a compatible `bitsandbytes` device, `validate_quantization_support()` fails fast and suggests `--mode lora` or `uv sync --extra cuda`.

### 4.2 Model, QLoRA & LoRA Parameters

| YAML Path / CLI / Env | Default | Options / Type | Description |
| :--- | :--- | :--- | :--- |
| `model.model_id` / `--model-id` / `SLM_MODEL_ID` | `"Qwen/Qwen3.5-4B"` | HuggingFace ID or local path | Primary base model; alternatives configured: `Qwen/Qwen3.5-2B`, `0.8B`, `9B`, `Qwen/Qwen2.5-3B-Instruct`, `1.5B-Instruct` |
| `SLM_MODEL_REVISION` | `None` | Git SHA / branch / tag | Optional pinned HF revision in `GitaQAEngine` |
| `SLM_ADAPTER_PATH` | `None` | Directory or parent dir | Loaded automatically in `serve` / inference; supports `<dir>/latest` symlink resolution |
| `model.trust_remote_code` | `true` | Boolean | Passed to `AutoTokenizer` / `AutoModelForCausalLM` |
| `model.tuning_mode` / `--mode` / `SLM_TUNING_MODE` | `"qlora"` | `"qlora"` \| `"lora"` \| `"8bit"` | `"qlora"` uses 4-bit NF4 by default; `"lora"` loads full FP16/BF16/FP32 base |
| `qlora.bits` / `--qlora-bits` / `SLM_QLORA_BITS` | `4` | `4` \| `8` | Quantization bit-width in QLoRA mode |
| `qlora.quant_type` / `--quant-type` / `SLM_QLORA_QUANT_TYPE` | `"nf4"` | `"nf4"` \| `"fp4"` | 4-bit storage datatype (`nf4` recommended for Gaussian weights) |
| `qlora.double_quant` / `--double-quant` / `SLM_QLORA_DOUBLE_QUANT` | `true` | Boolean | Quantizes blockwise quantization constants (saves ~0.37 bits/param) |
| `qlora.compute_dtype` / `--compute-dtype` / `SLM_QLORA_COMPUTE_DTYPE` | `"auto"` | `"auto"` \| `"bfloat16"` \| `"float16"` \| `"float32"` | Active computation dtype (`auto` picks `bf16` on Ampere+ CUDA, `fp16` on MPS/older CUDA, `fp32` on CPU) |
| `lora.r` / `--lora-r` | `16` | Positive int (`8–64`) | Low-rank decomposition rank $r$ |
| `lora.lora_alpha` | `32` | Positive int | LoRA scaling factor ($\alpha / r = 2.0$) |
| `lora.lora_dropout` | `0.05` | Float (`0.0–0.2`) | Dropout across LoRA branches |
| `lora.target_modules` | `"all-linear"` | `"all-linear"` or module list | Required for Qwen3.5 `3:1` GatedDeltaNet + GQA hybrid layers |

### 4.3 Unsupervised CPT Training Hyperparameters (`training.*`)

| YAML Key / CLI Flag | Default | Description |
| :--- | :--- | :--- |
| `training.dataset_text_field` | `"text"` | Text column consumed by `SFTTrainer` (validated non-empty string per record) |
| `completion_only_loss` (hardcoded in `trainer.py`) | `False` | **Always disabled** in CPT so loss applies to full text sequences |
| `prediction_loss_only` | `True` | Eval loop retains loss scalar cleanly without gathering logits across vocab `248320` |
| `training.packing` / `--packing` | `false` | Optional example packing (`false` keeps discrete verse/contemplation boundaries clean) |
| `training.num_train_epochs` / `--epochs` | `2` | Passes over `data/train.jsonl` |
| `training.per_device_train_batch_size` / `--batch-size` | `1` | Micro-batch size per device step |
| `training.per_device_eval_batch_size` | `1` | Eval batch size |
| `training.gradient_accumulation_steps` / `--grad-accum` | `16` | Optimizer updates every 16 micro-batches (effective batch = `16` docs) |
| `training.learning_rate` / `--learning-rate` (`--lr`) | `1.0e-4` | AdamW peak LR (`optim="adamw_torch"`), conservative to preserve JSON/ChatML skills |
| `training.warmup_ratio` | `0.05` | Linear warmup fraction |
| `training.weight_decay` | `0.01` | Weight decay regularization |
| `training.max_length` / `--max-length` | `1024` | Token truncation length during CPT |
| `training.gradient_checkpointing` | `true` (`auto` True on CUDA/MPS) | Non-reentrant activation checkpointing (`use_reentrant=False`, `use_cache=False`, `enable_input_require_grads()`) |
| `torch_empty_cache_steps` *(MPS auto)* | `10` | Empties MPS allocator slab caches every 10 steps (`dataloader_pin_memory=False`) |
| `training.logging_steps` | `10` | Step interval for training metrics |
| `training.eval_steps` | `50` | Validation loss & checkpoint evaluation step cadence |
| `training.save_total_limit` | `2` | Keeps at most 2 intermediate `checkpoint-*` folders |
| `training.load_best_model_at_end` | `true` | Restores checkpoint with lowest validation `loss` |
| `training.output_dir` / `--output-dir` | `"./output/qwen-gita-cpt-qlora"` | Root artifact directory |
| `training.versioned` / `--versioned` | `true` | Writes immutable `runs/<run_id>/` + atomic `latest` symlink (falls back to `latest_run.txt` on Drive FUSE) |
| `training.description` / `--description` (`-D`) | String | Human note persisted in `run_metadata.json` and `slm-gita runs` |
| `training.init_adapter_path` / `--init-adapter` (`-a`) | `null` | Warm-start trainable LoRA weights from a prior adapter (e.g. `./output/qwen-gita-cpt-qlora` -> resolves `latest`) into a **new** run |
| `training.resume_from_checkpoint` / `--resume-from-checkpoint` (`-r`) | `null` | Restore exact optimizer/scheduler/step state (`true`, run dir, or `checkpoint-*`) |

---

## 5. Inference, Server, Gunicorn & Logging Reference

### 5.1 Inference & Engine Parameters (`GitaQAEngine` & `SLM_*`)

| Env Var / Engine Arg | Default | Description |
| :--- | :--- | :--- |
| `SLM_MAX_NEW_TOKENS` | `512` | Max tokens generated per question |
| `SLM_TEMPERATURE` | `0.01` | Sampling temperature (`> 0` uses `do_sample=True`; `<= 0` greedy decoding) |
| `SLM_TOP_P` | `0.95` | Nucleus sampling threshold |
| `SLM_INFERENCE_USE_4BIT` / `--4bit` / `--use_4bit` | `false` | Load inference/eval base model in 4-bit NF4 (~2.5 GiB for 4B model, useful on 15 GiB T4 or 16 GiB M5) |
| `enable_thinking` *(Engine arg)* | `False` | Passed to `apply_chat_template()` to suppress `<think>...</think>` reasoning preambles |
| Prompt `max_length` *(Engine)* | `1536` | Input prompt truncation window (System prompt + Question + Retrieved Passages) |
| `default_batch_size` *(Engine)* | `2` (MPS) / `8` (CUDA & CPU) | Chunk size inside `ask_batch()`, with automatic sequential retry on OOM |

### 5.2 FastAPI, Gunicorn & Logging Environment Variables

| Variable | `Settings` Default | `.env.example` Value | Purpose |
| :--- | :--- | :--- | :--- |
| `SLM_CORS_ORIGINS` | `["http://localhost:3000"]` | `http://localhost:3000` | Comma-separated allowed CORS origins |
| `SLM_API_KEY` | `None` | `changeme` | Configured API key string if wired in deployment gateway |
| `SLM_LAZY_LOAD` | `false` | `false` | `true` skips eager engine loading at FastAPI startup (retriever still loads; `/health/ready` returns `503` while unloaded) |
| `SLM_INFERENCE_THREADS` | `2` | `1` | `ThreadPoolExecutor` worker count running synchronous PyTorch generation off the asyncio event loop |
| `SLM_DRAIN_SECONDS` | `10` | `10` | Graceful shutdown wait before releasing engine & telemetry |
| `GUNICORN_WORKERS` | `1` | `1` | Worker process count in `gunicorn.conf.py` (**keep `1` per GPU/MPS host**) |
| `GUNICORN_PORT` | `8000` | `8000` | HTTP bind port (`0.0.0.0:$GUNICORN_PORT`) |
| `GUNICORN_TIMEOUT` | `120` | `120` | Worker timeout (seconds; `graceful_timeout = SLM_DRAIN_SECONDS + 5`) |
| `SLM_LOG_LEVEL` | `"INFO"` | `INFO` | Root Python log level |
| `SLM_LOG_JSON` | `None` *(auto TTY)* | `# SLM_LOG_JSON=true` | Force structured JSON logs (`true`) or human formatter (`false`); `None` auto-selects JSON when non-TTY |

### 5.3 HTTP Microservice Endpoints (`slm_gita/inference/server.py`)

| Method & Path | Request Schema / Bounds | Response Schema | Notes |
| :--- | :--- | :--- | :--- |
| `GET /` | — | JSON service info | Reports `training_mode="unsupervised_cpt"`, `response_language`, `engine_loaded`, `corpus_verses` |
| `GET /health/live` | — | `{"status": "alive"}` | Process liveness probe |
| `GET /health/ready` | — | `200` or `503` | Ready iff `app.state.engine` is initialized |
| `GET /health` | — | `{"status": "healthy"}` | Legacy probe (hidden from OpenAPI) |
| `GET /api/v1/verses/{verse_id}` | Path param (e.g. `2.47` or `BG 2.47`) | `{success, verse}` | Canonical verse lookup without generation |
| `POST /api/v1/retrieve` | `RetrieveRequest`: `query` (1–1000 chars), `top_k` (1–20), `chapter` (1–18), `speaker` | `RetrieveResponse` | Inspect hybrid retriever hits & scores only |
| `POST /api/v1/ask` | `AskRequest`: `question` (1–1000 chars), `top_k` (1–10), `chapter` (1–18), `speaker`, `language` (`hinglish`/`english`/`auto`), `include_sources` (`true`) | `AskResponse` | Grounded response, `[BG c.v]` citations, `verification`, optional `sources`, `latency_ms`, `fallback_used` |
| `POST /api/v1/ask/batch` | `BatchAskRequest`: `questions` (`1–20` items, each 1–1000 chars), `top_k` (1–10), `language`, `include_sources` | `BatchAskResponse` | Micro-batched generation + per-item citation verification |

---

## 6. CLI Entrypoints & Utility Scripts

All commands are exposed via both Typer (`slm-gita <subcommand>`) / standalone console scripts (`pyproject.toml`) and direct `scripts/*.py` scripts (`Makefile`):

| Workflow Step | Typer CLI (`slm-gita ...`) | Direct Script | Makefile Target |
| :--- | :--- | :--- | :--- |
| Ingest canonical corpus | `slm-gita ingest --config config/corpus_config.yaml` | `scripts/ingest_corpus.py --config config/corpus_config.yaml` | `make ingest-corpus` |
| Build CPT splits | `slm-gita generate --config config/generation_config.yaml` | `scripts/generate_data.py --config config/generation_config.yaml` | `make generate-data-config` |
| Test retrieval | `slm-gita retrieve "mann ko shanti"` | — | `make retrieve QUESTION="..."` |
| Train (QLoRA CPT default) | `slm-gita train --config config/train_config.yaml` | `scripts/train.py --config config/train_config.yaml` | `make train-model` / `make train-qlora` |
| List run registry | `slm-gita runs` | — | `make list-runs` |
| Evaluate CPT + RAG | `slm-gita evaluate --no-model` (or `--adapter-path ... --4bit`) | `scripts/evaluate.py --no_model` (or `--use_4bit`) | `make evaluate` |
| Ask interactive query | `slm-gita ask "Fal ki chinta..."` (optional `--4bit`) | `scripts/ask.py --no_model -q "..."` (or `--use_4bit`) | `make ask QUESTION="..."` |
| Export merged HF weights | — | `scripts/export_merged_model.py --adapter_path ./output/qwen-gita-cpt-qlora --output_dir ./models/qwen-gita-cpt-merged` | `make export-model` |
| Serve HTTP API | `slm-gita serve --port 8000` | `scripts/serve.py --port 8000` | `make serve` / `make serve-prod` |

---

## 7. OpenTelemetry Observability Configuration (`slm_gita/core/telemetry.py`)

### 7.1 Environment Variables

| Variable | Default | Options | Purpose |
| :--- | :--- | :--- | :--- |
| `SLM_ENVIRONMENT` / `DEPLOYMENT_ENVIRONMENT` | `"development"` | String | Sets `deployment.environment.name` resource attribute |
| `SLM_OTEL_ENABLED` | `"true"` | `"true"` / `"false"` | Master toggle for TracerProvider & MeterProvider |
| `OTEL_SERVICE_NAME` / `SLM_OTEL_SERVICE_NAME` | `"slm-gita"` | String | Sets OpenTelemetry `service.name` |
| `SLM_OTEL_EXPORTER` | Auto (`"otlp"` if endpoint set else `"none"`) | `"otlp"` \| `"console"` \| `"none"` | Trace & metric destination |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `None` | e.g. `http://localhost:4318` or `:4317` | OTLP collector URL (HTTP auto-appends `/v1/traces`, `/v1/metrics`) |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `"http/protobuf"` | `"http/protobuf"` \| `"grpc"` | OTLP wire protocol |
| `SLM_OTEL_TRACE_SAMPLE_RATE` | `1.0` | `0.0`–`1.0` (clamped) | Parent-based trace ratio sampler |
| `SLM_OTEL_METRIC_EXPORT_INTERVAL_MS` | `15000` | Int (ms) | `PeriodicExportingMetricReader` flush interval |
| `SLM_OTEL_EXCLUDED_URLS` | `"/health,/health/live,/health/ready"` | Comma-separated regex/paths | Filtered from FastAPI auto-instrumentation spans |

### 7.2 Metric Instruments (`SLMMetrics`)

| Instrument Name | Type | Unit | Key Attributes |
| :--- | :--- | :--- | :--- |
| `slm.inference.requests` | Counter | `{request}` | `operation` (`single`/`batch`), `mode` (`model`/`fallback`), `status`, `grounded` |
| `slm.inference.duration` | Histogram (`[1..30000]` ms) | `ms` | `operation`, `mode` |
| `slm.retrieval.duration` | Histogram | `ms` | `mode` (`bm25f` / `hybrid`) |
| `slm.inference.batch_size` | Histogram | `{item}` | `mode` |
| `slm.inference.tokens.input` | Counter | `{token}` | `operation` |
| `slm.inference.tokens.output` | Counter | `{token}` | `operation` |
| `slm.inference.fallback.total` | Counter | `{call}` | `reason` (`model_unloaded` / `parse_error`) |
| `slm.grounding.hallucinations` | Counter | `{citation}` | `operation` |
| `slm.engine.ready` | UpDownCounter | `{state}` | `+1` when model ready, `-1` on shutdown |

---

## 8. Evaluation Metric Definitions (`slm_gita/training/metrics.py`)

| Report Class | Metric Key | Mathematical / Algorithmic Definition |
| :--- | :--- | :--- |
| `CPTMetricsReport` | `mean_loss` | Token-weighted causal LM cross-entropy $\frac{\sum \ell_d w_d}{\sum w_d}$ ($w_d = T_d - 1$) |
| `CPTMetricsReport` | `perplexity` | $\exp(\min(\text{mean\_loss}, 20.0))$ |
| `GroundedRAGMetricsReport` | `verified_rate` | Fraction of queries with `verification.is_verified == True` |
| `GroundedRAGMetricsReport` | `grounding_rate` | Fraction of queries returning `grounded == True` |
| `GroundedRAGMetricsReport` | `hallucinated_citation_rate` | Fraction of responses where any citation fell outside retrieved passages |
| `GroundedRAGMetricsReport` | `avg_grounding_score` | Mean of $0.65 \times \text{citation\_precision} + 0.35 \times \overline{\text{quote\_overlap}}$ |
| `GroundedRAGMetricsReport` | `hinglish_response_rate` | Fraction detected as Hinglish via `is_hinglish_text()` ($\ge 2$ markers from `_HINGLISH_MARKERS`) |
| `GroundedRAGMetricsReport` | `abstention_rate` | Fraction returning `grounded == False` (out-of-scope safety) |
| `RetrievalMetricsReport` | `hit_rate` | Fraction of in-domain queries with $\ge 1$ expected verse in Top-K |
| `RetrievalMetricsReport` | `recall_at_k` | Mean $\frac{\|\text{Retrieved}_{[:K]} \cap \text{Expected}\|}{\|\text{Expected}\|}$ |
| `RetrievalMetricsReport` | `mrr` | Mean Reciprocal Rank $\frac{1}{\text{rank}_1}$ of the first expected verse |

---

## 9. Troubleshooting & Performance Playbooks

### 1. `bitsandbytes` Missing or Unsupported on Apple Silicon MPS / Linux
- **Symptom**: `ImportError` or `RuntimeError` from `validate_quantization_support()` during `slm-gita train`.
- **Fix**:
  - For Apple Silicon MPS: verify `bitsandbytes >= 0.50.2` is installed in the active `.venv` (`uv sync` installs it cleanly), or temporarily run full-precision LoRA via:
    `slm-gita train --config config/train_config.yaml --mode lora`
  - For Linux NVIDIA GPU: install CUDA extras via `uv sync --extra cuda --extra dev`.

### 2. Out-of-Memory (OOM) During Training or Batched Serving
- **Training OOM**: Keep `per_device_train_batch_size: 1`, verify `gradient_checkpointing: true`, lower `max_length` from `1024` to `768`, or step down base model size (`--model-id Qwen/Qwen3.5-2B` or `Qwen/Qwen3.5-0.8B`).
- **Batch Inference OOM**: `ask_batch()` automatically falls back to `batch_size = 1` on OOM, and defaults to `batch_size = 2` on MPS. Ensure `GUNICORN_WORKERS=1` (`gunicorn.conf.py`) so model weights are never duplicated across worker processes.

### 3. Model Truncates Before Finishing JSON (`parse_error` Fallbacks Increasing)
- **Cause**: Enabling reasoning traces (`enable_thinking=True`) or lowering `max_new_tokens` too aggressively consumes tokens before closing JSON braces.
- **Fix**: Keep `GitaQAEngine(enable_thinking=False)` (default) and `SLM_MAX_NEW_TOKENS >= 512`.

### 4. Valid Hinglish Queries Miss Relevant Verses or Abstain (`grounded=false`)
- **Checklist**:
  1. Run `slm-gita retrieve "<query>" --top-k 6` to inspect raw BM25F/hybrid scores.
  2. Verify `data/corpus/gita_verses.jsonl` contains `hindi_romanized` (`make ingest-corpus`).
  3. Enable dense semantic fusion for colloquial phrasing by setting `SLM_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` (or a multilingual `SentenceTransformer`).
  4. Adjust `SLM_MIN_RETRIEVAL_SCORE` carefully (default `0.15`; lowering below `0.10` raises false positives on non-Gita queries).

### 5. Validation Perplexity Does Not Improve During CPT
- Check `make list-runs` (`slm-gita runs`) to verify train/eval loss progression.
- Increase `--epochs 3` or enrich `data/` by supplying custom domain Hinglish texts via `--external-text path/to/notes.txt`, then run a warm-started stage via `--init-adapter ./output/qwen-gita-cpt-qlora`.
