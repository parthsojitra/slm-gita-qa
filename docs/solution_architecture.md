# Solution Architecture (`slm-gita`)

`slm-gita` is an end-to-end **Retrieval-Augmented Generation (RAG) and Unsupervised Continued Pre-Training (CPT) platform** built to answer Bhagavad Gita questions in warm, peaceful **Hinglish** (and English) with deterministic **verse citations** (`[BG chapter.verse]`) and post-generation **grounding verification**.

Rather than relying on supervised Q&A fine-tuning (SFT) or memorizing answers into parametric weights, the architecture enforces a strict separation between **corpus knowledge + peaceful Hinglish tone adaptation** (via unsupervised CPT) and **factual verse retrieval + deterministic verification** (via hybrid search + quote checking).

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline Data & Unsupervised CPT Plane"]
        RAW["gita/gita Public-Domain JSON\n(701 Verses, 18 Chapters)"] -->|"ingest_corpus()\n+ romanize_hindi()\n+ infer_verse_themes()"| CORPUS["data/corpus/gita_verses.jsonl\n+ data/corpus/gita_chapters.jsonl"]
        CORPUS -->|"GitaCPTCorpusGenerator\n(verse-disjoint split + dedup)"| SPLITS["data/cpt_{train,val,test}.jsonl\n(Plain-text {'text': ...} docs)"]
        EXT["Optional External Hinglish / Sanskrit\n(.jsonl, .json, .csv, .txt, .md)"] -.->|"blend_cpt_splits()"| SPLITS
        SPLITS -->|"GitaCPTTrainingPipeline\n(QLoRA 4-bit NF4 default,\ncompletion_only_loss=False)"| ARTIFACTS["output/qwen-gita-cpt-qlora/\nruns/<run_id>/ + latest symlink"]
    end

    subgraph Online["Online Serving & Grounding Plane"]
        CLIENT["Client / CLI (slm-gita ask)\n/ REST Caller"] -->|"HTTP POST /api/v1/ask\n(X-Request-ID, traceparent)"| API["FastAPI App\n(Request ID + OTel Middleware)"]
        API -->|"run_in_executor_with_context()"| POOL["ThreadPoolExecutor\n(Inference Thread Pool)"]
        POOL -->|"retrieve(top_k, chapter, speaker)"| RET["GitaRetriever\n(Explicit Ref + BM25F +\nOptional Dense RRF)"]
        CORPUS -->|"Indexed at Startup"| RET
        RET -->|"Top-K Canonical Verses\n(<= 3600 chars context)"| ENGINE["GitaQAEngine\n(Qwen3.5 + CPT Adapter\nOR Extractive Fallback)"]
        ARTIFACTS -.->|"Loaded via latest symlink"| ENGINE
        ENGINE -->|"Raw JSON\n(enable_thinking=False)"| VERIFIER["verify_grounding()\n(Citation Check +\nBilingual Quote Overlap)"]
        VERIFIER -->|"Verified GroundedAnswer\n+ GroundingVerification"| API
    end

    subgraph Telemetry["Observability Backend"]
        API -.->|"OTLP HTTP/gRPC\nTraces & Metrics"| OTLP["Jaeger / Tempo / OTel Collector"]
        ENGINE -.->|"SLMMetrics & Spans"| OTLP
    end
```

---

## 2. Offline Plane: Corpus Ingestion, Unsupervised CPT & Versioned Artifacts

### 2.1 Bilingual Corpus Ingestion (`slm_gita/data/corpus.py`)

`ingest_corpus()` fetches (or reads locally from `data/raw/`) canonical public-domain datasets (`The Unlicense`, `gita/gita`) comprising 18 chapters and 701 verses:

- **Primary English Translation**: `Swami Sivananda` (with fallback order `Swami Gambirananda`, `Dr. S. Sankaranarayan`, plus secondary alternate translations preserved in `alt_translations`).
- **Primary Hindi Translation**: `Swami Tejomayananda` (fallback `Swami Ramsukhdas`).
- **Devanagari-to-Hinglish Romanization (`romanize_hindi`)**: Transliterates Hindi translations deterministically into natural Latin-script Hinglish (handling schwa deletion, anusvara/chandrabindu nasalization, halant conjuncts, nukta consonants, and *viram* `।` formatting).
- **Theme Enrichment (`infer_verse_themes`)**: Tags every verse with canonical chapter-range themes (25 curated Gita section mappings) and keyword themes (e.g., `nishkama_karma`, `karma_yoga`, `sthitaprajna`, `mind_control`, `bhakti_yoga`, `dhyana_yoga`, `atman_immortality`, `equanimity`, `peace`, `surrender`).
- **Canonical Outputs**:
  - `data/corpus/gita_verses.jsonl` — `GitaVerse` records (`BG 1.1` through `BG 18.78`, `701` total verses).
  - `data/corpus/gita_chapters.jsonl` — `GitaChapter` metadata across all `18` chapters.

### 2.2 Unsupervised CPT Document Synthesis (`slm_gita/data/generator.py` & `dataset.py`)

`GitaCPTCorpusGenerator` compiles raw unstructured/semi-structured corpus text (`CPTDocument` -> `{"text": ...}`) — never Q/A instruction pairs:

1. **Verse-Disjoint Splitting (`holdout_eval_verses=True`)**:
   - Partitions canonical verses and chapter summaries across `train` (`80%`), `validation` (`10%`), and `test` (`10%`) before rendering CPT text, preventing the validation perplexity check from memorizing test verses.
2. **Four Balanced CPT Perspectives** (`config/generation_config.yaml`):
   - `verse_bilingual` (`0.35`): Verse reference, speaker, Sanskrit, transliteration, English translation, Hinglish *bhavarth*, and themes.
   - `hinglish_contemplation` (`0.35`): Peaceful spiritual Hinglish contemplations (`_THEME_CONTEMPLATION_OPENERS`, `_CLOSINGS`) anchored directly to the verse's authentic Hindi/English meaning.
   - `chapter_sequence` (`0.25`): Sliding `window_size=3` adjacent verse progressions (`step = max(1, window_size - 1)`) for discourse continuity.
   - `chapter_summary` (`0.05`): High-level 18-chapter arcs.
3. **Cross-Split Deduplication & External Blending**:
   - `normalize_text_for_dedup()` guarantees zero duplicate chunks across `train`/`validation`/`test`.
   - `load_raw_cpt_documents()` + `blend_cpt_splits()` optionally ingests custom `.jsonl`, `.json`, `.csv`, `.txt`, or `.md` spiritual Hinglish texts (paragraph-chunked at `1400` chars) and blends them cleanly.

### 2.3 Versioned CPT Training & Artifact Registry (`slm_gita/training/trainer.py`)

Each training invocation creates an immutable, isolated directory under `--output-dir` (default `./output/qwen-gita-cpt-qlora`) with an atomically updated `latest` symlink:

```text
output/qwen-gita-cpt-qlora/
├── latest -> runs/20261208_180000    # Atomic symlink (resolved transparently by resolve_adapter_path)
└── runs/
    └── 20261208_180000/
        ├── adapter_config.json        # PEFT LoRA config (r=16, alpha=32, all-linear)
        ├── adapter_model.safetensors  # Trainable LoRA weights (~65 MB for 4B model)
        ├── tokenizer_config.json
        ├── checkpoint-100/            # Rolling intermediate checkpoints (save_total_limit=2)
        ├── train_results.json
        ├── eval_results.json          # Validation loss + eval_perplexity
        ├── trainer_state.json
        └── run_metadata.json          # Full provenance: training_mode="unsupervised_cpt", tuning_mode="qlora",
                                       # git commit/branch/dirty, dataset counts, LoRA/QLoRA params, lineage
```

- **Portable Paths**: `sanitize_run_output_paths()` and `strip_repo_path_prefix()` scrub machine-specific workspace prefixes from saved JSON artifacts.
- **Adapter Lineage**: Supports both trainer resumption (`--resume-from-checkpoint` from `trainer_state.json`) and sequential CPT chaining (`--init-adapter`, initializing trainable LoRA weights from a prior `latest` adapter into a brand-new `runs/<id>` directory).

---

## 3. Canonical Data & Grounding Schema Contracts (`slm_gita/data/schema.py`)

All boundaries validate strictly with Pydantic v2:

- **Reference Parsing**: `parse_verse_ref()` and `normalize_verse_id()` unify variants such as `"BG 2.47"`, `"2:47"`, `"Gita 2.47"`, or `"Chapter 2 Verse 47"` into canonical `"BG 2.47"` (validated `1 <= chapter <= 18` and `1 <= verse <= 100`).
- **`GitaVerse`**: Holds coordinates (`verse_id`, `chapter`, `verse`), chapter metadata, dialogue `speaker`, `sanskrit`, `transliteration`, `word_meanings`, English `translation`, `hindi_translation`, `hindi_romanized`, `alt_translations`, and normalized `themes`. Exposes `to_context_block()` for compact prompt rendering.
- **`GroundedAnswer`**: Structured output contract expected from inference:
  - `grounded: bool` — `False` triggers transparent abstention when verses do not support an answer.
  - `answer: str` — Peaceful Hinglish (or English) response with inline `[BG c.v]` citations.
  - `citations: list[Citation]` — Deduplicated structured objects `{verse_id, quote, relevance}`.
  - `themes: list[str]` — Deduplicated lowercase-underscore theme tags.
  - `language: str` — `"hinglish"` or `"english"`.
  - `abstention_reason: str | None` — Populated when `grounded=False`.
  - `from_raw_text()` strips any accidental `<think>...</think>` blocks and markdown code fences, then runs JSON decoding with progressive brace scanning (`JSONDecoder.raw_decode`).
- **`GroundingVerification`**: Deterministic verification report returned alongside every answer (`is_verified`, `inline_citations`, `structured_citations`, `valid_citations`, `hallucinated_citations`, `unlisted_inline_citations`, `quote_overlap_scores`, `citation_precision`, `grounding_score`, `warnings`).

---

## 4. Online Retrieval Plane (`slm_gita/retrieval/`)

```mermaid
flowchart LR
    Q["User Query\n(Hinglish or English)"] --> EXP["parse_verse_ref / chapter regex\n+ fold_diacritics()\n+ expand_query_tokens()"]
    EXP -->|"Explicit Ref Found"| EREF["Direct Verse Lookup\nscore = 0.95..1.0\nmatch_reason = explicit_citation"]
    EXP -->|"Weighted Tokens"| BM["BM25FIndex\n(k1=1.5, b=0.75, 8 fields)\nnorm = raw / (raw + 5.0)"]
    Q -->|"Optional embedding_model"| DENSE["SentenceTransformer\nNormalized Cosine Index\n(Cached in data/index/*.npy)"]
    BM --> FUSE["Hybrid RRF & Weighted Blend\n(w = 0.45 dense, +0.12 chapter boost)"]
    DENSE --> FUSE
    EREF --> TOPK["Filter (chapter, speaker)\n& Rank Top-K Verses"]
    FUSE --> TOPK
```

### 4.1 Hinglish & Sanskrit Lexical Engine (`bm25.py`)

Standard English stemmers fail on Hinglish queries like *"mann ki shanti aur fal ki chinta"*. `BM25FIndex` bridges English, Hinglish, and IAST Sanskrit via:

1. **Diacritic Folding (`fold_diacritics`)**: NFKD normalization converts Sanskrit diacritics (`kṛṣṇa`, `karmaṇy`, `sthita-prajña`) to clean ASCII (`krsna`, `karmany`, `sthitaprajna`).
2. **Bilingual Stopword Filter (`_STOPWORDS`)**: Filters out both English filler (*what, how, verse, teach*) and high-frequency Hinglish particles (*kya, kaise, hai, hain, aur, mein, ki, ka, ko, mujhe, apne*).
3. **Cross-Lingual Concept Expansion (`_CONCEPT_SYNONYMS`)**: Expands Hinglish/spiritual keywords seamlessly (e.g. `mann` $\to$ `{mind, man, chitt, restless}`, `shanti` $\to$ `{peace, tranquil, calm, sukoon, serenity}`, `fal`/`phal` $\to$ `{fruit, fruits, result, reward, parinam}`, `karm` $\to$ `{karma, action, duty, kartavya, deed}`).
4. **8 Field-Weighted BM25F Channels** (averaging length normalization per field before saturated TF):
   - `translation: 3.0`, `themes: 2.5`, `hindi_romanized: 2.2`, `alt_translations: 1.5`, `word_meanings: 1.3`, `chapter_title: 1.2`, `transliteration: 1.0`, `speaker: 0.8`.
5. **Bounded Normalization**: `raw / (raw + 5.0)` maps unbounded BM25F scores onto $(0, 1)$.

### 4.2 Hybrid Dense Fusion & Scope Thresholds (`retriever.py`)

- When `embedding_model` is enabled (e.g. `"BAAI/bge-small-en-v1.5"` or `"sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"`), `GitaRetriever` encodes verses once with `SentenceTransformer(..., normalize_embeddings=True)` and caches `*.npy` vectors keyed by a SHA-256 fingerprint of corpus content + model name inside `data/index/`.
- **Scoring Precedence**:
  1. Explicit verse reference in query (`BG 2.47`): assigned `min(1.0, 0.95 + 0.05 * rank_bonus)` so cited verses are never dropped.
  2. Hybrid mode (`d_score is not None`): blends `(1 - w) * b_score + w * d_score + 0.15 * rrf_boost` (`w = 0.45`, bounded `<= 0.94`), where `rrf_boost = 15 * ((1 - w) / (60 + rank_bm25) + w / (60 + rank_dense))`.
  3. Lexical mode (`embedding_model=None` / `"none"`): normalized BM25F score.
  4. Explicit chapter mention (`"chapter 2"`, `"adhyay 12"`): adds `+0.12` boost (`<= 0.94`).
- **Context Budgeting (`format_context`)**: Packs highest-scoring `GitaVerse.to_context_block()` passages up to `max_chars=3600` (~900–1100 tokens), fitting cleanly inside the `1536`-token prompt cap.

---

## 5. Online Request Lifecycle & Verification (`engine.py`, `verifier.py`, `server.py`)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant F as FastAPI + OTel Middleware
    participant P as ThreadPoolExecutor
    participant R as GitaRetriever
    participant E as GitaQAEngine (Qwen3.5 CPT)
    participant V as verify_grounding()

    C->>F: POST /api/v1/ask (question, top_k, language)
    F->>F: Inject/generate X-Request-ID & open HTTP span
    F->>P: run_in_executor_with_context() (copies ContextVar)
    P->>R: retrieve(question, top_k, chapter, speaker)
    R-->>P: Top-K RetrievedVerse list + slm.retrieval.duration
    alt Model weights loaded
        P->>E: Format prompt (enable_thinking=False, <=1536 tok) & generate (<=512 tok)
        E->>E: GroundedAnswer.from_raw_text() (or extractive fallback on parse error)
    else Model weights unloaded (--no-model / fallback)
        P->>E: _fallback_grounded_answer() (peaceful Hinglish extractive synthesis)
    end
    P->>V: verify_grounding(answer, retrieved_verses, min_quote_overlap=0.25)
    V->>V: Strip unretrieved citations, promote inline [BG c.v], score quote overlap
    V-->>P: Repaired GroundedAnswer + GroundingVerification
    P-->>F: Package response (+ optional retrieved sources & latency_ms)
    F-->>C: 200 OK JSON + X-Request-ID + X-Trace-ID
```

### 5.1 Deterministic Verification Mechanics (`verify_grounding`)

Every generated answer (neural or fallback) passes through `verify_grounding()` before reaching the user:
1. Extracts both inline prose citations (`extract_inline_citations(answer.answer)`) and structured citations (`answer.citations`).
2. Splits cited IDs into **`valid_citations`** (present in retrieved `top_k` verses) and **`hallucinated_citations`** (absent from retrieved context).
3. When `strip_hallucinated=True` (default): removes unretrieved IDs from `citations` and promotes valid inline `[BG c.v]` references into structured `Citation` entries.
4. Scores each quote (`compute_quote_overlap()`) across English translation, Hinglish romanization, Hindi text, alternate translations, transliteration, and word meanings after folding diacritics:
   - Exact substring match -> `1.0`.
   - Lexical word overlap ratio against combined verse fields -> `[0.0, 1.0]`.
5. Computes composite verification score:
   $$\text{grounding\_score} = 0.65 \times \text{citation\_precision} + 0.35 \times \overline{\text{quote\_overlap}}$$
   and sets `is_verified = True` iff zero hallucinated citations remain, every citation quote meets `min_quote_overlap >= 0.25`, and a grounded answer carries at least one valid citation.

### 5.2 Graceful Degradation & Abstention

- **Scope Abstention**: When top retrieval score $< \text{min\_retrieval\_score}$ (`0.15`), or the caller asks specifically for an unavailable verse reference, the engine abstains honestly (`grounded=false`) in gentle Hinglish/English rather than fabricating scriptural advice.
- **Extractive Hinglish Fallback**: When running without loaded weights (`SLM_MODEL_ID` unloaded / CLI `--no-model` / JSON parse failure), `_fallback_grounded_answer()` composes a peaceful Hinglish synthesis from the top retrieved verses' *bhavarth*, verbatim translations, and `[BG c.v]` citations so the API and evaluation harness remain deterministic and verifiable.

---

## 6. Serving Concurrency, Lifespan & Memory Resilience

- **Lifespan Management (`lifespan()`)**: Initializes `configure_telemetry()`, builds `GitaRetriever` from `data/corpus/gita_verses.jsonl`, initializes `ThreadPoolExecutor(max_workers=SLM_INFERENCE_THREADS)`, loads `GitaQAEngine` (unless `SLM_LAZY_LOAD=true`), sets `slm.engine.ready = 1`, and exposes Kubernetes-style probes:
  - `GET /health/live` -> `{"status": "alive"}` (liveness)
  - `GET /health/ready` -> `503` until `app.state.engine` is populated, then `200` with device and verse count (readiness)
- **Graceful Shutdown**: Waits `SLM_DRAIN_SECONDS` (`5`s default) so in-flight requests drain before calling `flush_telemetry()`, resetting `engine.ready`, and shutting down the executor.
- **Micro-Batching & OOM Backoff**: `POST /api/v1/ask/batch` handles `1–20` questions cleanly via `ask_batch()` chunked at `2` items on Apple Silicon MPS or `8` on CUDA/CPU. On OOM (`_is_oom_error()`), chunks clear device allocator caches and automatically retry item-by-item (`batch_size=1`).
- **Single-Worker Production Topology (`gunicorn.conf.py`)**: Binds Gunicorn + `uvicorn.workers.UvicornWorker` with **`workers=1`** (`GUNICORN_WORKERS=1` default) so one 4B quantized model + retriever instance serves all requests cleanly inside a single 16 GiB MPS or GPU memory footprint without duplicating weights across processes.

---

## 7. OpenTelemetry Observability (`slm_gita/core/telemetry.py` & `logging.py`)

- **Context Propagation Across Async/Thread Boundary**: Incoming HTTP spans propagate W3C `traceparent` / `baggage`; `run_in_executor_with_context()` snapshots Python `contextvars` so child spans (`slm.gita.ask`, `slm.gita.retrieve`, `slm.gita.generate`, `slm.gita.fallback`) link seamlessly beneath FastAPI server spans.
- **Response Correlation**: Middleware attaches `X-Request-ID` and 32-char hex `X-Trace-ID` headers to every HTTP response; `logging.py` injects `trace_id`, `span_id`, and `service` into structured JSON logs (`_JsonFormatter`).
- **Domain Metric Instruments (`SLMMetrics`)**:
  - `slm.inference.requests` (`{request}` Counter: `operation`, `mode`, `status`, `grounded`)
  - `slm.inference.duration` (`ms` Histogram with explicit latency buckets `[1..30000]`)
  - `slm.retrieval.duration` (`ms` Histogram: `mode="hybrid"` or `"bm25f"`)
  - `slm.inference.batch_size` (`{item}` Histogram)
  - `slm.inference.tokens.input` / `slm.inference.tokens.output` (`{token}` Counters)
  - `slm.inference.fallback.total` (`{call}` Counter: `reason`)
  - `slm.grounding.hallucinations` (`{citation}` Counter)
  - `slm.engine.ready` (`{state}` UpDownCounter: `1` ready / `0` unloaded)
