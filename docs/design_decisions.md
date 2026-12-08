# Design Decisions & Tradeoffs (`slm-gita`)

This document records the core engineering, ML, retrieval, and operational design choices behind **`slm-gita`** and explains the alternatives rejected and trade-offs made.

---

## Executive Decision Matrix

| Area | Decision in `slm-gita` | Alternative Considered | Key Reason |
| :--- | :--- | :--- | :--- |
| **Knowledge & Adaptation** | **Unsupervised CPT** (`{"text": ...}`, `completion_only_loss=False`) + **RAG** | Supervised Q/A SFT (`messages`) or Parametric-only LLM | Separates spiritual tone/vocabulary learning from immutable verse facts; eliminates Q/A memorization |
| **Default Fine-Tuning** | **`qlora`** (`4-bit` NF4 + double quant, `compute_dtype="auto"`) | `lora` (FP16/BF16) default | Fits `Qwen/Qwen3.5-4B` comfortably on 16 GiB MPS / consumer GPUs (~2.0–2.5 GiB weights vs ~8 GiB) |
| **LoRA Target Modules** | `target_modules="all-linear"`, `r=16`, `alpha=32` | Explicit `["q_proj", "v_proj", ...]` | `Qwen3.5` mixes 24 GatedDeltaNet linear-attention layers + 8 GQA layers; explicit attention lists miss linear blocks |
| **Base Model** | `Qwen/Qwen3.5-4B` (default; `0.8B` / `2B` / `9B` supported) | `Qwen2.5-3B`, Llama-3-8B, hosted 70B API | Superior Hinglish/multilingual fluency, native local privacy, low latency |
| **Citation Integrity** | **Post-generation `verify_grounding()`** + **Abstention** | Prompt-only instructions ("please cite") | Prompts alone still hallucinate verse IDs (`[BG 2.99]`); deterministic verification guarantees `0.0` unretrieved citations |
| **Hinglish Retrieval** | **`romanize_hindi()`** + **8-field BM25F + Concept Synonyms + Optional Dense RRF** | English-only BM25 or heavy vector DB | Hinglish queries (*"mann ki shanti"*, *"fal ki chinta"*) match canonical Hindi *bhavarth*, themes, and English translations natively |
| **Thinking Mode** | **`enable_thinking=False`** by default | Model default thinking trace | Prevents `<think>...</think>` blocks from exhausting `max_new_tokens=512` before structured JSON output |
| **Serving Workers** | **`workers=1`** Gunicorn + **`ThreadPoolExecutor`** (`inference_threads=2`) | Multi-worker Gunicorn (`workers=4`) | Prevents duplicating a ~2–8 GiB model in 16 GiB RAM/MPS; safe concurrency via executor + micro-batching |

---

## 1. Why Unsupervised CPT + RAG Instead of Supervised Q/A SFT

### Decision
Remove supervised question-answer (`messages`) fine-tuning completely (`completion_only_loss` fixed to `False`, `dataset_text_field="text"`), train exclusively on **unsupervised Continued Pre-Training (CPT)** text documents, and ground all answers dynamically through **RAG + post-generation verification**.

### Rationale
1. **Factual Scriptural Safety**: Supervised Q/A fine-tuning teaches a small model to memorize answers into weights—creating a severe risk of subtly misquoting shlokas or conflating `BG 2.47` with `BG 3.8`. In `slm-gita`, verse text comes **only** from `data/corpus/gita_verses.jsonl` at inference time.
2. **Peaceful Hinglish Spiritual Fluency**: What the base model lacks is not factual memory (RAG provides that), but warm, empathetic Hinglish spiritual cadence (*shanti*, *santosh*, *nishkama karma*, *sthir chitt*), Sanskrit transliteration alignment, and narrative flow across chapters. Unsupervised CPT (`verse_bilingual`, `hinglish_contemplation`, `chapter_sequence`, `chapter_summary`) instills this linguistic texture directly via full-sequence next-token prediction without tying the model to brittle Q/A phrasings.
3. **Zero Synthetic Q/A Maintenance**: Adding new authentic Hinglish/Sanskrit commentaries or custom texts only requires appending raw `.txt`/`.md`/`.jsonl` files via `--external-text` (`load_raw_cpt_documents` + `blend_cpt_splits`) without crafting synthetic Q/A pairs.
4. **Honest Generalization Signal**: Setting `holdout_eval_verses=True` in `GitaCPTCorpusGenerator` partitions verses across `train`, `validation`, and `test` before synthesizing CPT text, ensuring validation/test perplexity measures true domain generalization on unseen verses.

---

## 2. Why `qlora` (4-Bit NF4) Is the Default Tuning Mode

### Decision
Set `Settings.tuning_mode = "qlora"`, `resolve_tuning_mode()` default `("qlora", True, False)`, and `config/train_config.yaml` `model.tuning_mode: "qlora"` (with `bits: 4`, `quant_type: "nf4"`, `double_quant: true`, `compute_dtype: "auto"`).

### Rationale & Safeguards
- **16 GiB Hardware Accessibility**: A 4B-parameter model in FP16 occupies ~8 GiB just for weights before AdamW states, gradients, activations, and MPS fragmentation overhead. Compressing frozen weights with 4-bit NormalFloat (NF4) + double quantization shrinks weight memory to **~2.0–2.5 GiB**, allowing CPT fine-tuning to run cleanly on 16 GiB Apple Silicon Macs (via multi-backend `bitsandbytes >= 0.50.2`) and consumer GPUs.
- **Deterministic Precedence**: `resolve_tuning_mode()` honors explicit booleans (`--use-4bit` / `--use-8bit`) first, then explicit mode strings (`--mode lora` / `8bit` / `qlora`), then `Settings.tuning_mode` (`"qlora"`). Passing `--mode lora` cleanly disables quantization without editing code.
- **Fail-Fast Validation (`validate_quantization_support`)**: Instead of silently hanging or crashing halfway through weight download on an unsupported platform, `slm-gita` verifies `bitsandbytes` presence and `bnb.supported_torch_devices` upfront with an exact CLI remediation hint (`--mode lora` or `uv sync --extra cuda`).

---

## 3. Why `target_modules="all-linear"` Instead of Explicit Attention Projections

### Decision
Default `get_lora_config(target_modules="all-linear")` in `slm_gita/models/model_loader.py` and `config/train_config.yaml`.

### Rationale
`Qwen/Qwen3.5-4B` uses a **3:1 hybrid architecture** (24 GatedDeltaNet linear-attention layers + 8 GQA layers). Hardcoding traditional transformer module names (`q_proj`, `k_proj`, `v_proj`, `o_proj`) skips `in_proj_*` and `out_proj` across 75% of the network's attention blocks and breaks portability across alternative models (`Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen3.5-2B`). Passing `"all-linear"` delegates module discovery cleanly to PEFT across every linear layer (attention, gated linear recurrence, and SwiGLU MLPs).

---

## 4. Conservative CPT Hyperparameters & Window Budgets

| Parameter | CPT Value (`train_config.yaml`) | Inference Value (`GitaQAEngine`) | Why Different |
| :--- | :---: | :---: | :--- |
| **Learning Rate** | `1.0e-4` | — | SFT typically uses `2.0e-4`, whereas unsupervised CPT uses a gentler `1.0e-4` (with `warmup_ratio=0.05`) so Hinglish tone adapts smoothly without eroding ChatML or `GroundedAnswer` JSON compliance |
| **Sequence Packing** | `packing: false` | — | Discrete Gita verses and contemplation windows preserve cleaner boundaries when un-packed (`1024` tokens) rather than concatenating unrelated shlokas across random splits |
| **Max Token Length** | `1024` tokens | `1536` tokens | Individual CPT documents fit comfortably inside `1024` tokens (saving quadratic/checkpoint memory); inference feeds Top-4 retrieved blocks (`<= 3600` chars) + system prompt, requiring `1536` tokens |
| **Generation Sampling** | — | `temperature=0.01`, `top_p=0.95`, `max_new_tokens=512` | Near-deterministic decoding keeps `[BG c.v]` citations and JSON keys rock-solid while preserving warm phrasing |

---

## 5. Hinglish-First Retrieval & Romanization Strategy

### Decision
Always compute deterministic Devanagari $\to$ Hinglish romanization (`romanize_hindi()`) during ingestion (`data/corpus/gita_verses.jsonl`), index `hindi_romanized` at BM25F weight `2.2` alongside `translation` (`3.0`) and `themes` (`2.5`), expand queries with Hinglish concept synonyms (`_CONCEPT_SYNONYMS`), and keep `embedding_model="none"` optional.

### Rationale
1. **Why Romanize at Ingestion Time**: Most Indian users type Hinglish in Latin script (*"Fal ki chinta kiye bina karm kaise kare?"*, *"mann ko shanti kaise mile?"*), whereas canonical Hindi datasets store Devanagari (*"कर्मण्येवाधिकारस्ते..." / "फल की इच्छा..."*). Pre-romanizing Swami Tejomayananda's Hindi *bhavarth* once at ingestion makes every verse immediately searchable via Latin-script queries with zero runtime overhead.
2. **Why `embedding_model="none"` Works Out of the Box + Optional Dense RRF**: Pure lexical BM25F with diacritic folding, Hinglish stopwords, and domain synonyms achieves **`Hit@4 = 1.0`**, **`Recall@4 = 0.5952`**, and **`MRR = 0.8333`** on the 8-query probe suite in `scripts/evaluate.py` (`--no_model`) with **zero external embedding downloads or GPU memory cost**. Users wanting broad paraphrastic matching simply set `SLM_EMBEDDING_MODEL` (e.g., `BAAI/bge-small-en-v1.5` or multilingual MiniLM), activating `SentenceTransformer` + disk-cached RRF fusion (`w = 0.45`).

---

## 6. Post-Generation Citation Verification (`verify_grounding`) & Abstention

### Decision
Every model output passes through `GroundedAnswer.from_raw_text()` followed by `verify_grounding(..., min_quote_overlap=0.25, strip_hallucinated=True)`.

### Alternatives Rejected
Relying solely on system prompt instructions ("cite only provided verses") leaves smaller SLMs vulnerable to fabricating familiar-sounding numbers like `[BG 2.50]` when that verse wasn't actually retrieved.

### How Verification Enforces Honesty
1. Extracts both inline `[BG c.v]` mentions from prose and structured `citations` items.
2. Rejects any verse ID absent from the retrieved `top_k` set (`hallucinated_citations`), stripping invalid entries when `strict_citations=true`.
3. Computes lexical/substring overlap (`compute_quote_overlap`) across the verse's English translation, `hindi_romanized`, Hindi Devanagari text, alternate translations, transliteration, and word meanings.
4. Enforces abstention (`grounded=false`) when retrieval confidence is below `min_retrieval_score=0.15` or an explicitly requested verse ID is missing.
5. **Verified Baseline Metrics** (`scripts/evaluate.py --no_model`):
   - `verified_rate`: **`1.0`**
   - `grounding_rate`: **`0.875`** (7/8 in-domain Gita queries grounded; 1/8 Kubernetes out-of-scope query abstained)
   - `hallucinated_citation_rate`: **`0.0`**
   - `avg_grounding_score`: **`1.0`**
   - `hinglish_response_rate`: **`1.0`**
   - `abstention_rate`: **`0.125`**

---

## 7. Suppressing Chain-of-Thought (`enable_thinking=False`)

### Decision
Default `GitaQAEngine(enable_thinking=False)` and pass `enable_thinking=False` to `tokenizer.apply_chat_template(...)` inside `format_prompt()`, catching `TypeError` for tokenizers without that argument.

### Impact
Without this flag, Qwen3.5 reasoning checkpoints spend hundreds of decoded tokens inside `<think>...</think>` blocks analyzing JSON formatting rules—tripling latency on Apple Silicon MPS and truncating output mid-JSON before the answer completes. Setting `enable_thinking=False` dedicates the entire `512`-token budget directly to the peaceful Hinglish `GroundedAnswer` payload (while `GroundedAnswer.from_raw_text()` still strips `<think>...</think>` defensively if an adapter ever emits one).

---

## 8. MPS Memory Safety & Single-Worker Concurrency

### Decision
Use `per_device_train_batch_size=1` + `gradient_accumulation_steps=16` during training, `torch_empty_cache_steps=10` + `dataloader_pin_memory=False` on MPS, `default_batch_size=2` on MPS (`8` on CUDA/CPU) during `ask_batch()` with automatic single-item OOM retry, and `GUNICORN_WORKERS=1` + `ThreadPoolExecutor(max_workers=SLM_INFERENCE_THREADS)` for HTTP serving.

### Rationale
Forking multiple Gunicorn worker processes duplicates base weights and PyTorch allocator pools across processes, triggering immediate unified-memory OOM on 16 GiB macOS hosts and GPU VRAM exhaustion on single-GPU instances. Running a single FastAPI worker with explicit cache cleanup (`clear_device_cache()`) and executor offloading keeps peak memory stable under concurrent traffic while preserving full HTTP responsiveness (including `/health/live` and `/health/ready`).

---

## 9. Reference-Free Dual Evaluation Strategy

Because `slm-gita` intentionally avoids supervised gold Q/A pairs during training, evaluation measures three orthogonal axes cleanly via `scripts/evaluate.py`:

1. **Unsupervised CPT Language Modeling (`CPTMetricsReport`)**: Token-weighted validation/test cross-entropy loss and perplexity over unseen `test.jsonl` verse documents (skipped cleanly with `--no_model`).
2. **Retrieval Relevance (`RetrievalMetricsReport`)**: `Hit@k`, `Recall@k`, and `MRR` over canonical verse expectations on bilingual Hinglish + English probes.
3. **Citation & Tone Fidelity (`GroundedRAGMetricsReport`)**: Reference-free `verified_rate`, `grounding_rate`, `hallucinated_citation_rate`, `avg_grounding_score`, `hinglish_response_rate`, and out-of-scope `abstention_rate`.
