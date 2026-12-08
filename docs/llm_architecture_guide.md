# LLM Architecture & Unsupervised CPT Guide (`slm-gita`)

A deep engineering reference explaining **what the model does under the hood** across offline **Unsupervised Continued Pre-Training (CPT)** and online **Retrieval-Augmented Grounded Hinglish QA** in `slm-gita`, specifically for hybrid **Qwen3.5** models (`Qwen/Qwen3.5-4B` default) with 4-bit **QLoRA** adaptation.

---

## 1. End-to-End Architecture: Offline CPT + Online Grounded RAG

Unlike supervised fine-tuning (SFT) pipelines that memorize static question/answer templates, `slm-gita` cleanly separates **domain & spiritual style acquisition** from **factual verse grounding**:

```mermaid
flowchart TD
    subgraph Offline["Offline Plane: Corpus + Unsupervised CPT (No Q/A Supervision)"]
        RAW["gita/gita Raw JSON\n(701 verses, 18 chapters)"] -->|"ingest_corpus()\n+ romanize_hindi()"| CORPUS["data/corpus/gita_verses.jsonl\n+ gita_chapters.jsonl"]
        CORPUS -->|"GitaCPTCorpusGenerator\n(verse-level split + holdout_eval_verses)"| CPT["data/cpt_{train,val,test}.jsonl\n(Raw text chunks: {'text': ...})"]
        CPT -->|"GitaCPTTrainingPipeline\n(SFTTrainer, completion_only_loss=False,\nQLoRA NF4 + all-linear LoRA)"| ADAPTER["output/qwen-gita-cpt-qlora/runs/<run_id>\n+ latest symlink"]
    end

    subgraph Online["Online Plane: Hybrid Retrieval + Grounded Generation + Verification"]
        Q["User Question\n(Hinglish or English)"] -->|"GitaRetriever\n(BM25F + optional Dense RRF)"| PASSAGES["Top-K Canonical Verses\n(BG chapter.verse blocks)"]
        PASSAGES -->|"format_context() <= 3600 chars\n+ Hinglish Spiritual System Prompt"| ENGINE["GitaQAEngine\n(Qwen3.5 + CPT LoRA Adapter\nor Extractive Fallback)"]
        ADAPTER -.->|"PeftModel.from_pretrained()"| ENGINE
        ENGINE -->|"Raw JSON Response\n(enable_thinking=False)"| VERIFIER["verify_grounding()\n(Strip Hallucinated Citations\n+ Bilingual Quote Overlap)"]
        VERIFIER -->|"Verified GroundedAnswer\n+ Abstention Guard"| RESP["Response + Sources + OTel Telemetry"]
    end
```

### Why Two Separate Planes?

1. **Unsupervised CPT Plane (`GitaCPTTrainingPipeline`)**: Trains the causal language model via **next-token prediction** over raw bilingual documents (`{"text": ...}`) — Sanskrit transliteration, English translations, romanized Hinglish renderings, peaceful contemplations, sequential chapter flows, and chapter summaries. There are **no Q/A chat pairs and no answer-only loss masking** (`completion_only_loss=False`). The adapter absorbs Gita vocabulary, calm spiritual Hinglish cadence (*shanti*, *santosh*, *nishkama karma*, *samatva*), and chapter context naturally.
2. **Online RAG + Verification Plane (`GitaRetriever` -> `GitaQAEngine` -> `verify_grounding`)**: Injects canonical passages from `data/corpus/gita_verses.jsonl` at request time, enforces structured JSON output (`GroundedAnswer`), and runs deterministic quote-overlap and citation verification so the model **cannot hallucinate verse numbers or ungrounded quotes**.

---

## 2. Base Model Anatomy: Qwen3.5-4B Hybrid Architecture

The default base model in `config/train_config.yaml` and `Settings.model_id` is **`Qwen/Qwen3.5-4B`**, alongside supported alternatives (`Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-9B`, `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`).

### Architectural Specifications (`Qwen/Qwen3.5-4B`)

| Architectural Property | Value | Significance in `slm-gita` |
| :--- | :--- | :--- |
| **Layer Topology** | **32 layers** (`3:1` hybrid: **24 GatedDeltaNet** + **8 GQA**) | Combines $O(N)$ recurrent linear attention with high-precision global softmax attention |
| **Hidden Dimension (`hidden_size`)** | **2,560** | Token embedding and residual stream width |
| **FFN Intermediate (`intermediate_size`)** | **9,216** (~3.6x hidden, SwiGLU) | Stores multilingual English, Sanskrit transliteration, and Hinglish associations |
| **Vocabulary (`vocab_size`)** | **248,320** BPE tokens | Broad multilingual tokenization covering English, Romanized Hindi/Sanskrit, and Devanagari |
| **Context Limit (`max_position_embeddings`)** | **262,144** tokens | Far exceeds our `1,024` CPT window and `1,536` grounded RAG prompt window |
| **Full Attention Layers (8 layers)** | **Grouped-Query Attention (GQA)**: `16` Q heads / `4` KV heads, `head_dim = 256` | `4:1` GQA ratio cuts attention KV cache memory by 4x during verse-grounded decoding |
| **Linear Attention Layers (24 layers)** | **GatedDeltaNet**: `16` K heads / `32` V heads, dim `128`, `conv_kernel = 4` | Constant recurrent state memory for long retrieved Gita contexts |
| **Default Precision** | CUDA: `bfloat16` (or `float16`); MPS: `float16`; CPU: `float32` | Auto-selected by `get_device_and_dtype()` in `slm_gita/models/model_loader.py` |

### Inside Every Transformer Layer

Each of the 32 layers transforms tensor `h` of shape `[batch_size, seq_len, 2560]`:

```
Input hidden state h
  ├──► RMSNorm ─► [Attention Block: GatedDeltaNet (layers % 4 != 3) OR GQA (layers % 4 == 3)] ─► + Residual
  └──► RMSNorm ─► [SwiGLU Feed-Forward Network] ─────────────────────────────────────────────► + Residual ─► Output
```

1. **Hybrid Attention (24 GatedDeltaNet + 8 GQA):**
   - **GatedDeltaNet layers** update a fixed-size associative matrix state linearly per token using short `conv_kernel = 4` causal convolutions and learned forget/update gates, giving $O(1)$ per-step memory rather than a growing KV cache.
   - **Every 4th layer (GQA)** runs exact scaled dot-product attention across the entire prompt so exact verse identifiers like `[BG 2.47]`, quotes, and system JSON constraints stay sharply aligned across retrieved passages.
2. **SwiGLU Feed-Forward Block:**
   $$\mathrm{SwiGLU}(x) = \left(\mathrm{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$$
   where $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{2560 \times 9216}$ and $W_{\text{down}} \in \mathbb{R}^{9216 \times 2560}$, with $\mathrm{SiLU}(z) = z \cdot \sigma(z)$.

---

## 3. Tokenization & Prompt Mechanics: Unsupervised CPT vs Chat Inference

A critical design boundary in `slm-gita` is how tokens flow during **Unsupervised CPT** versus **Grounded RAG Inference**.

### 3.1 Unsupervised CPT Token Flow (`dataset_text_field="text"`)

During CPT, `GitaCPTCorpusGenerator` emits plain text records (`CPTDocument` serialized as `{"text": "..."}`) across four synthetic-free / corpus-grounded views (`config/generation_config.yaml`):

| CPT Document Style | Share | Purpose in Continued Pre-Training |
| :--- | :---: | :--- |
| `verse_bilingual` | `0.35` | Couples `[BG chapter.verse]`, speaker, Sanskrit, IAST transliteration, English translation (`Swami Sivananda`), romanized Hinglish (`romanize_hindi`), and themes |
| `hinglish_contemplation` | `0.35` | Builds peaceful, comforting Hinglish spiritual reflections (*shanti*, *santosh*, inner steadiness) anchored to each verse's teachings |
| `chapter_sequence` | `0.25` | `window_size=3` sliding windows of adjacent verses so narrative flow and cross-verse reasoning sharpen |
| `chapter_summary` | `0.05` | Chapter-level Gita arcs connecting overarching themes across all 18 chapters |

In `GitaCPTTrainingPipeline.train()`:
- **No ChatML wrapping** and **no synthetic user/assistant pairs** are fed to `SFTTrainer`.
- `config_kwargs["dataset_text_field"] = "text"`
- `config_kwargs["completion_only_loss"] = False` (full-sequence next-token prediction)
- `config_kwargs["packing"] = False` (default; avoids cross-document attention bleed across discrete verse/chapter boundaries unless explicitly enabled)

For each token sequence $(t_1, t_2, \dots, t_T)$ truncated to `max_length = 1024`, the training objective minimizes causal cross-entropy across every adjacent transition:

$$\mathcal{L}_{\text{CPT}}(\theta) = -\frac{1}{T - 1} \sum_{i=1}^{T-1} \log P_\theta(t_{i+1} \mid t_1, \dots, t_i)$$

Evaluation uses token-weighted **perplexity** computed in both `GitaCPTTrainingPipeline.train()` (via `trainer.evaluate()`) and `GitaQAEngine.evaluate_cpt_perplexity()`:

$$\text{weighted\_loss} = \frac{\sum_{d} \ell_d \cdot w_d}{\sum_{d} w_d}, \qquad \mathrm{PPL} = \exp\big(\min(\text{weighted\_loss}, 20.0)\big)$$

where $w_d = T_d - 1$ is the predicted next-token count in document $d$ and clamping at `20.0` in `compute_cpt_metrics()` prevents floating-point overflow on untrained checkpoints.

### 3.2 Grounded Inference Chat Flow (`enable_thinking=False`)

At inference time, `GitaQAEngine.build_prompt_messages()` and `format_prompt()` format retrieved passages using the base model's instruction-following ChatML template:

1. **System Prompt Selection**:
   - `_resolve_language(question, language)` chooses `"hinglish"` by default (`Settings.response_language = "hinglish"`), or explicitly `"english"`, or auto-detects via `is_hinglish_text(question)`.
   - Selects `HINGLISH_SPIRITUAL_SYSTEM_PROMPT` (warm, peaceful Hinglish bringing *shanti* and *santosh*, inline `[BG chapter.verse]` citations, strict `GroundedAnswer` JSON) or `ENGLISH_SPIRITUAL_SYSTEM_PROMPT`.
2. **User Prompt Assembly (`_format_grounded_prompt`)**:
   - Injects retrieved verse blocks serialized by `GitaRetriever.format_context(..., max_chars=3600)` containing `[BG c.v]`, chapter, speaker, themes, English translation, romanized Hinglish, and transliteration.
3. **Thinking Mode Suppression (`enable_thinking=False`)**:
   - `Qwen3.5` models default to emitting verbose `<think>...</think>` reasoning traces before answering.
   - `GitaQAEngine.format_prompt()` calls:
     ```python
     self.tokenizer.apply_chat_template(
         messages,
         tokenize=False,
         add_generation_prompt=True,
         enable_thinking=use_thinking,  # defaults to False
     )
     ```
     and catches `TypeError` for tokenizers (such as Qwen2.5) whose Jinja chat template does not accept `enable_thinking`.
   - Suppressing thinking prevents chain-of-thought monologues from burning the `max_new_tokens=512` generation budget and ensures clean JSON (`{"grounded": ..., "answer": ..., "citations": [...], ...}`) parses reliably inside `GroundedAnswer.from_raw_text()`.

---

## 4. Left Padding vs. Right Padding (`tokenizer.padding_side`)

In causal decoder-only models, pad-token placement serves opposite invariants in training vs. batched inference:

| Phase | `padding_side` | Configured In | Why It Matters |
| :--- | :--- | :--- | :--- |
| **Unsupervised CPT Training** | `"right"` | `load_tokenizer()` | Documents align at position `0`; trailing `pad_token` positions are masked from loss via `attention_mask = 0` |
| **Batched RAG Inference** | `"left"` (temporary swap) | `GitaQAEngine._run_batch_generate()` | All prompts end flush at `prompt_width = inputs["input_ids"].shape[1]`; newly generated tokens immediately follow real prompt tokens without intervening `<pad>` gaps, then `padding_side` is restored |

Inside `_run_batch_generate()`, actual non-pad input tokens are counted strictly via `inputs["attention_mask"].sum().item()`, while generated responses slice cleanly at `seq[prompt_width:]`.

---

## 5. QLoRA (4-bit NF4 Default) & LoRA (`target_modules="all-linear"`)

To make CPT fast and feasible on a **16 GiB MacBook (Apple Silicon MPS)** or **16–24 GiB single GPU** while retaining full convergence quality, `slm-gita` sets **`tuning_mode = "qlora"`** as the default across `Settings`, `resolve_tuning_mode()`, `GitaCPTTrainingPipeline`, and `config/train_config.yaml`.

### 5.1 Tuning Modes & Resolution Rules

`resolve_tuning_mode()` in `slm_gita/models/model_loader.py` enforces deterministic precedence:

```text
Explicit booleans (--use-4bit / --use-8bit)  >  Explicit --mode / YAML tuning_mode  >  Settings default ("qlora")
```

| Mode | Weights Stored As | Compute Dtype (`auto`) | Approx. Footprint (4B Base) | Use When |
| :--- | :--- | :--- | :---: | :--- |
| **`qlora`** *(default)* | 4-bit **NF4** + Double Quantization | `bfloat16` (CUDA Ampere+) / `float16` (MPS / older CUDA) / `float32` (CPU) | **~2.0–2.5 GiB** weights | 16 GiB MPS / consumer GPUs; fast 4-bit CPT |
| **`8bit`** | 8-bit `LLM.int8()` (`BitsAndBytesConfig(load_in_8bit=True)`) | native mixed | ~4.2 GiB weights | Mid-tier VRAM when 8-bit is desired |
| **`lora`** | Full-precision FP16/BF16 base + LoRA | `bfloat16` / `float16` / `float32` | ~8.0 GiB weights | 24–48+ GiB VRAM or platforms without `bitsandbytes` |

### 5.2 How 4-Bit NF4 + Double Quantization Works

When `use_4bit=True`, `load_model()` configures Hugging Face `BitsAndBytesConfig`:

1. **NormalFloat-4 (NF4)**: Frozen pre-trained weights typically follow a zero-mean Gaussian distribution. NF4 picks 16 asymmetric quantization levels positioned at equal probability-mass quantiles of $\mathcal{N}(0, 1)$, giving substantially lower quantization error than uniform INT4.
2. **Blockwise Double Quantization (`bnb_4bit_use_double_quant=True`)**: Weights are scaled in blocks of 64 values (storing one FP32 scale factor per 64 weights = 0.5 bits/param overhead). Double quantization quantizes those scale factors a second time in blocks of 256 to FP8, reducing metadata overhead from ~0.5 bits/param down to **~0.127 bits/param**.
3. **On-the-Fly Dequantization**: Forward and backward passes dequantize weights blockwise into `bnb_4bit_compute_dtype` (`float16` on MPS, `bfloat16` on CUDA), compute gradients strictly for the trainable LoRA matrices, and discard temporary dequantized tiles.
4. **Fail-Fast Backend Guard (`validate_quantization_support`)**: Before allocating memory, `slm-gita` verifies `bitsandbytes` (`>=0.50.2`) is installed and checks `bnb.supported_torch_devices` includes the active device (`cuda`, `mps`, or `cpu`), raising an actionable message pointing to `--mode lora` if unavailable.

### 5.3 LoRA Adapter Math & `target_modules="all-linear"`

Frozen base weight matrices $W_0 \in \mathbb{R}^{d \times k}$ receive a trainable low-rank bypass:

$$h = W_0 x + \frac{\alpha}{r} B A x$$

with `slm_gita` defaults from `config/train_config.yaml` and `get_lora_config()`:
- **Rank $r = 16$**: $A \in \mathbb{R}^{16 \times k}$ ($\mathcal{N}(0, \sigma^2)$ init) and $B \in \mathbb{R}^{d \times 16}$ (zero-initialized so initial $\Delta W = 0$ preserves base capabilities at step 0).
- **Scaling $\alpha = 32$** ($\frac{\alpha}{r} = 2.0$ effective gain).
- **Dropout**: `lora_dropout = 0.05`, **`bias = "none"`**, **`task_type = TaskType.CAUSAL_LM`**.
- **Target Modules (`"all-linear"`)**: Instead of hardcoding standard attention module names (`q_proj`, `k_proj`, `v_proj`, `o_proj`) that break on Qwen3.5's 24 GatedDeltaNet linear-attention layers, PEFT discovers every `Linear` / `bnb.nn.Linear4bit` projection across **all 32 layers**:
  - GatedDeltaNet projections (`in_proj_*`, `out_proj`),
  - GQA projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`),
  - SwiGLU MLP projections (`gate_proj`, `up_proj`, `down_proj`).

On `Qwen/Qwen3.5-4B`, adapting all linear layers yields roughly **~0.8% trainable parameters** (~32.5M trainable weights stored cleanly in ~65 MB FP16 `.safetensors` files) while the 4B backbone remains frozen.

### 5.4 k-bit Training Preparation & Activation Checkpointing

Inside `setup_peft_model()` and `GitaCPTTrainingPipeline.train()`:
- If quantized (`use_4bit` or `use_8bit`), `prepare_model_for_kbit_training(model)` upcasts sensitive norms and LM head components appropriately and prepares gradients cleanly.
- When `gradient_checkpointing` is active (default `True` on `mps` and `cuda`):
  - `model.config.use_cache = False` (KV caching is redundant and incompatible with activation recomputation during backprop).
  - `model.enable_input_require_grads()` ensures checkpointed frozen blocks still propagate gradients into downstream LoRA adapters.
  - Non-reentrant PyTorch checkpointing (`{"use_reentrant": False}`) avoids autograd hook hazards across hybrid GatedDeltaNet + GQA blocks.

---

## 6. Runtime Lifecycle: Training Stability, Prefill/Decode & Memory Hygiene

### 6.1 Unsupervised CPT Training Loop Safeguards (`GitaCPTTrainingPipeline`)

- **Effective Batch Size**: `per_device_train_batch_size=1` $\times$ `gradient_accumulation_steps=16` = **16 documents per optimizer step**, keeping single-forward activations small while matching smooth gradient statistics.
- **Conservative CPT Learning Rate**: `learning_rate = 1.0e-4` with `warmup_ratio = 0.05` and `weight_decay = 0.01` adapts tone and Gita terminology smoothly without catastrophic forgetting of instruction-following or JSON structure.
- **MPS Fragmentation Controls**: On Apple Silicon (`dev_name == "mps"`), `torch_empty_cache_steps = 10` and `dataloader_pin_memory = False` prevent Unified Memory slab fragmentation across long runs.
- **Lineage & Checkpoints**: Supports `--resume-from-checkpoint` (trainer state resumption) and `--init-adapter` (sequential multi-stage CPT initialized from a prior `runs/<id>` or `latest` symlink without mutating old checkpoints).

### 6.2 Inference Generation: Prefill vs. Decode

When `GitaQAEngine.ask()` or `ask_batch()` executes `model.generate()`:

1. **Prefill Phase**: Processes the entire retrieved prompt (`max_length = 1536`, ChatML headers + Hinglish system prompt + `[BG c.v]` verse blocks) in one parallel matrix pass. Compute-bound: cost scales with prompt length.
2. **Decode Phase**: Generates tokens autoregressively up to `max_new_tokens = 512` at near-deterministic sampling (`temperature = 0.01`, `top_p = 0.95`). Memory-bandwidth-bound: updates GatedDeltaNet recurrent states + 8-layer GQA KV caches per token.

### 6.3 Batch Memory & OOM Backoff

- `default_batch_size` is automatically **`2` on Apple Silicon MPS** (protecting 16 GiB Unified Memory where base weights + KV cache + allocator slack share one pool) and **`8` on CUDA/CPU**.
- Inside `GitaQAEngine.ask_batch()`, if a micro-batch hits `torch.OutOfMemoryError` or `"out of memory"` (`_is_oom_error()`), it clears device caches (`clear_device_cache()` / `torch.mps.empty_cache()`) and retries that chunk sequentially (`batch_size = 1`).
- After every inference call and perplexity check, `del inputs, outputs` + `_empty_active_device_cache()` reclaims temporary buffers promptly, and FastAPI shutdown invokes `engine.release()` cleanly.
