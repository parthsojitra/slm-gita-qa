# Documentation & Learning Hub (`slm-gita`)

Technical reference guides for **`slm-gita`** — covering the unsupervised Continued Pre-Training (CPT) QLoRA pipeline, hybrid Hinglish/English retrieval, deterministic citation verification, OpenTelemetry observability, and operational tuning.

| Guide | Who It's For | What It Covers |
| :--- | :--- | :--- |
| **[llm_architecture_guide.md](llm_architecture_guide.md)** | ML Engineers & Learners | Deep-dive into `Qwen/Qwen3.5-4B` hybrid 3:1 GatedDeltaNet + GQA blocks, SwiGLU equations, full-sequence unsupervised CPT loss & perplexity vs. inference ChatML (`enable_thinking=False`), left vs. right padding, 4-bit NF4 + double quantization, LoRA math with `target_modules="all-linear"`, and MPS/CUDA prefill/decode memory management. |
| **[solution_architecture.md](solution_architecture.md)** | Architects & Platform Engineers | Offline CPT plane (`gita_verses.jsonl` $\to$ `GitaCPTCorpusGenerator` $\to$ versioned `runs/<id>` + `latest`), Pydantic v2 data/citation contracts, bilingual `BM25FIndex` + `SentenceTransformer` RRF retrieval, online FastAPI + `ThreadPoolExecutor` + `verify_grounding()` sequence diagram, fallback & abstention guarantees, and W3C OpenTelemetry telemetry. |
| **[design_decisions.md](design_decisions.md)** | Tech Leads & Reviewers | Trade-off analyses: Unsupervised CPT (`completion_only_loss=False`) + RAG vs. Supervised SFT; 4-bit NF4 `qlora` default & fail-fast precedence; `all-linear` on hybrid GatedDeltaNet; Hinglish romanization & concept synonym expansion; post-generation verification & verified baseline scores (`Hit@4=1.0`, `hallucinated_citation_rate=0.0`); single-worker MPS serving. |
| **[colab_training_guide.md](colab_training_guide.md)** | Colab / Drive Users | End-to-end guide for training 4-bit QLoRA CPT on **Google Colab Free T4 (`15 GiB`)** using [notebooks/colab_train_cpt_qlora.ipynb](../notebooks/colab_train_cpt_qlora.ipynb) with Google Drive persistent `data/` & `output/`, Drive FUSE `latest_run.txt` fallback, disconnect resumption, and running the downloaded ~65 MB adapter locally. |
| **[parameters_reference.md](parameters_reference.md)** | Developers & MLOps Operators | Complete reference for `corpus_config.yaml`, `generation_config.yaml`, `retrieval_config.yaml`, `train_config.yaml`, all `SLM_*`/`GUNICORN_*`/`OTEL_*` variables, CLI & `scripts/*.py` flags, API endpoints, 9 `SLMMetrics` instruments, evaluation formulas, and troubleshooting playbooks. |

---

## Recommended Learning Path

1. Start with **[solution_architecture.md](solution_architecture.md)** to map out the offline unsupervised CPT pipeline (`ingest` $\to$ `generate` $\to$ `train`) and the online retrieval + citation-verified request path (`retrieve` $\to$ `ask` $\to$ `verify_grounding()`).
2. Read **[design_decisions.md](design_decisions.md)** to understand why unsupervised CPT replaced supervised SFT, why 4-bit NF4 QLoRA is default, and how `verify_grounding()` guarantees zero unretrieved citations.
3. Dive into **[llm_architecture_guide.md](llm_architecture_guide.md)** for the transformer block math, GatedDeltaNet + GQA hybrid attention, NF4 quantization, `"all-linear"` LoRA mechanics, and padding/prefill internals.
4. Keep **[parameters_reference.md](parameters_reference.md)** handy when tuning YAMLs, configuring `.env` variables, exporting merged Hugging Face models, or debugging MPS/CUDA memory and retrieval scores.
