# Complete Parameter & Config Reference

## Environment Variables (`.env`)

| Variable | Default | Description |
|---|---|---|
| `SLM_MODEL_ID` | `Qwen/Qwen3.5-4B` | Base Hugging Face model ID or local path |
| `SLM_MODEL_REVISION` | *unset* | Git commit hash to pin weights |
| `SLM_ADAPTER_PATH` | *unset* | CPT LoRA adapter directory (auto-resolves `latest`) |
| `SLM_TUNING_MODE` | `lora` (`.env.example`: `qlora`) | Adaptation mode: `lora` or `qlora` |
| `SLM_QLORA_BITS` | `4` | Quantization bit width (`4` or `8`) |
| `SLM_QLORA_QUANT_TYPE` | `nf4` | 4-bit quant type: `nf4` or `fp4` |
| `SLM_QLORA_DOUBLE_QUANT` | `true` | Nested double quantization |
| `SLM_QLORA_COMPUTE_DTYPE` | `auto` | `auto`, `bfloat16`, `float16`, or `float32` |
| `SLM_CORPUS_PATH` | `data/corpus/gita_verses.jsonl` | Canonical bilingual Gita verses JSONL |
| `SLM_CHAPTERS_PATH` | `data/corpus/gita_chapters.jsonl` | Chapter metadata JSONL |
| `SLM_TOP_K` | `4` | Default number of retrieved passages per query |
| `SLM_MIN_RETRIEVAL_SCORE` | `0.15` | Minimum relevance score for in-scope grounding |
| `SLM_EMBEDDING_MODEL` | `none` | Optional SentenceTransformer ID (e.g. `BAAI/bge-small-en-v1.5`) |
| `SLM_EMBEDDING_WEIGHT` | `0.45` | Weight of dense similarity in hybrid retrieval |
| `SLM_STRICT_CITATIONS` | `true` | Strip unretrieved citations during verification |
| `SLM_RESPONSE_LANGUAGE` | `hinglish` | Default answer tone/language (`hinglish`, `english`, or `auto`) |
| `SLM_MAX_NEW_TOKENS` | `512` | Max tokens generated per answer |
| `SLM_TEMPERATURE` | `0.01` | Sampling temperature (`0` for greedy) |
| `SLM_TOP_P` | `0.95` | Nucleus sampling probability |
| `SLM_LAZY_LOAD` | `false` | Defer SLM weight loading at API startup (`503` on `/health/ready`) |
| `SLM_OTEL_ENABLED` | `true` | Enable OpenTelemetry instrumentation |
| `OTEL_SERVICE_NAME` | `slm-gita` | OpenTelemetry service name |

## Evaluation Metrics (`slm_gita.training.metrics`)

- **`CPTMetricsReport`**: `evaluated_samples`, `total_tokens`, `mean_loss`, `perplexity` (`exp(mean_loss)` on held-out CPT plain-text chunks).
- **`GroundedRAGMetricsReport`**: `total_queries`, `grounded_count`, `abstained_count`, `verified_rate`, `grounding_rate`, `hallucinated_citation_rate`, `avg_grounding_score`, `hinglish_response_rate`, `abstention_rate`.
- **`RetrievalMetricsReport`**: `hit_rate`, `recall_at_k`, `mrr` across Hinglish and English probe queries.
