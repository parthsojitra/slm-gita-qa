# Solution Architecture

## 1. End-to-End Unsupervised CPT + Grounded Hinglish RAG Pipeline

1. **Bilingual Corpus Ingestion (`slm_gita.data.corpus`)**:
   - Reads public-domain `chapters.json`, `verse.json`, and `translation.json`.
   - Extracts both English (`Swami Sivananda` + fallbacks) and Hindi (`Swami Tejomayananda` + fallbacks) translations, converts Devanagari Hindi prose to readable Hinglish (`hindi_romanized`), tracks canonical speakers (`Dhritarashtra`, `Sanjaya`, `Arjuna`, `Sri Krishna`), and attaches philosophical theme tags.
   - Outputs `data/corpus/gita_verses.jsonl` and `data/corpus/gita_chapters.jsonl`.

2. **Unsupervised CPT Corpus Builder (`slm_gita.data.generator`, `slm_gita.data.dataset`)**:
   - Partitions verses into disjoint `train`, `validation`, and `test` pools so perplexity reflects generalization to unseen verses.
   - Generates plain-text `{"text": ...}` `CPTDocument` entries across four document types: `verse_bilingual`, `hinglish_contemplation`, `chapter_sequence`, and `chapter_summary`.
   - Optionally blends external plain-text `.txt`, `.md`, `.jsonl`, `.json`, or `.csv` spiritual writings via `load_raw_cpt_documents()`.

3. **Unsupervised CPT Training (`slm_gita.training.trainer`)**:
   - Runs pure next-token causal language modeling (`dataset_text_field="text"`, `completion_only_loss=False`) on `Qwen/Qwen3.5-4B` using PEFT LoRA / 4-bit NF4 QLoRA (`target_modules="all-linear"`).
   - Computes validation perplexity (`eval_perplexity = exp(eval_loss)`), persists portable run metadata under `output/qwen-gita-cpt-qlora/runs/<timestamp>/`, and atomically updates `latest`.

4. **Hybrid Hinglish Retrieval & Grounded Verification (`slm_gita.retrieval`, `slm_gita.inference`)**:
   - `GitaRetriever` combines explicit verse-ID pinning (`BG 2.47`, `Adhyay 2 Shlok 47`), Hinglish stopwords + Hinglish/Sanskrit/English concept expansion, field-weighted BM25F over English + `hindi_romanized` + themes + transliteration, and optional dense embeddings with RRF.
   - `GitaQAEngine` injects retrieved verses into a calm, compassionate Hinglish spiritual prompt (`HINGLISH_SPIRITUAL_SYSTEM_PROMPT`), enforces `[BG c.v]` citations via `verify_grounding()`, and gracefully falls back to peaceful extractive Hinglish guidance when model weights are unloaded.
