.DEFAULT_GOAL := help

PYTHON           ?= .venv/bin/python
UV               ?= uv

MODEL_ID         ?= Qwen/Qwen3.5-4B
DATA_DIR         ?= ./data
CORPUS_PATH      ?= ./data/corpus/gita_verses.jsonl
CHAPTERS_PATH    ?= ./data/corpus/gita_chapters.jsonl
OUTPUT_DIR       ?= ./output/qwen-gita-cpt-qlora
MERGED_DIR       ?= ./models/qwen-gita-cpt-merged
ADAPTER_PATH     ?=
CORPUS_CONFIG    ?= config/corpus_config.yaml
GEN_CONFIG       ?= config/generation_config.yaml
TRAIN_CONFIG     ?= config/train_config.yaml

MAX_EVAL_SAMPLES ?= 100
EXT_TEXT         ?=
TOP_K            ?= 4
LANGUAGE         ?= hinglish
PORT             ?= 8000
OTEL_ENDPOINT    ?= http://localhost:4318
RUN_DESC         ?=
INIT_ADAPTER     ?=
RESUME_CKPT      ?=
TUNING_MODE      ?=
QUESTION         ?= Fal ki chinta kiye bina karm kaise kare aur mann ko shanti kaise mile?

.PHONY: help install install-core install-cuda lock check-hw \
	ingest-corpus generate-data generate-data-config train train-model train-qlora list-runs \
	evaluate ask retrieve export-model notebook-run \
	serve serve-otel serve-console-otel serve-prod load-test load-test-headless \
	test test-unit test-integration coverage lint format clean clean-outputs

help: ## Show available Make commands
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n\nTargets:\n"} /^[a-zA-Z0-9_-]+:.*?##/ { printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

# ---------------------------------------------------------------------------
# Setup & Environment
# ---------------------------------------------------------------------------

install: ## Install core, notebook, and dev dependencies via uv
	$(UV) sync --extra notebook --extra dev

install-core: ## Install core runtime dependencies only
	$(UV) sync

install-cuda: ## Install dependencies including CUDA bitsandbytes (Linux GPU)
	$(UV) sync --extra cuda --extra notebook --extra dev

lock: ## Refresh uv.lock from pyproject.toml
	$(UV) lock

check-hw: ## Verify Python, PyTorch, Transformers, CUDA, and MPS availability
	$(PYTHON) -c "import sys, torch, transformers, peft, trl; print('Python:', sys.version.split()[0]); print('PyTorch:', torch.__version__, '| Transformers:', transformers.__version__); print('CUDA:', torch.cuda.is_available(), '| MPS:', torch.backends.mps.is_available())"

# ---------------------------------------------------------------------------
# Bilingual Corpus Ingestion, Unsupervised CPT Splits & Training
# ---------------------------------------------------------------------------

ingest-corpus: ## Build bilingual (English + Hindi + Hinglish) 701-verse corpus JSONL
	$(PYTHON) scripts/ingest_corpus.py --config $(CORPUS_CONFIG)

generate-data: ## Build unsupervised CPT plain-text splits (override EXT_TEXT=path/to/notes.txt)
	$(PYTHON) scripts/generate_data.py --corpus_path $(CORPUS_PATH) --chapters_path $(CHAPTERS_PATH) --output_dir $(DATA_DIR) $(if $(EXT_TEXT),--external_text_path $(EXT_TEXT),)

generate-data-config: ## Build unsupervised CPT splits from GEN_CONFIG YAML
	$(PYTHON) scripts/generate_data.py --config $(GEN_CONFIG) $(if $(EXT_TEXT),--external_text_path $(EXT_TEXT),)

train: train-model ## Alias for train-model

train-model: ## Run unsupervised CPT (optional MODEL_ID=, TUNING_MODE=lora|qlora, RUN_DESC=, INIT_ADAPTER=, RESUME_CKPT=)
	$(PYTHON) scripts/train.py --config $(TRAIN_CONFIG) --data_dir $(DATA_DIR) $(if $(filter-out file default,$(origin MODEL_ID)),--model_id $(MODEL_ID),) $(if $(TUNING_MODE),--tuning_mode $(TUNING_MODE),) $(if $(RUN_DESC),--description "$(RUN_DESC)",) $(if $(INIT_ADAPTER),--init_adapter $(INIT_ADAPTER),) $(if $(RESUME_CKPT),--resume_from_checkpoint $(RESUME_CKPT),)

train-qlora: ## Run unsupervised CPT with 4-bit QLoRA
	$(PYTHON) scripts/train.py --config $(TRAIN_CONFIG) --data_dir $(DATA_DIR) $(if $(filter-out file default,$(origin MODEL_ID)),--model_id $(MODEL_ID),) --tuning_mode qlora --use_4bit $(if $(RUN_DESC),--description "$(RUN_DESC)",) $(if $(INIT_ADAPTER),--init_adapter $(INIT_ADAPTER),) $(if $(RESUME_CKPT),--resume_from_checkpoint $(RESUME_CKPT),)

list-runs: ## List versioned CPT training runs, losses, perplexities, and latest pointer
	$(PYTHON) -m slm_gita.cli runs --output-dir $(OUTPUT_DIR)

evaluate: ## Benchmark CPT perplexity, Hinglish retrieval Recall@k, and citation grounding
	$(PYTHON) scripts/evaluate.py --test_file $(DATA_DIR)/test.jsonl --model_id $(MODEL_ID) --max_samples $(MAX_EVAL_SAMPLES) --language $(LANGUAGE) $(if $(ADAPTER_PATH),--adapter_path $(ADAPTER_PATH),)

ask: ## Ask in Hinglish or English for peaceful grounded Gita guidance (override QUESTION="..." LANGUAGE=...)
	$(PYTHON) scripts/ask.py --question "$(QUESTION)" --top_k $(TOP_K) --language $(LANGUAGE) --model_id $(MODEL_ID) $(if $(ADAPTER_PATH),--adapter_path $(ADAPTER_PATH),)

retrieve: ## Inspect top-k retrieved verses for a Hinglish/English query (override QUESTION="...")
	$(PYTHON) -m slm_gita.cli retrieve "$(QUESTION)" --top-k $(TOP_K)

export-model: ## Merge trained CPT LoRA adapter into standalone Hugging Face weights
	$(PYTHON) scripts/export_merged_model.py --base_model $(MODEL_ID) --adapter_path $(OUTPUT_DIR) --output_dir $(MERGED_DIR)

notebook-run: ## Launch interactive JupyterLab exploration
	$(UV) run --extra notebook --extra dev jupyter lab

# ---------------------------------------------------------------------------
# Serving & Load Testing
# ---------------------------------------------------------------------------

serve: ## Start FastAPI dev server with auto-reload (uses .env)
	$(PYTHON) scripts/serve.py --port $(PORT) --reload

serve-otel: ## Start FastAPI server exporting OTel traces & metrics to OTEL_ENDPOINT
	SLM_OTEL_EXPORTER=otlp OTEL_EXPORTER_OTLP_ENDPOINT=$(OTEL_ENDPOINT) $(PYTHON) scripts/serve.py --port $(PORT)

serve-console-otel: ## Start FastAPI server printing OTel traces & metrics to stdout
	SLM_OTEL_EXPORTER=console $(PYTHON) scripts/serve.py --port $(PORT)

serve-prod: ## Start production Gunicorn + UvicornWorker server (gunicorn.conf.py)
	$(UV) run gunicorn slm_gita.inference.server:app -c gunicorn.conf.py

load-test: ## Open Locust web UI at http://localhost:8089
	$(UV) run --extra dev --extra notebook locust -f tests/load/locustfile.py --host http://localhost:$(PORT)

load-test-headless: ## Run 60s headless Locust load benchmark (50 users)
	$(UV) run --extra dev --extra notebook locust -f tests/load/locustfile.py --host http://localhost:$(PORT) --users 50 --spawn-rate 10 --run-time 60s --headless

# ---------------------------------------------------------------------------
# Testing, Quality & Cleanup
# ---------------------------------------------------------------------------

test: ## Run all unit and integration tests with coverage
	$(PYTHON) -m pytest -v

test-unit: ## Run unit tests only
	$(PYTHON) -m pytest tests/unit -v

test-integration: ## Run FastAPI HTTP integration tests only
	$(PYTHON) -m pytest tests/integration -v

coverage: ## Generate terminal & HTML coverage report (htmlcov/index.html)
	$(PYTHON) -m pytest --cov-report=term-missing --cov-report=html:htmlcov -q

lint: ## Run Ruff lint and formatting checks
	$(PYTHON) -m ruff check src/ scripts/ tests/
	$(PYTHON) -m ruff format --check src/ scripts/ tests/

format: ## Auto-fix Ruff lint issues and format code
	$(PYTHON) -m ruff check --fix src/ scripts/ tests/
	$(PYTHON) -m ruff format src/ scripts/ tests/

clean: ## Remove test, coverage, and Python cache files
	rm -rf .coverage htmlcov .pytest_cache .ruff_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +

clean-outputs: ## Remove generated model training and export artifacts (output/, models/)
	rm -rf output models
