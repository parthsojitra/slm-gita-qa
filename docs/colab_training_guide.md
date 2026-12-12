# Google Colab (Free T4 GPU) + Google Drive Training Guide (`slm-gita`)

A complete guide for running **Unsupervised Continued Pre-Training (CPT)** on **Google Colab Free T4 (`15 GiB` VRAM)** using **[notebooks/colab_train_cpt_qlora.ipynb](../notebooks/colab_train_cpt_qlora.ipynb)** while keeping all **datasets (`data/`) and trained LoRA adapters (`output/`) persistently stored on Google Drive**, then downloading only the lightweight adapter (~65 MB) back to your local machine for inference and API serving.

---

## 1. End-to-End Hybrid Workflow (`Colab T4 + Drive` $\to$ `Local Inference`)

```mermaid
flowchart LR
    subgraph Drive["Google Drive (/content/drive/MyDrive/slm-gita-qa)"]
        DATA["data/\ncorpus/gita_verses.jsonl\ntrain.jsonl / val.jsonl / test.jsonl"]
        RUNS["output/qwen-gita-cpt-qlora/\nruns/<run_id>/ + latest_run.txt"]
        ZIP["exports/\nslm-gita-adapter-<run_id>.zip (~65 MB)"]
    end

    subgraph Colab["Google Colab T4 VM (15 GiB VRAM, SM 7.5)"]
        ENV["/content/slm-gita-qa/.venv\n(uv Python 3.12 + --extra cuda)"]
        CACHE["/content/.hf_cache\n(Ephemeral Base Weights ~8 GB)"]
        TRAIN["scripts/train.py\n(4-bit NF4 QLoRA, fp16=True,\ngradient_checkpointing=True)"]
        EVAL["scripts/evaluate.py --use_4bit\n& scripts/ask.py --use_4bit"]
        DATA -->|"Stream CPT Chunks"| TRAIN
        ENV --> TRAIN
        CACHE --> TRAIN
        TRAIN -->|"Checkpoints @ step 50\n+ Final Adapter"| RUNS
        RUNS -->|"Load Adapter (4-bit)"| EVAL
        RUNS -->|"Package Final Adapter Only"| ZIP
    end

    subgraph Local["Local Machine (Apple M5 / Local GPU)"]
        OUT["./output/qwen-gita-cpt-qlora/\nruns/<run_id>/ + latest"]
        SERVE["slm-gita ask / evaluate / serve\n(Optional --4bit / SLM_INFERENCE_USE_4BIT=true)"]
        ZIP -->|"Download & Extract (~65 MB)"| OUT
        OUT --> SERVE
    end
```

### Why This Split Works So Well
1. **Train on T4's 15 GiB dedicated CUDA VRAM**: Avoids sharing 16 GiB Apple Unified Memory with macOS Desktop apps during long runs and uses mature CUDA `bitsandbytes` 4-bit NF4 kernels.
2. **Persist Data & Checkpoints on Google Drive**: Free Colab VMs disconnect after inactivity or session caps; storing `data/` and `output/` directly under `MyDrive/slm-gita-qa` preserves your training progress (`eval_steps = 50`).
3. **Infer & Serve Locally**: Only ~65 MB (`adapter_config.json`, `adapter_model.safetensors`, tokenizer files) needs to travel back from Google Drive to your local Mac for fast offline Hinglish QA, RAG verification, and FastAPI serving.

---

## 2. Google Drive Folder Structure & Symlink Fallback (`latest_run.txt`)

When using the Colab notebook (`DRIVE_PROJECT_DIR = "/content/drive/MyDrive/slm-gita-qa"`), your Google Drive stores:

```text
MyDrive/slm-gita-qa/
├── data/                                    # ~3-5 MB total
│   ├── raw/                                 # Cached gita/gita JSON files
│   ├── corpus/
│   │   ├── gita_verses.jsonl                # 701 canonical Hinglish + English verses
│   │   └── gita_chapters.jsonl              # 18 chapter summaries
│   ├── train.jsonl                          # 1,413 unsupervised CPT docs
│   ├── val.jsonl                            # 171 validation docs
│   └── test.jsonl                           # 173 held-out test docs
├── output/
│   └── qwen-gita-cpt-qlora/
│       ├── latest_run.txt                   # Fallback pointer ("runs/<run_id>") for Drive FUSE
│       └── runs/
│           └── <run_id>/
│               ├── adapter_config.json
│               ├── adapter_model.safetensors
│               ├── tokenizer_config.json    # Saved explicitly at end of CPT
│               ├── checkpoint-50/           # Intermediate checkpoint for disconnect resume
│               ├── eval_results.json        # Held-out loss & eval_perplexity
│               └── run_metadata.json
└── exports/
    └── slm-gita-adapter-<run_id>.zip        # Clean ~65 MB archive for local download
```

### How `slm-gita` Handles Google Drive Filesystems Cleanly

Google Drive FUSE mounts (`/content/drive/MyDrive/...`) frequently reject Unix symbolic links (`OSError: Operation not supported`). `slm-gita` handles this transparently across all commands:

- At the end of `GitaCPTTrainingPipeline.train()`, `_update_latest_symlink()` (`src/slm_gita/training/trainer.py`) attempts atomic `latest` symlink creation; if the filesystem raises `OSError`, it logs a warning and writes **`latest_run.txt`** containing `runs/<run_id>`.
- `resolve_latest_run_dir()` (`src/slm_gita/models/model_loader.py`), `resolve_adapter_path()`, `list_training_runs()`, and `--resume-from-checkpoint true` all check the `latest` symlink first and fall back automatically to **`latest_run.txt`**.
- `GitaQAEngine._load_engine()` checks `(Path(adapter_path) / "tokenizer_config.json").exists()` before loading tokenizer files from an adapter/checkpoint directory, falling back to `model_id_or_path` cleanly if testing an intermediate checkpoint.

---

## 3. Free 15 GB Drive Quota vs. Hugging Face Model Cache

| Storage Setting (`CACHE_HF_ON_DRIVE`) | `HF_HOME` Path | Pros & Cons |
| :--- | :--- | :--- |
| **`False`** *(Recommended on Free 15 GB Drive)* | `/content/.hf_cache` | Keeps ~8 GB base weights on Colab VM disk so your Google Drive only holds ~3 MB data + ~65–350 MB CPT checkpoints/adapters. Base weights re-download cleanly in ~1–3 min on fresh runtimes. |
| **`True`** *(Google One 100 GB+ Drive)* | `MyDrive/slm-gita-qa/.hf_cache` | Skips re-downloading `Qwen/Qwen3.5-4B` across sessions, at the cost of ~8–10 GB permanent Drive space per cached model family. |

---

## 4. Before Opening Colab: Push Code to GitHub

The notebook pulls source code from GitHub (`REPO_GIT_URL = "https://github.com/parthsojitra/slm-gita-qa.git"`, `REPO_BRANCH = "master"`) into Colab VM storage while persisting only `data/`, `output/`, and `exports/` on Google Drive:

1. Push your latest local commits (including `notebooks/colab_train_cpt_qlora.ipynb`) to GitHub (`origin master`).
2. **If your repository is private**: open Google Colab -> left sidebar **Secrets** (key icon) -> add a secret named **`GITHUB_TOKEN`** with a read-only GitHub Personal Access Token and toggle notebook access ON. Cell 2 passes it transiently via `GIT_ASKPASS` (never written to `.git/config` or printed). If public, no token is needed.
3. Open the notebook directly in Colab via GitHub (`https://colab.research.google.com/github/parthsojitra/slm-gita-qa/blob/master/notebooks/colab_train_cpt_qlora.ipynb`).

---

## 5. Step-by-Step Notebook Execution Walkthrough (`notebooks/colab_train_cpt_qlora.ipynb`)

Open Colab, set **Runtime $\to$ Change runtime type $\to$ `T4 GPU`** (already pre-configured in notebook metadata), and execute cells in order:

### Cell 1: Mount Drive & Configure GitHub + Drive Paths
Mounts `/content/drive`, keeps `REPO_GIT_URL` & `REPO_BRANCH` ready, and creates `DRIVE_DATA_DIR`, `DRIVE_OUTPUT_DIR`, and `HF_CACHE_DIR`.

### Cell 2: Clone/Pull GitHub Repo & Bootstrap Python 3.12 CUDA via `uv`
- Verifies T4 GPU via `!nvidia-smi` (expect `15109MiB` / `15360MiB` VRAM).
- Clones `REPO_GIT_URL` (`REPO_BRANCH`) into `/content/slm-gita-qa` (or runs `git pull --ff-only` if re-run inside an active VM).
- [pyproject.toml](../pyproject.toml) pins `requires-python = ">=3.12, <3.13"`. Rather than modifying Colab's global Python (often `3.11`), Cell 2 installs `uv`, creates `/content/slm-gita-qa/.venv` locked to **Python `3.12`**, and runs `uv sync --extra cuda --no-dev`.
- Confirms `CUDA: True`, `Device: Tesla T4`, `BF16: False`, and `bitsandbytes` loaded cleanly.

### Cell 3: Sync or Generate `data/` on Google Drive
- Checks `DRIVE_DATA_DIR` first; reuses `corpus/gita_verses.jsonl` and `{train,val,test}.jsonl` immediately if already present on Drive.
- Otherwise seeds them from the cloned repo `data/` if committed, or downloads `gita/gita` JSON cleanly into `DRIVE_DATA_DIR/raw` and builds the `701`-verse corpus + unsupervised CPT splits (`1,413` train / `171` val / `173` test docs) directly onto Drive.
- Supports blending custom Hinglish texts (`.txt`, `.md`, `.jsonl`, `.json`, `.csv`) stored in Drive via `EXTERNAL_TEXT_PATH`.

### Cell 4: Run Unsupervised CPT QLoRA Training -> Drive
- Launches `scripts/train.py` in a child `.venv` subprocess pointing `--data_dir` and `--output_dir` directly to Google Drive.
- **T4 Turing Behavior**: Automatically selects `fp16=True`, `bf16=False`, `bnb_4bit_compute_dtype=torch.float16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `learning_rate=1e-4`, `max_length=1024`, and `gradient_checkpointing=True`.
- **Disconnect Safety**: Checkpoints (`checkpoint-50`, `checkpoint-100`, `checkpoint-150`) flush directly to Drive during the ~177-step run. If Colab disconnects mid-run:
  1. Re-run Cells 1 & 2 to mount Drive and activate `.venv`.
  2. Set `RESUME_FROM_CHECKPOINT = "true"` in Cell 4 and run again — `GitaCPTTrainingPipeline` locates the newest checkpoint via `latest_run.txt` and resumes exact optimizer/scheduler state.
- **Subprocess VRAM Release**: When Cell 4 finishes, the child training process exits cleanly, freeing 100% of T4 GPU memory before evaluation starts.

### Cells 5 & 6: 4-Bit Evaluation & Live Hinglish Query (`--use_4bit`)
- Both `scripts/evaluate.py` and `scripts/ask.py` pass `--use_4bit` (`SLM_INFERENCE_USE_4BIT=true`) so loading `Qwen/Qwen3.5-4B` + your trained CPT adapter uses ~2.5 GiB VRAM instead of ~8 GiB FP16.
- Reports held-out `eval_perplexity` on `DRIVE_DATA_DIR/test.jsonl`, retrieval `Hit@4` / `Recall@4` / `MRR`, and Hinglish `verify_grounding()` scores.

### Cell 7: Package Lightweight Local Inference Archive
- Resolves the newest Drive run folder (`resolve_latest_run_dir(DRIVE_OUTPUT_DIR)`) and bundles ONLY the final inference weights + tokenizer + metadata (~65 MB, omitting intermediate `checkpoint-*/optimizer.pt`) into `MyDrive/slm-gita-qa/exports/slm-gita-adapter-<run_id>.zip`.

---

## 6. Downloading & Running the Colab Adapter Locally (Apple M5 / Desktop GPU)

After downloading `slm-gita-adapter-<run_id>.zip` from Google Drive (`MyDrive/slm-gita-qa/exports/`):

```bash
# 1. Unzip cleanly into local versioned runs directory
mkdir -p output/qwen-gita-cpt-qlora/runs
unzip ~/Downloads/slm-gita-adapter-<run_id>.zip -d output/qwen-gita-cpt-qlora/runs/

# 2. Point local `latest` symlink to the downloaded Colab run
cd output/qwen-gita-cpt-qlora && ln -sfn runs/<run_id> latest && cd ../..

# 3. Verify run metadata shows up locally
.venv/bin/slm-gita runs
```

### Running Inference on a 16 GiB Mac (`Apple M5`)

```bash
# 4-bit quantized inference (~2.5 GiB base weights, plenty of 16 GiB RAM headroom)
.venv/bin/slm-gita ask "Fal ki chinta kiye bina karm kaise kare aur mann ko shanti kaise mile?" \
  --model-id Qwen/Qwen3.5-4B \
  --adapter-path ./output/qwen-gita-cpt-qlora \
  --4bit

# Full FP16 evaluation (~8 GiB base weights — close heavy browser tabs on 16 GiB Mac)
.venv/bin/python scripts/evaluate.py \
  --test_file ./data/test.jsonl \
  --model_id Qwen/Qwen3.5-4B \
  --adapter_path ./output/qwen-gita-cpt-qlora \
  --no-use_4bit

# Serve via FastAPI with 4-bit quantization enabled via environment variable:
SLM_MODEL_ID=Qwen/Qwen3.5-4B \
SLM_ADAPTER_PATH=./output/qwen-gita-cpt-qlora \
SLM_INFERENCE_USE_4BIT=true \
.venv/bin/python scripts/serve.py --port 8000
```

---

## 7. Model Selection & Troubleshooting on Free Colab T4

| Model ID | Weights (4-bit QLoRA) | T4 (15 GiB) Fit | Best Use Case on Free Colab |
| :--- | :---: | :--- | :--- |
| **`Qwen/Qwen3.5-4B`** *(default)* | ~2.3 GiB | **Comfortable** (`batch_size=1`, `max_length=1024`) | Primary production Hinglish spiritual quality |
| **`Qwen/Qwen3.5-2B`** | ~1.3 GiB | **Fast & Roomy** (can try `batch_size=2`, `grad_accum=8`) | Fast hyperparameter sweeps on free quotas |
| **`Qwen/Qwen3.5-0.8B`** | ~0.6 GiB | **Ultra-fast** | Pipeline smoke tests & rapid multi-epoch experiments |
| **`Qwen/Qwen2.5-3B-Instruct`** | ~1.9 GiB | **Very fast on T4** (pure GQA attention without GatedDeltaNet kernels) | Maximum training speed on Turing SM 7.5 hardware |
| `Qwen/Qwen3.5-9B` | ~5.2 GiB | **Not recommended on Free T4** | Crowds 12.7 GiB Colab CPU RAM & eval activations |

### Quick Fixes

- **`Torch` / CUDA OOM during evaluation (`evaluate.py`)**: Always pass `--use_4bit` (Cell 5 does this by default) and make sure training (`scripts/train.py`) ran in its own subprocess so training activations are released before eval begins.
- **Interrupted Drive write / missing symlink**: Confirm `DRIVE_OUTPUT_DIR/latest_run.txt` contains `runs/<run_id>`. Passing `--adapter_path $DRIVE_OUTPUT_DIR` automatically resolves it without manual path typing.
- **Stage-2 CPT with New Notes**: Upload new Hinglish `.txt` / `.md` notes to Drive, regenerate `data/` (`FORCE_REGENERATE_DATA = True` + `EXTERNAL_TEXT_PATH`), set `INIT_ADAPTER = DRIVE_OUTPUT_DIR` in Cell 4, and start a fresh stage-2 run cleanly without overwriting your Stage-1 checkpoint.
