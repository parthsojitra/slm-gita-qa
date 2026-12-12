"""Command-line interface for the SLM-Gita Unsupervised CPT & Grounded Hinglish QA toolkit."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from slm_gita.core.config import load_yaml_config, settings

app = typer.Typer(help="SLM-Gita: Unsupervised CPT & Grounded Hinglish Bhagavad Gita Guidance CLI")
console = Console()


@app.command("ingest")
def ingest_cli(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Optional YAML config (e.g. config/corpus_config.yaml)"
    ),
    raw_dir: Path = typer.Option(Path("./data/raw"), "--raw-dir", help="Raw gita/gita JSON folder"),
    input_path: Path | None = typer.Option(
        None, "--input-path", "-i", help="Optional custom verse file (.jsonl/.json/.csv)"
    ),
    verses_path: Path = typer.Option(
        Path("./data/corpus/gita_verses.jsonl"), "--verses-path", "-o", help="Output verses JSONL"
    ),
    chapters_path: Path = typer.Option(
        Path("./data/corpus/gita_chapters.jsonl"), "--chapters-path", help="Output chapters JSONL"
    ),
    primary_author: str = typer.Option(
        "Swami Sivananda", "--primary-author", help="Primary English translation author"
    ),
    hindi_author: str = typer.Option(
        "Swami Tejomayananda", "--hindi-author", help="Primary Hindi translation author"
    ),
    download: bool = typer.Option(
        True, "--download/--no-download", help="Download raw JSON if missing locally"
    ),
):
    """Ingest and normalize the bilingual canonical Bhagavad Gita verse corpus."""
    from slm_gita.data.corpus import (
        DEFAULT_HINDI_FALLBACKS,
        DEFAULT_RAW_BASE_URL,
        DEFAULT_SECONDARY_AUTHORS,
        ingest_corpus,
    )

    base_url = DEFAULT_RAW_BASE_URL
    secondary = list(DEFAULT_SECONDARY_AUTHORS)
    hindi_fallbacks = list(DEFAULT_HINDI_FALLBACKS)
    if config is not None:
        raw_cfg = load_yaml_config(config)
        src_cfg = raw_cfg.get("source", {})
        out_cfg = raw_cfg.get("output", {})
        raw_dir = Path(src_cfg.get("raw_dir", raw_dir))
        base_url = str(src_cfg.get("base_url", base_url))
        primary_author = str(src_cfg.get("primary_author", primary_author))
        secondary = list(src_cfg.get("secondary_authors", secondary))
        hindi_author = str(src_cfg.get("hindi_author", hindi_author))
        hindi_fallbacks = list(src_cfg.get("hindi_fallbacks", hindi_fallbacks))
        verses_path = Path(out_cfg.get("verses_path", verses_path))
        chapters_path = Path(out_cfg.get("chapters_path", chapters_path))

    v_rel, c_rel, count = ingest_corpus(
        verses_path=verses_path,
        chapters_path=chapters_path,
        raw_dir=raw_dir,
        input_path=input_path,
        download_if_missing=download,
        primary_author=primary_author,
        secondary_authors=secondary,
        hindi_author=hindi_author,
        hindi_fallbacks=hindi_fallbacks,
        base_url=base_url,
    )
    console.print(
        f"[bold green]Ingested {count} bilingual Bhagavad Gita verses[/bold green] -> [cyan]{v_rel}[/cyan]"
    )
    if c_rel:
        console.print(f"[bold green]Saved chapter metadata[/bold green] -> [cyan]{c_rel}[/cyan]")


@app.command("generate")
def generate_cli(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Optional YAML config (e.g. config/generation_config.yaml)"
    ),
    corpus_path: Path = typer.Option(
        Path("./data/corpus/gita_verses.jsonl"), "--corpus-path", help="Canonical verses JSONL"
    ),
    chapters_path: Path = typer.Option(
        Path("./data/corpus/gita_chapters.jsonl"), "--chapters-path", help="Chapters JSONL"
    ),
    output_dir: Path = typer.Option(Path("./data"), "--output-dir", "-o", help="Output directory"),
    val_split: float = typer.Option(0.10, "--val-split", help="Validation set split ratio"),
    test_split: float = typer.Option(0.10, "--test-split", help="Test set split ratio"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    window_size: int = typer.Option(3, "--window-size", help="Verses per chapter sequence block"),
    external_text: Path | None = typer.Option(
        None,
        "--external-text",
        help="Optional external plain-text or JSONL spiritual corpus to blend (.txt/.md/.jsonl/.csv)",
    ),
    holdout_verses: bool = typer.Option(
        True,
        "--holdout-verses/--no-holdout-verses",
        help="Hold out distinct verses exclusively for val/test perplexity evaluation",
    ),
):
    """Build unsupervised CPT plain-text splits (``{\"text\": ...}``) from canonical Gita corpus."""
    from slm_gita.data.corpus import load_chapters, load_corpus
    from slm_gita.data.dataset import blend_cpt_splits, load_raw_cpt_documents, save_jsonl
    from slm_gita.data.generator import GitaCPTCorpusGenerator

    distribution = None
    ext_path: str | Path | None = external_text
    if config is not None:
        raw_cfg = load_yaml_config(config)
        ds_cfg = raw_cfg.get("dataset", {})
        distribution = raw_cfg.get("distribution") or None
        corpus_path = Path(ds_cfg.get("corpus_path", corpus_path))
        chapters_path = Path(ds_cfg.get("chapters_path", chapters_path))
        output_dir = Path(ds_cfg.get("output_dir", output_dir))
        val_split = float(ds_cfg.get("val_split", val_split))
        test_split = float(ds_cfg.get("test_split", test_split))
        seed = int(ds_cfg.get("seed", seed))
        window_size = int(ds_cfg.get("window_size", window_size))
        holdout_verses = bool(ds_cfg.get("holdout_eval_verses", holdout_verses))
        if ext_path is None:
            ext_path = ds_cfg.get("external_text_path")

    verses = load_corpus(corpus_path)
    chapters = load_chapters(chapters_path)
    console.print(
        f"[bold green]Building unsupervised CPT corpus from {len(verses)} verses...[/bold green]"
    )
    generator = GitaCPTCorpusGenerator(
        verses=verses,
        chapters=chapters,
        seed=seed,
        window_size=window_size,
        distribution=distribution,
    )
    splits = generator.generate_dataset(
        val_split=val_split,
        test_split=test_split,
        holdout_eval_verses=holdout_verses,
    )

    if ext_path:
        ext_records = load_raw_cpt_documents(ext_path)
        console.print(
            f"[bold cyan]Blending {len(ext_records)} external CPT text chunks from {ext_path}[/bold cyan]"
        )
        splits = blend_cpt_splits(
            external_records=ext_records,
            corpus_splits=splits,
            val_split=val_split,
            test_split=test_split,
            seed=seed,
        )

    train_path = save_jsonl(splits["train"], output_dir / "train.jsonl")
    val_path = save_jsonl(splits["validation"], output_dir / "val.jsonl")
    test_path = save_jsonl(splits["test"], output_dir / "test.jsonl")

    table = Table(title="Unsupervised CPT Corpus Summary")
    table.add_column("Split", style="cyan")
    table.add_column("Documents", style="magenta")
    table.add_column("File Path", style="green")
    table.add_row("Train", str(len(splits["train"])), str(train_path))
    table.add_row("Validation", str(len(splits["validation"])), str(val_path))
    table.add_row("Test", str(len(splits["test"])), str(test_path))
    console.print(table)


@app.command("retrieve")
def retrieve_cli(
    query: str = typer.Argument(..., help="Question or verse query (Hinglish or English)"),
    corpus_path: Path = typer.Option(
        Path(settings.corpus_path), "--corpus-path", help="Canonical verses JSONL"
    ),
    chapters_path: Path = typer.Option(
        Path(settings.chapters_path), "--chapters-path", help="Chapters JSONL"
    ),
    top_k: int = typer.Option(4, "--top-k", "-k", help="Number of passages to retrieve"),
    chapter: int | None = typer.Option(None, "--chapter", help="Optional chapter filter (1–18)"),
    speaker: str | None = typer.Option(None, "--speaker", help="Optional speaker filter"),
    embedding_model: str | None = typer.Option(
        None, "--embedding-model", help="Optional SentenceTransformer model ID"
    ),
):
    """Retrieve and inspect canonical Bhagavad Gita verses matching a Hinglish/English query."""
    from slm_gita.retrieval.retriever import GitaRetriever

    retriever = GitaRetriever.from_corpus_files(
        corpus_path=corpus_path,
        chapters_path=chapters_path,
        embedding_model=embedding_model,
    )
    hits = retriever.retrieve(query, top_k=top_k, chapter=chapter, speaker=speaker)
    table = Table(title=f"Top {len(hits)} Retrieved Verses")
    table.add_column("Verse", style="cyan", no_wrap=True)
    table.add_column("Score", style="magenta", no_wrap=True)
    table.add_column("Reason", style="yellow", no_wrap=True)
    table.add_column("Speaker", style="green", no_wrap=True)
    table.add_column("Hinglish / English Meaning", style="white")
    for h in hits:
        meaning = h.verse.hindi_romanized or h.verse.translation
        table.add_row(
            h.verse.verse_id,
            f"{h.score:.4f}",
            h.match_reason,
            h.verse.speaker or "-",
            meaning,
        )
    console.print(table)


@app.command("train")
def train_cli(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Optional YAML config (e.g. config/train_config.yaml)"
    ),
    model_id: str | None = typer.Option(None, "--model-id", "-m", help="Hugging Face Model ID"),
    data_dir: Path = typer.Option(Path("./data"), "--data-dir", "-d", help="Data directory"),
    output_dir: Path = typer.Option(
        Path("./output/qwen-gita-cpt-qlora"), "--output-dir", "-o", help="Adapter save directory"
    ),
    epochs: int = typer.Option(2, "--epochs", "-e", help="Training epochs"),
    batch_size: int = typer.Option(1, "--batch-size", "-b", help="Per-device train batch size"),
    grad_accum: int = typer.Option(16, "--grad-accum", help="Gradient accumulation steps"),
    learning_rate: float = typer.Option(1e-4, "--learning-rate", "--lr", help="Learning rate"),
    max_length: int = typer.Option(1024, "--max-length", help="Max sequence length"),
    packing: bool = typer.Option(False, "--packing/--no-packing", help="Pack short CPT documents"),
    lora_r: int = typer.Option(16, "--lora-r", help="LoRA rank dimension"),
    tuning_mode: str | None = typer.Option(None, "--tuning-mode", "--mode", help="lora or qlora"),
    use_4bit: bool | None = typer.Option(None, "--4bit/--no-4bit", help="Enable 4-bit QLoRA"),
    use_8bit: bool | None = typer.Option(None, "--8bit/--no-8bit", help="Enable 8-bit QLoRA"),
    qlora_bits: int | None = typer.Option(None, "--qlora-bits", help="QLoRA bits (4 or 8)"),
    quant_type: str | None = typer.Option(None, "--quant-type", help="nf4 or fp4"),
    double_quant: bool | None = typer.Option(
        None, "--double-quant/--no-double-quant", help="Double quantization"
    ),
    compute_dtype: str | None = typer.Option(None, "--compute-dtype", help="Compute dtype"),
    versioned: bool = typer.Option(
        True, "--versioned/--no-versioned", help="Save to runs/<timestamp>/ and update latest"
    ),
    run_name: str | None = typer.Option(None, "--run-name", help="Custom run directory name"),
    description: str | None = typer.Option(
        None, "--description", "-D", help="Run description note"
    ),
    init_adapter: Path | None = typer.Option(
        None, "--init-adapter", "-a", help="Existing LoRA adapter to warm-start from"
    ),
    resume_from_checkpoint: str | None = typer.Option(
        None, "--resume-from-checkpoint", "-r", help="Checkpoint dir to resume exact state"
    ),
):
    """Run Unsupervised Continued Pre-Training (CPT) on bilingual Hinglish Bhagavad Gita text."""
    from slm_gita.data.dataset import load_hf_dataset_from_dir
    from slm_gita.models.model_loader import resolve_quantization_settings_from_config
    from slm_gita.training.trainer import GitaCPTTrainingPipeline

    lora_alpha = 32
    lora_dropout = 0.05
    lora_target_modules: list[str] | str | None = None
    dataset_text_field = "text"
    warmup_ratio = 0.05
    logging_steps = 10
    eval_steps = 50
    save_total_limit = 2
    eval_batch_size: int | None = None
    gradient_checkpointing: bool | None = None
    load_best_model_at_end = False
    resolved_model_id = model_id
    init_adapter_path: str | Path | None = init_adapter
    resume_ckpt: str | bool | None = resume_from_checkpoint
    raw_cfg: dict | None = None

    if config is not None:
        raw_cfg = load_yaml_config(config)
        m_cfg = raw_cfg.get("model", {})
        l_cfg = raw_cfg.get("lora", {})
        t_cfg = raw_cfg.get("training", {})
        if resolved_model_id is None:
            resolved_model_id = m_cfg.get("model_id")
        lora_r = int(l_cfg.get("r", lora_r))
        lora_alpha = int(l_cfg.get("lora_alpha", lora_alpha))
        lora_dropout = float(l_cfg.get("lora_dropout", lora_dropout))
        lora_target_modules = l_cfg.get("target_modules", lora_target_modules)
        output_dir = Path(t_cfg.get("output_dir", output_dir))
        versioned = bool(t_cfg.get("versioned", versioned))
        if description is None:
            description = t_cfg.get("description")
        if init_adapter_path is None:
            init_adapter_path = t_cfg.get("init_adapter_path")
        if resume_ckpt is None:
            resume_ckpt = t_cfg.get("resume_from_checkpoint")
        dataset_text_field = str(t_cfg.get("dataset_text_field", dataset_text_field))
        packing = bool(t_cfg.get("packing", packing))
        epochs = int(t_cfg.get("num_train_epochs", epochs))
        batch_size = int(t_cfg.get("per_device_train_batch_size", batch_size))
        eval_batch_size = t_cfg.get("per_device_eval_batch_size")
        grad_accum = int(t_cfg.get("gradient_accumulation_steps", grad_accum))
        learning_rate = float(t_cfg.get("learning_rate", learning_rate))
        max_length = int(t_cfg.get("max_length", max_length))
        warmup_ratio = float(t_cfg.get("warmup_ratio", warmup_ratio))
        gradient_checkpointing = t_cfg.get("gradient_checkpointing")
        load_best_model_at_end = bool(t_cfg.get("load_best_model_at_end", load_best_model_at_end))
        logging_steps = int(t_cfg.get("logging_steps", logging_steps))
        eval_steps = t_cfg.get("eval_steps", eval_steps)
        save_total_limit = int(t_cfg.get("save_total_limit", save_total_limit))

    resolved_model_id = str(resolved_model_id or settings.model_id)
    quant_settings = resolve_quantization_settings_from_config(
        raw_cfg,
        cli_tuning_mode=tuning_mode,
        cli_use_4bit=use_4bit,
        cli_use_8bit=use_8bit,
        cli_qlora_bits=qlora_bits,
        cli_quant_type=quant_type,
        cli_double_quant=double_quant,
        cli_compute_dtype=compute_dtype,
    )

    console.print(
        f"[bold blue]Starting Unsupervised CPT Pipeline for {resolved_model_id} "
        f"(mode={quant_settings['tuning_mode']})[/bold blue]"
    )
    dataset = load_hf_dataset_from_dir(data_dir)
    pipeline = GitaCPTTrainingPipeline(
        model_id=resolved_model_id,
        output_dir=output_dir,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_target_modules=lora_target_modules,
        tuning_mode=quant_settings["tuning_mode"],
        use_4bit=quant_settings["use_4bit"],
        use_8bit=quant_settings["use_8bit"],
        qlora_bits=quant_settings["qlora_bits"],
        bnb_4bit_quant_type=quant_settings["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=quant_settings["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=quant_settings["bnb_4bit_compute_dtype"],
        versioned=versioned,
        run_name=run_name,
        description=description,
        init_adapter_path=init_adapter_path,
    )
    metrics = pipeline.train(
        dataset=dataset,
        dataset_text_field=dataset_text_field,
        packing=packing,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        max_length=max_length,
        warmup_ratio=warmup_ratio,
        logging_steps=logging_steps,
        eval_steps=eval_steps,
        save_total_limit=save_total_limit,
        gradient_checkpointing=gradient_checkpointing,
        load_best_model_at_end=load_best_model_at_end,
        resume_from_checkpoint=resume_ckpt,
    )
    console.print(f"[bold green]Unsupervised CPT complete! Metrics: {metrics}[/bold green]")


@app.command("ask")
def ask_cli(
    question: str = typer.Argument(..., help="Question in Hinglish or English"),
    corpus_path: Path = typer.Option(
        Path(settings.corpus_path), "--corpus-path", help="Canonical verses JSONL"
    ),
    chapters_path: Path = typer.Option(
        Path(settings.chapters_path), "--chapters-path", help="Chapters JSONL"
    ),
    model_id: str = typer.Option(settings.model_id, "--model-id", "-m", help="Base model ID"),
    adapter_path: str | None = typer.Option(
        None, "--adapter-path", "-a", help="CPT LoRA adapter path"
    ),
    top_k: int = typer.Option(4, "--top-k", "-k", help="Number of verses to retrieve"),
    chapter: int | None = typer.Option(None, "--chapter", help="Optional chapter filter"),
    speaker: str | None = typer.Option(None, "--speaker", help="Optional speaker filter"),
    language: str = typer.Option(
        settings.response_language,
        "--language",
        "-l",
        help="Response style: hinglish, english, or auto",
    ),
    use_4bit: bool = typer.Option(
        settings.inference_use_4bit,
        "--4bit/--no-4bit",
        help="Load inference base model in 4-bit NF4 (recommended on 15 GiB T4 / 16 GiB M5)",
    ),
    no_model: bool = typer.Option(
        False, "--no-model", help="Skip loading SLM weights and use peaceful extractive fallback"
    ),
):
    """Ask a question and receive peaceful, grounded Hinglish Bhagavad Gita guidance with citations."""
    from slm_gita.inference.engine import GitaQAEngine

    console.print(f"[bold cyan]Question:[/bold cyan] {question}")
    engine = GitaQAEngine(
        model_id_or_path=model_id,
        adapter_path=adapter_path,
        corpus_path=corpus_path,
        chapters_path=chapters_path,
        top_k=top_k,
        response_language=language,
        use_4bit=use_4bit,
        load_model_weights=not no_model,
    )
    result = engine.ask(question, top_k=top_k, chapter=chapter, speaker=speaker, language=language)

    status_badge = "[green]GROUNDED[/green]" if result["grounded"] else "[yellow]ABSTAINED[/yellow]"
    console.print(
        Panel(
            result["answer"],
            title=f"Spiritual Guidance ({status_badge} | {result['language']})",
            border_style="cyan",
        )
    )

    if result["citations"]:
        cit_table = Table(title="Citations")
        cit_table.add_column("Verse", style="cyan", no_wrap=True)
        cit_table.add_column("Supporting Quote", style="white")
        for c in result["citations"]:
            cit_table.add_row(c["verse_id"], c.get("quote", ""))
        console.print(cit_table)

    ver = result["verification"]
    console.print(
        f"[dim]Verified: {ver['is_verified']} | Grounding Score: {ver['grounding_score']} | "
        f"Latency: {result['latency_ms']} ms | Fallback: {result['fallback_used']}[/dim]"
    )


@app.command("evaluate")
def evaluate_cli(
    test_file: Path = typer.Option(
        Path("./data/test.jsonl"), "--test-file", "-t", help="Held-out CPT test JSONL file"
    ),
    corpus_path: Path = typer.Option(
        Path(settings.corpus_path), "--corpus-path", help="Canonical verses JSONL"
    ),
    chapters_path: Path = typer.Option(
        Path(settings.chapters_path), "--chapters-path", help="Chapters JSONL"
    ),
    model_id: str = typer.Option(settings.model_id, "--model-id", "-m", help="Base model ID"),
    adapter_path: str | None = typer.Option(
        None, "--adapter-path", "-a", help="CPT LoRA adapter path"
    ),
    max_samples: int = typer.Option(100, "--max-samples", help="Max CPT test chunks"),
    top_k: int = typer.Option(4, "--top-k", "-k", help="Top-k for retrieval evaluation"),
    language: str = typer.Option(
        settings.response_language, "--language", "-l", help="Evaluation response style"
    ),
    use_4bit: bool = typer.Option(
        settings.inference_use_4bit,
        "--4bit/--no-4bit",
        help="Load evaluation base model in 4-bit NF4",
    ),
    no_model: bool = typer.Option(
        False, "--no-model", help="Evaluate retrieval + grounded Hinglish RAG without SLM weights"
    ),
):
    """Benchmark unsupervised CPT perplexity, Hinglish retrieval Recall@k, and citation grounding."""
    from slm_gita.data.dataset import load_jsonl
    from slm_gita.inference.engine import GitaQAEngine
    from slm_gita.training.metrics import compute_grounded_rag_metrics, compute_retrieval_metrics

    engine = GitaQAEngine(
        model_id_or_path=model_id,
        adapter_path=adapter_path,
        corpus_path=corpus_path,
        chapters_path=chapters_path,
        response_language=language,
        use_4bit=use_4bit,
        load_model_weights=not no_model,
    )

    if not no_model and engine.model is not None and test_file.exists():
        records = load_jsonl(test_file)[:max_samples]
        texts = [rec["text"] for rec in records if isinstance(rec.get("text"), str)]
        cpt_report = engine.evaluate_cpt_perplexity(texts)
        cpt_table = Table(title="Unsupervised CPT Perplexity Benchmark")
        cpt_table.add_column("Metric", style="cyan")
        cpt_table.add_column("Value", style="magenta")
        for k, v in cpt_report.to_dict().items():
            cpt_table.add_row(k, str(v))
        console.print(cpt_table)

    # Built-in Hinglish + English grounded retrieval & citation verification probe suite
    probe_suite: list[tuple[str, set[str]]] = [
        ("BG 2.47 ka matlab kya hai?", {"BG 2.47"}),
        ("Fal ki chinta kiye bina karm kaise kare?", {"BG 2.47", "BG 2.48", "BG 3.8"}),
        ("Chanchal mann ko shant aur control kaise kare?", {"BG 6.35", "BG 6.26"}),
        ("Aatma amar hai aur maut se darr kyun nahin lagna chahiye?", {"BG 2.20", "BG 2.22"}),
        ("Gussa aur krodh se kaise bache?", {"BG 2.62", "BG 2.63", "BG 16.21"}),
        ("Bhakti aur sharanagati se dukh kaise door hota hai?", {"BG 18.66", "BG 9.22"}),
        ("How to find inner peace and equanimity in success and failure?", {"BG 2.48", "BG 2.71"}),
        ("How do I configure Kubernetes pod autoscaling?", set()),
    ]

    rag_results = [
        engine.ask(q, top_k=top_k, language=language, include_sources=False) for q, _ in probe_suite
    ]
    rag_report = compute_grounded_rag_metrics(rag_results)
    rag_table = Table(title="Grounded Hinglish RAG & Citation Verification Benchmark")
    rag_table.add_column("Metric", style="cyan")
    rag_table.add_column("Value", style="magenta")
    for k, v in rag_report.to_dict().items():
        rag_table.add_row(k, str(v))
    console.print(rag_table)

    if engine.retriever is not None:
        in_domain = [(q, exp) for q, exp in probe_suite if exp]
        ret_lists = [
            [h.verse.verse_id for h in engine.retriever.retrieve(q, top_k=top_k)]
            for q, _ in in_domain
        ]
        ret_report = compute_retrieval_metrics(ret_lists, [exp for _, exp in in_domain], k=top_k)
        ret_table = Table(title=f"Hinglish + English Retriever Benchmark (Top-{top_k})")
        ret_table.add_column("Metric", style="cyan")
        ret_table.add_column("Value", style="magenta")
        for k, v in ret_report.to_dict().items():
            ret_table.add_row(k, str(v))
        console.print(ret_table)


@app.command("serve")
def serve_cli(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Bind host"),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port"),
    workers: int = typer.Option(1, "--workers", "-w", help="Number of worker processes"),
    model_id: str = typer.Option(settings.model_id, "--model-id", help="Model ID"),
    adapter_path: str | None = typer.Option(None, "--adapter-path", help="CPT Adapter path"),
):
    """Launch production FastAPI HTTP microservice."""
    import os

    import uvicorn

    os.environ["SLM_MODEL_ID"] = model_id
    if adapter_path:
        os.environ["SLM_ADAPTER_PATH"] = adapter_path

    console.print(f"[bold green]Starting SLM-Gita Server on http://{host}:{port}[/bold green]")
    uvicorn.run("slm_gita.inference.server:app", host=host, port=port, workers=workers)


@app.command("runs")
def list_runs_cli(
    output_dir: Path = typer.Option(
        Path("./output/qwen-gita-cpt-qlora"), "--output-dir", "-o", help="Model output directory"
    ),
):
    """List versioned CPT training runs, descriptions, losses, perplexities, and latest pointer."""
    from slm_gita.training.trainer import list_training_runs

    runs = list_training_runs(output_dir)
    if not runs:
        console.print(f"[yellow]No versioned runs found under {output_dir}/runs/[/yellow]")
        return

    table = Table(title=f"Versioned CPT Runs ({output_dir})")
    table.add_column("Run ID", style="cyan")
    table.add_column("Latest", style="green")
    table.add_column("Mode", style="yellow", no_wrap=True)
    table.add_column("Created (UTC)", style="dim")
    table.add_column("Train Loss", style="magenta")
    table.add_column("Eval Loss", style="magenta")
    table.add_column("Eval PPL", style="magenta")
    table.add_column("Git", style="blue")
    table.add_column("Description", style="white")

    for r in runs:
        m = r.get("metrics", {})
        lora_meta = r.get("lora") or {}
        mode_val = r.get("tuning_mode") or lora_meta.get("tuning_mode")
        if not mode_val:
            if lora_meta.get("use_4bit"):
                mode_val = "cpt-qlora-4bit"
            elif lora_meta.get("use_8bit"):
                mode_val = "cpt-qlora-8bit"
            else:
                mode_val = "cpt-lora"
        elif mode_val == "qlora":
            mode_val = "cpt-qlora-8bit" if lora_meta.get("use_8bit") else "cpt-qlora-4bit"
        else:
            mode_val = f"cpt-{mode_val}"

        git_info = r.get("git") or {}
        git_str = str(git_info.get("commit") or "-")
        if git_info.get("dirty"):
            git_str += "*"
        train_loss = m.get("train_loss")
        eval_loss = m.get("eval_loss")
        eval_ppl = m.get("eval_perplexity")
        table.add_row(
            str(r.get("run_id", "-")),
            "*" if r.get("is_latest") else "",
            str(mode_val),
            str(r.get("created_at_utc", "-"))[:19],
            f"{train_loss:.4f}" if isinstance(train_loss, (int, float)) else "-",
            f"{eval_loss:.4f}" if isinstance(eval_loss, (int, float)) else "-",
            f"{eval_ppl:.2f}" if isinstance(eval_ppl, (int, float)) else "-",
            git_str,
            str(r.get("description") or "-"),
        )
    console.print(table)


def run_ingest():
    typer.run(ingest_cli)


def run_generate():
    typer.run(generate_cli)


def run_train():
    typer.run(train_cli)


def run_evaluate():
    typer.run(evaluate_cli)


def run_ask():
    typer.run(ask_cli)


def run_serve():
    typer.run(serve_cli)


if __name__ == "__main__":
    app()
