"""Unsupervised Continued Pre-Training (CPT) pipeline using TRL SFTTrainer and PEFT LoRA."""

from __future__ import annotations

import dataclasses
import gc
import inspect
import json
import math
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, DatasetDict
from peft import PeftModel
from transformers import PreTrainedTokenizer
from trl import SFTConfig, SFTTrainer

from slm_gita.core.config import strip_repo_path_prefix, to_relative_path
from slm_gita.core.logging import get_logger
from slm_gita.core.telemetry import get_tracer
from slm_gita.models.model_loader import (
    clear_device_cache,
    cuda_supports_native_bf16,
    get_device_and_dtype,
    get_lora_config,
    load_model,
    load_tokenizer,
    resolve_adapter_path,
    resolve_latest_run_dir,
    resolve_tuning_mode,
    setup_peft_model,
    validate_quantization_support,
)

logger = get_logger(__name__)


def _collect_git_context() -> dict[str, Any] | None:
    """Capture git commit, branch, and dirty status cleanly without failing outside git."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if commit.returncode != 0:
            return None
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return {
            "commit": commit.stdout.strip(),
            "branch": branch.stdout.strip() if branch.returncode == 0 else None,
            "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        }
    except Exception:
        return None


def list_training_runs(
    output_dir: str | Path = "./output/qwen-gita-cpt-qlora",
) -> list[dict[str, Any]]:
    """List versioned CPT training runs sorted newest-first with ``is_latest`` status."""
    base = Path(output_dir)
    runs_dir = base / "runs"
    if not runs_dir.exists():
        return []

    latest_resolved = resolve_latest_run_dir(base)

    entries: list[dict[str, Any]] = []
    for run_path in sorted(runs_dir.iterdir(), key=lambda p: p.name, reverse=True):
        if not run_path.is_dir():
            continue
        meta_file = run_path / "run_metadata.json"
        if meta_file.exists():
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                data = {"run_id": run_path.name}
        else:
            data = {"run_id": run_path.name}
        data = strip_repo_path_prefix(data)
        data["output_dir"] = to_relative_path(run_path) or str(run_path)
        data["is_latest"] = bool(latest_resolved and run_path.resolve() == latest_resolved)
        entries.append(data)
    return entries


def sanitize_run_output_paths(run_dir: str | Path) -> int:
    """Rewrite workspace-absolute paths inside run JSON/markdown artifacts to relative paths."""
    root = Path(run_dir)
    if not root.exists():
        return 0
    updated = 0
    for target in list(root.glob("*.json")) + list(root.glob("checkpoint-*/*.json")):
        if not target.is_file():
            continue
        try:
            raw_text = target.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except Exception:
            continue
        cleaned = strip_repo_path_prefix(parsed)
        if cleaned != parsed:
            target.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
            updated += 1
    readme = root / "README.md"
    if readme.is_file():
        raw_md = readme.read_text(encoding="utf-8")
        cleaned_md = strip_repo_path_prefix(raw_md)
        if cleaned_md != raw_md:
            readme.write_text(cleaned_md, encoding="utf-8")
            updated += 1
    return updated


class GitaCPTTrainingPipeline:
    """Unsupervised Continued Pre-Training (CPT) pipeline on plain-text Bhagavad Gita corpora."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-4B",
        output_dir: str | Path = "./output/qwen-gita-cpt-qlora",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: list[str] | str | None = None,
        tuning_mode: str | None = None,
        use_4bit: bool | None = None,
        use_8bit: bool | None = None,
        qlora_bits: int | None = None,
        bnb_4bit_quant_type: str = "nf4",
        bnb_4bit_use_double_quant: bool = True,
        bnb_4bit_compute_dtype: str | torch.dtype | None = "auto",
        versioned: bool = True,
        run_name: str | None = None,
        description: str | None = None,
        init_adapter_path: str | Path | None = None,
    ):
        self.model_id = model_id
        self.base_output_dir = Path(to_relative_path(output_dir) or str(output_dir))
        self.versioned = versioned
        self.description = description
        self.latest_path = self.base_output_dir / "latest"

        self.tuning_mode, self.use_4bit, self.use_8bit = resolve_tuning_mode(
            tuning_mode=tuning_mode,
            use_4bit=use_4bit,
            use_8bit=use_8bit,
            qlora_bits=qlora_bits,
        )
        self.bnb_4bit_quant_type = bnb_4bit_quant_type
        self.bnb_4bit_use_double_quant = bnb_4bit_use_double_quant
        self.bnb_4bit_compute_dtype = bnb_4bit_compute_dtype

        self.init_adapter_path: str | None = resolve_adapter_path(init_adapter_path)
        if (
            self.init_adapter_path is not None
            and not (Path(self.init_adapter_path) / "adapter_config.json").exists()
        ):
            raise FileNotFoundError(
                f"Initial adapter checkpoint not found (missing adapter_config.json): "
                f"{self.init_adapter_path}"
            )

        self.run_id, self.output_dir = self._allocate_run_dir(run_name)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.lora_config = get_lora_config(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
        )

        self.tokenizer: PreTrainedTokenizer | None = None
        self.model: PeftModel | None = None

    def release(self) -> None:
        """Unload model/tokenizer references and release device allocator caches."""
        self.model = None
        self.tokenizer = None
        clear_device_cache()

    def _allocate_run_dir(self, run_name: str | None = None) -> tuple[str, Path]:
        if not self.versioned:
            run_id = run_name or "default"
            return run_id, self.base_output_dir

        base_id = run_name or datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        runs_root = self.base_output_dir / "runs"
        candidate = runs_root / base_id
        run_id = base_id
        suffix = 1
        while candidate.exists():
            run_id = f"{base_id}_{suffix}"
            candidate = runs_root / run_id
            suffix += 1
        return run_id, candidate

    def _update_latest_symlink(self) -> None:
        if not self.versioned:
            return

        relative_target = Path("runs") / self.run_id
        pointer_file = self.base_output_dir / "latest_run.txt"
        tmp_link = self.base_output_dir / f".latest.tmp.{os.getpid()}"
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()

        symlink_created = False
        try:
            tmp_link.symlink_to(relative_target)
            os.replace(tmp_link, self.latest_path)
            symlink_created = True
        except OSError:
            if tmp_link.exists() or tmp_link.is_symlink():
                tmp_link.unlink()
            if self.latest_path.exists() or self.latest_path.is_symlink():
                self.latest_path.unlink()
            try:
                self.latest_path.symlink_to(relative_target)
                symlink_created = True
            except OSError as exc:
                logger.warning(
                    "Symlinks not supported on filesystem (e.g. Google Drive); writing latest_run.txt fallback pointer",
                    extra={"output_dir": str(self.base_output_dir), "error": str(exc)},
                )

        if symlink_created:
            if pointer_file.exists():
                pointer_file.unlink()
            logger.info(
                "Updated latest adapter symlink",
                extra={"latest_path": str(self.latest_path), "target": str(relative_target)},
            )
        else:
            pointer_file.write_text(relative_target.as_posix() + "\n", encoding="utf-8")
            logger.info(
                "Updated latest adapter pointer file",
                extra={"pointer_file": str(pointer_file), "target": str(relative_target)},
            )

    def _resolve_resume_checkpoint(
        self, resume_from_checkpoint: str | Path | bool | None
    ) -> str | None:
        if resume_from_checkpoint is None or resume_from_checkpoint is False:
            return None

        auto_latest = resume_from_checkpoint is True
        if not auto_latest and isinstance(resume_from_checkpoint, str):
            norm = resume_from_checkpoint.strip().lower()
            if norm in ("", "false", "0", "no", "none"):
                return None
            if norm in ("true", "1", "yes", "latest"):
                auto_latest = True

        def _latest_checkpoint_in(directory: Path) -> Path | None:
            if not directory.exists():
                return None
            candidates = [
                p
                for p in directory.iterdir()
                if p.is_dir()
                and p.name.startswith("checkpoint-")
                and p.name.split("-")[-1].isdigit()
            ]
            if not candidates:
                return None
            return max(candidates, key=lambda p: int(p.name.split("-")[-1]))

        if auto_latest:
            search_dirs = [self.output_dir]
            latest_run_dir = resolve_latest_run_dir(self.base_output_dir)
            if latest_run_dir is not None:
                search_dirs.append(latest_run_dir)
            runs_root = self.base_output_dir / "runs"
            if runs_root.is_dir():
                for run_dir in sorted(runs_root.iterdir(), key=lambda p: p.name, reverse=True):
                    if run_dir.is_dir() and run_dir not in search_dirs:
                        search_dirs.append(run_dir)
            search_dirs.append(self.base_output_dir)
            for candidate_dir in search_dirs:
                found = _latest_checkpoint_in(candidate_dir)
                if found is not None:
                    resolved_found = found.resolve()
                    return to_relative_path(resolved_found) or str(resolved_found)
            raise FileNotFoundError(
                f"No checkpoint-* directory found under {self.output_dir} or {self.base_output_dir}"
            )

        raw = Path(resume_from_checkpoint)
        resolved = Path(resolve_adapter_path(raw) or raw)
        nested = _latest_checkpoint_in(resolved)
        if nested is not None:
            resolved_nested = nested.resolve()
            return to_relative_path(resolved_nested) or str(resolved_nested)
        if (resolved / "trainer_state.json").exists():
            resolved_target = resolved.resolve()
            return to_relative_path(resolved_target) or str(resolved_target)
        if (raw / "trainer_state.json").exists():
            resolved_raw = raw.resolve()
            return to_relative_path(resolved_raw) or str(resolved_raw)

        raise FileNotFoundError(
            f"Checkpoint not found (missing trainer_state.json or checkpoint-*): {resume_from_checkpoint}"
        )

    def _write_run_metadata(
        self,
        metrics: dict[str, Any],
        *,
        description: str | None = None,
        dataset_info: dict[str, int] | None = None,
        training_params: dict[str, Any] | None = None,
        lineage: dict[str, Any] | None = None,
    ) -> None:
        target_modules = getattr(self.lora_config, "target_modules", None)
        if isinstance(target_modules, str):
            serialized_targets: list[str] | str = target_modules
        elif isinstance(target_modules, set):
            serialized_targets = sorted(target_modules)
        elif target_modules is not None:
            serialized_targets = list(target_modules)
        else:
            serialized_targets = []

        metadata = strip_repo_path_prefix(
            {
                "run_id": self.run_id,
                "training_mode": "unsupervised_cpt",
                "description": description if description is not None else self.description,
                "model_id": self.model_id,
                "tuning_mode": self.tuning_mode,
                "created_at_utc": datetime.now(UTC).isoformat(),
                "output_dir": to_relative_path(self.output_dir) or str(self.output_dir),
                "versioned": self.versioned,
                "lineage": lineage or {},
                "git": _collect_git_context(),
                "dataset": dataset_info or {},
                "lora": {
                    "tuning_mode": self.tuning_mode,
                    "r": self.lora_config.r,
                    "lora_alpha": self.lora_config.lora_alpha,
                    "lora_dropout": self.lora_config.lora_dropout,
                    "target_modules": serialized_targets,
                    "use_4bit": self.use_4bit,
                    "use_8bit": self.use_8bit,
                    **(
                        {
                            "quant_type": self.bnb_4bit_quant_type,
                            "double_quant": self.bnb_4bit_use_double_quant,
                            "compute_dtype": str(self.bnb_4bit_compute_dtype),
                        }
                        if self.tuning_mode == "qlora"
                        else {}
                    ),
                },
                "training_params": training_params or {},
                "metrics": metrics,
            }
        )
        meta_file = self.output_dir / "run_metadata.json"
        meta_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    def initialize_model_and_tokenizer(self, adapter_path: str | Path | None = None) -> None:
        """Load tokenizer, base model, and apply fresh or checkpoint LoRA weights."""
        validate_quantization_support(use_4bit=self.use_4bit, use_8bit=self.use_8bit)
        effective_adapter = resolve_adapter_path(adapter_path) or self.init_adapter_path
        tracer = get_tracer(__name__)
        with tracer.start_as_current_span("slm.cpt.init_model") as span:
            span.set_attribute("slm.model.id", self.model_id)
            span.set_attribute("slm.tuning_mode", self.tuning_mode)
            span.set_attribute("slm.quantized.4bit", self.use_4bit)
            span.set_attribute("slm.quantized.8bit", self.use_8bit)
            if effective_adapter:
                span.set_attribute("slm.training.init_adapter", effective_adapter)

            logger.info(
                "Initializing CPT model",
                extra={
                    "model_id": self.model_id,
                    "tuning_mode": self.tuning_mode,
                    "init_adapter": effective_adapter,
                },
            )
            tok_source = self.model_id
            if effective_adapter and (Path(effective_adapter) / "tokenizer_config.json").exists():
                tok_source = effective_adapter
            self.tokenizer = load_tokenizer(tok_source)
            base_model = load_model(
                model_id=self.model_id,
                use_4bit=self.use_4bit,
                use_8bit=self.use_8bit,
                bnb_4bit_quant_type=self.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=self.bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=self.bnb_4bit_compute_dtype,
            )
            self.model = setup_peft_model(
                base_model,
                lora_config=self.lora_config,
                is_quantized=self.use_4bit or self.use_8bit,
                adapter_path=effective_adapter,
            )

    @staticmethod
    def _validate_cpt_dataset(ds: Dataset, text_field: str, split_name: str) -> Dataset:
        cols = getattr(ds, "column_names", []) or []
        if text_field not in cols:
            raise ValueError(
                f"Unsupervised CPT expects raw plain-text field {text_field!r} in '{split_name}' "
                f"split (found columns: {cols}). Regenerate data with `slm-gita generate`."
            )
        # Keep strictly the text column so TRL never assumes supervised conversational formatting
        extra_cols = [c for c in cols if c != text_field]
        return ds.remove_columns(extra_cols) if extra_cols else ds

    def train(
        self,
        dataset: DatasetDict | Dataset | dict[str, Any],
        dataset_text_field: str = "text",
        packing: bool = False,
        num_train_epochs: int = 2,
        per_device_train_batch_size: int = 1,
        per_device_eval_batch_size: int | None = None,
        gradient_accumulation_steps: int = 16,
        learning_rate: float = 1e-4,
        max_length: int = 1024,
        warmup_ratio: float = 0.05,
        logging_steps: int = 10,
        eval_steps: int | None = 50,
        save_total_limit: int = 2,
        gradient_checkpointing: bool | None = None,
        load_best_model_at_end: bool = False,
        description: str | None = None,
        resume_from_checkpoint: str | Path | bool | None = None,
    ) -> dict[str, Any]:
        """Execute unsupervised Continued Pre-Training (next-token prediction on raw text)."""
        run_description = description if description is not None else self.description
        resolved_resume = self._resolve_resume_checkpoint(resume_from_checkpoint)
        tracer = get_tracer(__name__)
        with tracer.start_as_current_span("slm.cpt.run") as run_span:
            run_span.set_attribute("slm.model.id", self.model_id)
            run_span.set_attribute("slm.training.mode", "unsupervised_cpt")
            run_span.set_attribute("slm.training.tuning_mode", self.tuning_mode)
            run_span.set_attribute("slm.training.run_id", self.run_id)
            run_span.set_attribute("slm.training.output_dir", str(self.output_dir))
            if run_description:
                run_span.set_attribute("slm.training.description", run_description)
            if self.init_adapter_path:
                run_span.set_attribute("slm.training.init_adapter", self.init_adapter_path)
            if resolved_resume:
                run_span.set_attribute("slm.training.resumed_from", resolved_resume)
            run_span.set_attribute("slm.training.epochs", num_train_epochs)
            run_span.set_attribute("slm.training.batch_size", per_device_train_batch_size)
            run_span.set_attribute("slm.training.learning_rate", learning_rate)
            run_span.set_attribute("slm.training.packing", packing)

            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()

            if self.model is None or self.tokenizer is None:
                fallback_adapter = (
                    resolved_resume
                    if (
                        self.init_adapter_path is None
                        and resolved_resume
                        and (Path(resolved_resume) / "adapter_config.json").exists()
                    )
                    else None
                )
                self.initialize_model_and_tokenizer(adapter_path=fallback_adapter)

            if isinstance(dataset, (DatasetDict, dict)):
                if "train" not in dataset:
                    raise ValueError("Dataset dictionary must contain a 'train' split.")
                train_dataset = dataset["train"]
                eval_dataset = (
                    dataset.get("validation", None)
                    or dataset.get("val", None)
                    or dataset.get("eval", None)
                )
            else:
                train_dataset = dataset
                eval_dataset = None

            train_dataset = self._validate_cpt_dataset(train_dataset, dataset_text_field, "train")
            if eval_dataset is not None:
                eval_dataset = self._validate_cpt_dataset(
                    eval_dataset, dataset_text_field, "validation"
                )

            _, _, dev_name = get_device_and_dtype()
            run_span.set_attribute("slm.device", dev_name)

            if dev_name == "cuda":
                use_cpu = False
                bf16 = cuda_supports_native_bf16()
                fp16 = not bf16
            else:
                use_cpu = dev_name == "cpu"
                bf16 = False
                fp16 = False

            effective_grad_ckpt = (
                dev_name in ("mps", "cuda")
                if gradient_checkpointing is None
                else gradient_checkpointing
            )
            eval_batch_size = per_device_eval_batch_size or per_device_train_batch_size

            if effective_grad_ckpt and self.model is not None:
                if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
                    self.model.config.use_cache = False
                if hasattr(self.model, "enable_input_require_grads"):
                    self.model.enable_input_require_grads()

            has_eval = eval_dataset is not None and eval_steps is not None and eval_steps > 0
            eval_strategy = "steps" if has_eval else "no"
            sft_fields = {f.name for f in dataclasses.fields(SFTConfig)}

            config_kwargs: dict[str, Any] = {
                "output_dir": str(self.output_dir),
                "num_train_epochs": num_train_epochs,
                "per_device_train_batch_size": per_device_train_batch_size,
                "per_device_eval_batch_size": eval_batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "learning_rate": learning_rate,
                "logging_steps": logging_steps,
                "save_total_limit": save_total_limit,
                "use_cpu": use_cpu,
                "fp16": fp16,
                "bf16": bf16,
                "report_to": "none",
                "optim": "adamw_torch",
            }

            if "dataset_text_field" in sft_fields:
                config_kwargs["dataset_text_field"] = dataset_text_field
            if "packing" in sft_fields:
                config_kwargs["packing"] = packing
            if "completion_only_loss" in sft_fields:
                config_kwargs["completion_only_loss"] = False
            if "prediction_loss_only" in sft_fields:
                config_kwargs["prediction_loss_only"] = True

            if dev_name == "mps" and "torch_empty_cache_steps" in sft_fields:
                config_kwargs["torch_empty_cache_steps"] = 10
            if dev_name == "mps" and "dataloader_pin_memory" in sft_fields:
                config_kwargs["dataloader_pin_memory"] = False

            if "activation_checkpointing" in sft_fields:
                config_kwargs["activation_checkpointing"] = effective_grad_ckpt
                if effective_grad_ckpt and "activation_checkpointing_kwargs" in sft_fields:
                    config_kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
            elif "gradient_checkpointing" in sft_fields:
                config_kwargs["gradient_checkpointing"] = effective_grad_ckpt
                if effective_grad_ckpt and "gradient_checkpointing_kwargs" in sft_fields:
                    config_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

            if "warmup_ratio" in sft_fields:
                config_kwargs["warmup_ratio"] = warmup_ratio
            elif "warmup_steps" in sft_fields:
                config_kwargs["warmup_steps"] = warmup_ratio

            if "max_length" in sft_fields:
                config_kwargs["max_length"] = max_length
            elif "max_seq_length" in sft_fields:
                config_kwargs["max_seq_length"] = max_length

            if "eval_strategy" in sft_fields:
                config_kwargs["eval_strategy"] = eval_strategy
            elif "evaluation_strategy" in sft_fields:
                config_kwargs["evaluation_strategy"] = eval_strategy

            if has_eval:
                config_kwargs["eval_steps"] = eval_steps
                config_kwargs["save_strategy"] = "steps"
                config_kwargs["save_steps"] = eval_steps
                config_kwargs["load_best_model_at_end"] = load_best_model_at_end
                if load_best_model_at_end:
                    config_kwargs["metric_for_best_model"] = "loss"
            else:
                config_kwargs["save_strategy"] = "epoch"
                config_kwargs["load_best_model_at_end"] = False

            sft_config = SFTConfig(**config_kwargs)

            trainer_kwargs: dict[str, Any] = {
                "model": self.model,
                "train_dataset": train_dataset,
                "eval_dataset": eval_dataset,
                "args": sft_config,
            }
            sft_init_params = inspect.signature(SFTTrainer.__init__).parameters
            if "processing_class" in sft_init_params:
                trainer_kwargs["processing_class"] = self.tokenizer
            elif "tokenizer" in sft_init_params:
                trainer_kwargs["tokenizer"] = self.tokenizer

            trainer = SFTTrainer(**trainer_kwargs)

            # TRL casts quantized trainable LoRA parameters to bfloat16 regardless of args.
            # On pre-Ampere CUDA GPUs (e.g. Tesla T4 SM 7.5) running fp16, restore float32
            # so GradScaler unscaling works and BF16-only CUDA kernels are not invoked.
            if dev_name == "cuda" and fp16 and not bf16 and trainer.model is not None:
                for param in trainer.model.parameters():
                    if param.requires_grad and param.dtype == torch.bfloat16:
                        param.data = param.data.to(torch.float32)

            logger.info(
                "Starting unsupervised CPT training",
                extra={
                    "resume_from_checkpoint": resolved_resume,
                    "init_adapter": self.init_adapter_path,
                    "train_docs": len(train_dataset),
                },
            )
            with tracer.start_as_current_span("slm.cpt.train") as train_span:
                train_result = trainer.train(resume_from_checkpoint=resolved_resume)
                for k, v in train_result.metrics.items():
                    if isinstance(v, (int, float)):
                        train_span.set_attribute(f"slm.train.{k}", v)

            rel_out_dir = to_relative_path(self.output_dir) or str(self.output_dir)
            logger.info("Saving CPT adapter", extra={"output_dir": rel_out_dir})
            trainer.save_model(str(self.output_dir))
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(str(self.output_dir))

            metrics = dict(train_result.metrics)
            trainer.log_metrics("train", metrics)
            trainer.save_metrics("train", metrics)
            trainer.save_state()

            if eval_dataset is not None:
                logger.info("Running final unsupervised CPT evaluation on validation split")
                with tracer.start_as_current_span("slm.cpt.eval") as eval_span:
                    eval_metrics = trainer.evaluate()
                    eval_loss = eval_metrics.get("eval_loss")
                    if isinstance(eval_loss, (int, float)):
                        eval_metrics["eval_perplexity"] = round(
                            math.exp(min(float(eval_loss), 20.0)), 4
                        )
                    for k, v in eval_metrics.items():
                        if isinstance(v, (int, float)):
                            eval_span.set_attribute(f"slm.eval.{k}", v)
                trainer.log_metrics("eval", eval_metrics)
                trainer.save_metrics("eval", eval_metrics)
                metrics.update(eval_metrics)

            del trainer
            clear_device_cache()

            dataset_info: dict[str, int] = {"train_documents": len(train_dataset)}
            if eval_dataset is not None:
                dataset_info["eval_documents"] = len(eval_dataset)

            training_params = {
                "training_mode": "unsupervised_cpt",
                "dataset_text_field": dataset_text_field,
                "packing": packing,
                "num_train_epochs": num_train_epochs,
                "per_device_train_batch_size": per_device_train_batch_size,
                "per_device_eval_batch_size": eval_batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "learning_rate": learning_rate,
                "max_length": max_length,
                "warmup_ratio": warmup_ratio,
                "gradient_checkpointing": effective_grad_ckpt,
                "eval_steps": eval_steps if has_eval else None,
                "device": dev_name,
            }
            lineage = {
                "init_adapter_path": to_relative_path(self.init_adapter_path)
                if self.init_adapter_path
                else None,
                "resume_from_checkpoint": to_relative_path(resolved_resume)
                if resolved_resume
                else None,
            }
            self._write_run_metadata(
                metrics,
                description=run_description,
                dataset_info=dataset_info,
                training_params=training_params,
                lineage=lineage,
            )
            sanitize_run_output_paths(self.output_dir)
            self._update_latest_symlink()

            metrics["run_id"] = self.run_id
            metrics["training_mode"] = "unsupervised_cpt"
            metrics["tuning_mode"] = self.tuning_mode
            if run_description:
                metrics["description"] = run_description
            if self.init_adapter_path:
                metrics["init_adapter_path"] = (
                    to_relative_path(self.init_adapter_path) or self.init_adapter_path
                )
            if resolved_resume:
                metrics["resume_from_checkpoint"] = (
                    to_relative_path(resolved_resume) or resolved_resume
                )
            metrics["output_dir"] = rel_out_dir
            if self.versioned:
                metrics["latest_path"] = to_relative_path(self.latest_path) or str(self.latest_path)

            return metrics
