"""Centralized application settings for SLM-Gita.

All configuration is sourced from environment variables (with sane defaults)
so there is a single source of truth across corpus ingestion, retrieval,
training, inference, and HTTP serving.

Usage
-----
    from slm_gita.core.config import load_yaml_config, settings
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def to_relative_path(path: str | Path | None, base_dir: str | Path | None = None) -> str | None:
    """Convert workspace paths to clean POSIX relative strings without local host prefixes.

    Paths outside the repository (e.g., pytest ``tmp_path`` or external mount points)
    are preserved as given.
    """
    if path is None:
        return None
    raw = str(path).strip()
    if not raw:
        return None

    candidate = Path(raw)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        roots = (
            [Path(base_dir).resolve()]
            if base_dir is not None
            else [Path.cwd().resolve(), PROJECT_ROOT]
        )
        for root in roots:
            if resolved == root:
                return "."
            if resolved.is_relative_to(root):
                return resolved.relative_to(root).as_posix()
        return raw

    try:
        resolved = candidate.resolve()
        roots = (
            [Path(base_dir).resolve()]
            if base_dir is not None
            else [PROJECT_ROOT, Path.cwd().resolve()]
        )
        for root in roots:
            if resolved == root:
                return "."
            if resolved.is_relative_to(root):
                return resolved.relative_to(root).as_posix()
    except OSError:
        pass
    return Path(os.path.normpath(raw)).as_posix()


def strip_repo_path_prefix(value: Any) -> Any:
    """Recursively strip absolute workspace prefixes from strings in metadata structures."""
    if isinstance(value, dict):
        return {k: strip_repo_path_prefix(v) for k, v in value.items()}
    if isinstance(value, list):
        return [strip_repo_path_prefix(v) for v in value]
    if isinstance(value, Path):
        return to_relative_path(value) or str(value)
    if isinstance(value, str):
        roots = {PROJECT_ROOT.as_posix(), Path.cwd().resolve().as_posix()}
        out = value
        for root in roots:
            prefix = f"{root.rstrip('/')}/"
            if prefix in out:
                out = out.replace(prefix, "")
            elif out == root:
                out = "."
        return out
    return value


try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


class Settings:
    """Application-wide configuration derived from environment variables."""

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    @property
    def model_id(self) -> str:
        return os.getenv("SLM_MODEL_ID", "Qwen/Qwen3.5-4B")

    @property
    def model_revision(self) -> str | None:
        return os.getenv("SLM_MODEL_REVISION") or None

    @property
    def adapter_path(self) -> str | None:
        return os.getenv("SLM_ADAPTER_PATH") or None

    # ------------------------------------------------------------------
    # Training / Quantization (LoRA vs QLoRA)
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_bool_env(name: str) -> bool | None:
        raw = os.getenv(name, "").strip().lower()
        if raw in ("true", "1", "yes"):
            return True
        if raw in ("false", "0", "no"):
            return False
        return None

    @property
    def tuning_mode(self) -> str:
        """Fine-tuning adaptation method: 'qlora' (default, quantized) or 'lora' (unquantized)."""
        explicit = os.getenv("SLM_TUNING_MODE", "").strip().lower()
        parsed_4 = self._parse_bool_env("SLM_USE_4BIT")
        parsed_8 = self._parse_bool_env("SLM_USE_8BIT")
        use_4 = parsed_4 is True
        use_8 = parsed_8 is True
        if use_4 and use_8:
            raise ValueError("Cannot set both SLM_USE_4BIT=true and SLM_USE_8BIT=true.")
        if explicit:
            if explicit not in ("lora", "qlora"):
                raise ValueError(
                    f"Invalid SLM_TUNING_MODE={explicit!r}; expected 'lora' or 'qlora'."
                )
            if explicit == "lora" and (use_4 or use_8):
                raise ValueError(
                    "Conflicting settings: SLM_TUNING_MODE='lora' cannot be combined with "
                    "SLM_USE_4BIT=true or SLM_USE_8BIT=true."
                )
            return explicit
        if use_4 or use_8:
            return "qlora"
        if parsed_4 is False and parsed_8 is not True:
            return "lora"
        return "qlora"

    @property
    def qlora_bits(self) -> int:
        raw = os.getenv("SLM_QLORA_BITS", "").strip()
        if raw:
            bits = int(raw)
            if bits not in (4, 8):
                raise ValueError(f"Invalid SLM_QLORA_BITS={bits!r}; expected 4 or 8.")
            return bits
        if self._parse_bool_env("SLM_USE_8BIT") is True:
            return 8
        return 4

    @property
    def use_4bit(self) -> bool:
        return self.tuning_mode == "qlora" and self.qlora_bits == 4

    @property
    def use_8bit(self) -> bool:
        return self.tuning_mode == "qlora" and self.qlora_bits == 8

    @property
    def qlora_quant_type(self) -> str:
        qtype = os.getenv("SLM_QLORA_QUANT_TYPE", "nf4").strip().lower()
        if qtype not in ("nf4", "fp4"):
            raise ValueError(f"Invalid SLM_QLORA_QUANT_TYPE={qtype!r}; expected 'nf4' or 'fp4'.")
        return qtype

    @property
    def qlora_double_quant(self) -> bool:
        parsed = self._parse_bool_env("SLM_QLORA_DOUBLE_QUANT")
        return True if parsed is None else parsed

    @property
    def qlora_compute_dtype(self) -> str:
        dtype = os.getenv("SLM_QLORA_COMPUTE_DTYPE", "auto").strip().lower()
        if dtype not in ("auto", "bfloat16", "bf16", "float16", "fp16", "float32", "fp32"):
            raise ValueError(
                f"Invalid SLM_QLORA_COMPUTE_DTYPE={dtype!r}; "
                "expected auto, bfloat16, float16, or float32."
            )
        return dtype

    # ------------------------------------------------------------------
    # Corpus, Retrieval & Grounding
    # ------------------------------------------------------------------
    @property
    def corpus_path(self) -> str:
        return os.getenv("SLM_CORPUS_PATH", "data/corpus/gita_verses.jsonl")

    @property
    def chapters_path(self) -> str:
        return os.getenv("SLM_CHAPTERS_PATH", "data/corpus/gita_chapters.jsonl")

    @property
    def top_k(self) -> int:
        return int(os.getenv("SLM_TOP_K", "4"))

    @property
    def min_retrieval_score(self) -> float:
        return float(os.getenv("SLM_MIN_RETRIEVAL_SCORE", "0.15"))

    @property
    def embedding_model(self) -> str | None:
        raw = os.getenv("SLM_EMBEDDING_MODEL", "none").strip()
        if not raw or raw.lower() in ("none", "null", "false"):
            return None
        return raw

    @property
    def embedding_weight(self) -> float:
        return float(os.getenv("SLM_EMBEDDING_WEIGHT", "0.45"))

    @property
    def strict_citations(self) -> bool:
        parsed = self._parse_bool_env("SLM_STRICT_CITATIONS")
        return True if parsed is None else parsed

    @property
    def response_language(self) -> str:
        lang = os.getenv("SLM_RESPONSE_LANGUAGE", "hinglish").strip().lower()
        if lang not in ("hinglish", "english", "auto"):
            raise ValueError(
                f"Invalid SLM_RESPONSE_LANGUAGE={lang!r}; expected 'hinglish', 'english', or 'auto'."
            )
        return lang

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @property
    def max_new_tokens(self) -> int:
        return int(os.getenv("SLM_MAX_NEW_TOKENS", "512"))

    @property
    def temperature(self) -> float:
        return float(os.getenv("SLM_TEMPERATURE", "0.01"))

    @property
    def top_p(self) -> float:
        return float(os.getenv("SLM_TOP_P", "0.95"))

    @property
    def inference_use_4bit(self) -> bool:
        return os.getenv("SLM_INFERENCE_USE_4BIT", "false").lower() in ("true", "1", "yes")

    # ------------------------------------------------------------------
    # Server
    # ------------------------------------------------------------------
    @property
    def lazy_load(self) -> bool:
        return os.getenv("SLM_LAZY_LOAD", "false").lower() in ("true", "1", "yes")

    @property
    def cors_origins(self) -> list[str]:
        raw = os.getenv("SLM_CORS_ORIGINS", "http://localhost:3000")
        return [o.strip() for o in raw.split(",") if o.strip()]

    @property
    def api_key(self) -> str | None:
        return os.getenv("SLM_API_KEY") or None

    @property
    def inference_threads(self) -> int:
        return int(os.getenv("SLM_INFERENCE_THREADS", "2"))

    @property
    def drain_seconds(self) -> int:
        return int(os.getenv("SLM_DRAIN_SECONDS", "10"))

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    @property
    def log_level(self) -> str:
        return os.getenv("SLM_LOG_LEVEL", "INFO").upper()

    @property
    def log_json(self) -> bool | None:
        raw = os.getenv("SLM_LOG_JSON", "").lower()
        if raw in ("true", "1", "yes"):
            return True
        if raw in ("false", "0", "no"):
            return False
        return None

    # ------------------------------------------------------------------
    # Observability / OpenTelemetry
    # ------------------------------------------------------------------
    @property
    def environment(self) -> str:
        return os.getenv("SLM_ENVIRONMENT") or os.getenv("DEPLOYMENT_ENVIRONMENT", "development")

    @property
    def otel_enabled(self) -> bool:
        return os.getenv("SLM_OTEL_ENABLED", "true").lower() in ("true", "1", "yes")

    @property
    def otel_service_name(self) -> str:
        return os.getenv("OTEL_SERVICE_NAME") or os.getenv("SLM_OTEL_SERVICE_NAME", "slm-gita")

    @property
    def otel_otlp_endpoint(self) -> str | None:
        return os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or None

    @property
    def otel_otlp_protocol(self) -> str:
        return os.getenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf").strip().lower()

    @property
    def otel_exporter(self) -> str:
        explicit = os.getenv("SLM_OTEL_EXPORTER", "").strip().lower()
        if explicit:
            return explicit
        return "otlp" if self.otel_otlp_endpoint else "none"

    @property
    def otel_trace_sample_rate(self) -> float:
        rate = float(os.getenv("SLM_OTEL_TRACE_SAMPLE_RATE", "1.0"))
        return max(0.0, min(1.0, rate))

    @property
    def otel_metric_export_interval_ms(self) -> int:
        return int(os.getenv("SLM_OTEL_METRIC_EXPORT_INTERVAL_MS", "15000"))

    @property
    def otel_excluded_urls(self) -> str:
        return os.getenv("SLM_OTEL_EXCLUDED_URLS", "/health,/health/live,/health/ready")

    def __repr__(self) -> str:
        return (
            f"Settings(model_id={self.model_id!r}, corpus_path={self.corpus_path!r}, "
            f"lazy_load={self.lazy_load}, log_level={self.log_level!r}, "
            f"otel_exporter={self.otel_exporter!r})"
        )


settings = Settings()


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file (e.g., config/train_config.yaml)."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in YAML config: {path}")
    return data


def resolve_training_settings_from_config(
    raw_cfg: dict[str, Any] | None = None,
    *,
    cli_model_id: str | None = None,
    cli_output_dir: str | Path | None = None,
    cli_epochs: int | None = None,
    cli_batch_size: int | None = None,
    cli_grad_accum: int | None = None,
    cli_learning_rate: float | None = None,
    cli_max_length: int | None = None,
    cli_packing: bool | None = None,
    cli_lora_r: int | None = None,
    cli_lora_alpha: int | None = None,
    cli_lora_dropout: float | None = None,
    cli_versioned: bool | None = None,
    cli_description: str | None = None,
    cli_init_adapter: str | Path | None = None,
    cli_resume_from_checkpoint: str | None = None,
) -> dict[str, Any]:
    """Merge training options with strict ``CLI > YAML config > default`` precedence."""
    m_cfg = (raw_cfg or {}).get("model", {})
    l_cfg = (raw_cfg or {}).get("lora", {})
    t_cfg = (raw_cfg or {}).get("training", {})

    def _pick(cli_val: Any, yaml_val: Any, default: Any) -> Any:
        if cli_val is not None:
            return cli_val
        if yaml_val is not None:
            return yaml_val
        return default

    return {
        "model_id": str(_pick(cli_model_id, m_cfg.get("model_id"), settings.model_id)),
        "output_dir": str(
            _pick(cli_output_dir, t_cfg.get("output_dir"), "./output/qwen-gita-cpt-qlora")
        ),
        "epochs": int(_pick(cli_epochs, t_cfg.get("num_train_epochs"), 2)),
        "batch_size": int(_pick(cli_batch_size, t_cfg.get("per_device_train_batch_size"), 1)),
        "eval_batch_size": t_cfg.get("per_device_eval_batch_size"),
        "grad_accum": int(_pick(cli_grad_accum, t_cfg.get("gradient_accumulation_steps"), 16)),
        "learning_rate": float(_pick(cli_learning_rate, t_cfg.get("learning_rate"), 1e-4)),
        "max_length": int(_pick(cli_max_length, t_cfg.get("max_length"), 1024)),
        "packing": bool(_pick(cli_packing, t_cfg.get("packing"), False)),
        "dataset_text_field": str(t_cfg.get("dataset_text_field", "text")),
        "warmup_ratio": float(t_cfg.get("warmup_ratio", 0.05)),
        "logging_steps": int(t_cfg.get("logging_steps", 10)),
        "eval_steps": t_cfg.get("eval_steps", 50),
        "save_total_limit": int(t_cfg.get("save_total_limit", 2)),
        "gradient_checkpointing": t_cfg.get("gradient_checkpointing"),
        "load_best_model_at_end": bool(t_cfg.get("load_best_model_at_end", False)),
        "lora_r": int(_pick(cli_lora_r, l_cfg.get("r"), 16)),
        "lora_alpha": int(_pick(cli_lora_alpha, l_cfg.get("lora_alpha"), 32)),
        "lora_dropout": float(_pick(cli_lora_dropout, l_cfg.get("lora_dropout"), 0.05)),
        "lora_target_modules": l_cfg.get("target_modules"),
        "versioned": bool(_pick(cli_versioned, t_cfg.get("versioned"), True)),
        "description": _pick(cli_description, t_cfg.get("description"), None),
        "init_adapter_path": _pick(cli_init_adapter, t_cfg.get("init_adapter_path"), None),
        "resume_from_checkpoint": _pick(
            cli_resume_from_checkpoint, t_cfg.get("resume_from_checkpoint"), None
        ),
    }
