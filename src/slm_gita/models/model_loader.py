"""Model loading, tokenizer preparation, and LoRA/PEFT configuration for Qwen models."""

from __future__ import annotations

import gc
import importlib
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from slm_gita.core.config import settings, to_relative_path
from slm_gita.core.logging import get_logger

logger = get_logger(__name__)

_COMPUTE_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_tuning_mode(
    tuning_mode: str | None = None,
    use_4bit: bool | None = None,
    use_8bit: bool | None = None,
    qlora_bits: int | None = None,
) -> tuple[str, bool, bool]:
    """Normalize high-level ``tuning_mode`` ('lora' | 'qlora') and bit flags."""
    mode = tuning_mode.strip().lower() if tuning_mode is not None else None
    if mode is not None and mode not in ("lora", "qlora"):
        raise ValueError(f"Unsupported tuning_mode={tuning_mode!r}. Expected 'lora' or 'qlora'.")
    if qlora_bits is not None and qlora_bits not in (4, 8):
        raise ValueError(f"Unsupported qlora_bits={qlora_bits!r}. Expected 4 or 8.")
    if use_4bit and use_8bit:
        raise ValueError("Cannot enable both use_4bit=True and use_8bit=True simultaneously.")

    if mode == "lora":
        if use_4bit or use_8bit:
            raise ValueError(
                "Conflicting settings: tuning_mode='lora' cannot be combined with "
                "use_4bit=True or use_8bit=True."
            )
        return "lora", False, False

    if mode == "qlora":
        if use_8bit is True:
            if qlora_bits == 4:
                raise ValueError(
                    "Conflicting settings: use_8bit=True cannot be combined with qlora_bits=4."
                )
            return "qlora", False, True
        if use_4bit is True:
            if qlora_bits == 8:
                raise ValueError(
                    "Conflicting settings: use_4bit=True cannot be combined with qlora_bits=8."
                )
            return "qlora", True, False
        if qlora_bits == 8:
            return "qlora", False, True
        return "qlora", True, False

    if use_4bit is True:
        return "qlora", True, False
    if use_8bit is True:
        return "qlora", False, True
    if use_4bit is False and use_8bit is not True:
        return "lora", False, False
    if qlora_bits == 8:
        return "qlora", False, True
    return "qlora", True, False


def resolve_quantization_settings_from_config(
    raw_cfg: dict[str, Any] | None = None,
    *,
    cli_tuning_mode: str | None = None,
    cli_use_4bit: bool | None = None,
    cli_use_8bit: bool | None = None,
    cli_qlora_bits: int | None = None,
    cli_quant_type: str | None = None,
    cli_double_quant: bool | None = None,
    cli_compute_dtype: str | None = None,
) -> dict[str, Any]:
    """Merge CLI overrides > YAML config > environment settings for LoRA/QLoRA."""
    m_cfg = (raw_cfg or {}).get("model", {})
    q_cfg = (raw_cfg or {}).get("qlora", {})

    yaml_mode = m_cfg.get("tuning_mode")
    yaml_4bit = m_cfg.get("use_4bit")
    yaml_8bit = m_cfg.get("use_8bit")
    yaml_bits = q_cfg.get("bits")

    if cli_tuning_mode is not None:
        effective_mode = cli_tuning_mode
        effective_4bit = cli_use_4bit
        effective_8bit = cli_use_8bit
        effective_bits = cli_qlora_bits if cli_qlora_bits is not None else yaml_bits
    elif cli_use_4bit is True:
        effective_mode = "qlora"
        effective_4bit = True
        effective_8bit = cli_use_8bit
        effective_bits = 4 if cli_qlora_bits is None else cli_qlora_bits
    elif cli_use_8bit is True:
        effective_mode = "qlora"
        effective_4bit = False
        effective_8bit = True
        effective_bits = 8 if cli_qlora_bits is None else cli_qlora_bits
    elif cli_use_4bit is False:
        effective_mode = "qlora" if (cli_qlora_bits == 8) else "lora"
        effective_4bit = False
        effective_8bit = cli_use_8bit if cli_use_8bit is not None else (cli_qlora_bits == 8)
        effective_bits = cli_qlora_bits
    elif yaml_mode is not None or yaml_4bit is not None or yaml_8bit is not None:
        effective_mode = yaml_mode
        effective_4bit = yaml_4bit
        effective_8bit = yaml_8bit
        effective_bits = cli_qlora_bits if cli_qlora_bits is not None else yaml_bits
    else:
        effective_mode = settings.tuning_mode
        effective_4bit = settings.use_4bit
        effective_8bit = settings.use_8bit
        effective_bits = cli_qlora_bits if cli_qlora_bits is not None else settings.qlora_bits

    tuning_mode, use_4bit, use_8bit = resolve_tuning_mode(
        tuning_mode=effective_mode,
        use_4bit=effective_4bit,
        use_8bit=effective_8bit,
        qlora_bits=int(effective_bits) if effective_bits is not None else None,
    )

    quant_type = str(
        cli_quant_type
        if cli_quant_type is not None
        else q_cfg.get("quant_type", settings.qlora_quant_type)
    ).lower()
    if quant_type not in ("nf4", "fp4"):
        raise ValueError(
            f"Unsupported bnb_4bit_quant_type={quant_type!r}; expected 'nf4' or 'fp4'."
        )

    double_quant_val = (
        cli_double_quant
        if cli_double_quant is not None
        else q_cfg.get("double_quant", settings.qlora_double_quant)
    )
    compute_dtype = str(
        cli_compute_dtype
        if cli_compute_dtype is not None
        else q_cfg.get("compute_dtype", settings.qlora_compute_dtype)
    ).lower()

    return {
        "tuning_mode": tuning_mode,
        "use_4bit": use_4bit,
        "use_8bit": use_8bit,
        "qlora_bits": 8 if use_8bit else 4,
        "bnb_4bit_quant_type": quant_type,
        "bnb_4bit_use_double_quant": bool(double_quant_val),
        "bnb_4bit_compute_dtype": compute_dtype,
    }


def resolve_compute_dtype(
    compute_dtype: str | torch.dtype | None,
    default_dtype: torch.dtype,
) -> torch.dtype:
    """Resolve QLoRA compute dtype ('auto' or explicit dtype name/object)."""
    if compute_dtype is None:
        return default_dtype
    if isinstance(compute_dtype, torch.dtype):
        return compute_dtype
    normalized = compute_dtype.strip().lower()
    if normalized == "auto":
        return default_dtype
    if normalized in _COMPUTE_DTYPE_ALIASES:
        return _COMPUTE_DTYPE_ALIASES[normalized]
    raise ValueError(
        f"Unsupported compute_dtype={compute_dtype!r}. "
        "Expected 'auto', 'bfloat16', 'float16', or 'float32'."
    )


def validate_quantization_support(
    use_4bit: bool = False,
    use_8bit: bool = False,
    device_name: str | None = None,
) -> None:
    """Fail fast with actionable guidance when QLoRA dependencies or backend support are missing."""
    if use_4bit and use_8bit:
        raise ValueError("Cannot enable both use_4bit and use_8bit simultaneously.")
    if not (use_4bit or use_8bit):
        return

    dev_name = device_name or get_device_and_dtype()[2]
    bits_label = "4-bit" if use_4bit else "8-bit"

    try:
        bnb = importlib.import_module("bitsandbytes")
    except ImportError as exc:
        if dev_name == "mps":
            hint = (
                "Install a multi-backend bitsandbytes build supporting Apple Silicon MPS "
                "(e.g. `uv pip install 'bitsandbytes>=0.50.2'`), or switch to standard LoRA (`--mode lora`)."
            )
        elif dev_name == "cuda":
            hint = (
                "Install CUDA dependencies via `uv sync --extra cuda`, or switch to `--mode lora`."
            )
        else:
            hint = "Install `bitsandbytes`, or switch to `--mode lora`."
        raise ImportError(
            f"QLoRA ({bits_label} quantization) requested on device '{dev_name}', "
            f"but 'bitsandbytes' is not installed. {hint}"
        ) from exc

    supported_devices = getattr(bnb, "supported_torch_devices", None)
    if supported_devices is not None and dev_name not in supported_devices:
        raise RuntimeError(
            f"QLoRA ({bits_label} quantization) requested on device '{dev_name}', "
            f"but installed bitsandbytes ({getattr(bnb, '__version__', 'unknown')}) only supports "
            f"{sorted(supported_devices)}. Switch to `--mode lora` or upgrade bitsandbytes."
        )


def resolve_latest_run_dir(base_dir: str | Path) -> Path | None:
    """Resolve the latest versioned run directory via ``latest`` symlink or ``latest_run.txt``."""
    base = Path(base_dir)
    latest = base / "latest"
    if latest.exists():
        return latest.resolve()

    pointer_file = base / "latest_run.txt"
    if pointer_file.is_file():
        raw_target = pointer_file.read_text(encoding="utf-8").strip()
        if raw_target:
            target = Path(raw_target)
            if not target.is_absolute():
                target = base / target
            if target.exists():
                return target.resolve()
    return None


def resolve_adapter_path(adapter_path: str | Path | None) -> str | None:
    """Resolve an adapter directory, transparently supporting ``latest`` symlinks and pointers."""
    if adapter_path is None:
        return None
    raw = str(adapter_path).strip()
    if not raw:
        return None

    candidate = Path(raw)
    latest_dir = resolve_latest_run_dir(candidate)
    if latest_dir is not None and (latest_dir / "adapter_config.json").exists():
        return to_relative_path(latest_dir) or str(latest_dir)
    if candidate.exists():
        resolved_target = candidate.resolve()
        return to_relative_path(resolved_target) or str(resolved_target)
    return to_relative_path(raw) or raw


def clear_device_cache() -> None:
    """Run garbage collection and empty PyTorch MPS/CUDA allocator caches."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def cuda_supports_native_bf16() -> bool:
    """Return True only when CUDA hardware natively supports BF16 (Ampere SM >= 8.0)."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return int(getattr(props, "major", 0)) >= 8


def get_from_pretrained_dtype_kwargs(dtype: torch.dtype) -> dict[str, torch.dtype]:
    """Return ``dtype`` (transformers >= 4.56) or ``torch_dtype`` without deprecation warnings."""
    import transformers
    from packaging.version import Version

    key = "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"
    return {key: dtype}


def get_device_and_dtype() -> tuple[torch.device, torch.dtype, str]:
    """Detect available compute device and optimal floating point precision."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16 if cuda_supports_native_bf16() else torch.float16
        return device, dtype, "cuda"
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16, "mps"
    return torch.device("cpu"), torch.float32, "cpu"


def load_tokenizer(
    model_id: str = "Qwen/Qwen3.5-4B",
    trust_remote_code: bool = True,
    revision: str | None = None,
) -> PreTrainedTokenizer:
    """Load and configure tokenizer for Qwen models."""
    logger.info("Loading tokenizer", extra={"model_id": model_id, "revision": revision})
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
        use_fast=True,
        revision=revision,
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|extra_0|>"})
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(
    model_id: str = "Qwen/Qwen3.5-4B",
    use_4bit: bool = False,
    use_8bit: bool = False,
    device_map: str | None = None,
    trust_remote_code: bool = True,
    torch_dtype: torch.dtype | None = None,
    revision: str | None = None,
    bnb_4bit_quant_type: str = "nf4",
    bnb_4bit_use_double_quant: bool = True,
    bnb_4bit_compute_dtype: str | torch.dtype | None = "auto",
) -> PreTrainedModel:
    """Load base Qwen model with optional 4-bit/8-bit QLoRA quantization."""
    device, default_dtype, dev_name = get_device_and_dtype()
    selected_dtype = torch_dtype or default_dtype

    validate_quantization_support(use_4bit=use_4bit, use_8bit=use_8bit, device_name=dev_name)

    quant_config = None
    if use_4bit or use_8bit:
        from transformers import BitsAndBytesConfig

        if bnb_4bit_quant_type not in ("nf4", "fp4"):
            raise ValueError(
                f"Invalid bnb_4bit_quant_type={bnb_4bit_quant_type!r}; expected 'nf4' or 'fp4'."
            )
        compute_dtype = resolve_compute_dtype(bnb_4bit_compute_dtype, selected_dtype)
        if use_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        elif use_8bit:
            quant_config = BitsAndBytesConfig(load_in_8bit=True)

    logger.info(
        "Loading model",
        extra={
            "model_id": model_id,
            "device": dev_name,
            "dtype": str(selected_dtype),
            "use_4bit": use_4bit,
            "use_8bit": use_8bit,
            "revision": revision,
        },
    )
    kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        **get_from_pretrained_dtype_kwargs(selected_dtype),
        "low_cpu_mem_usage": True,
    }
    if revision:
        kwargs["revision"] = revision

    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
        kwargs["device_map"] = device_map or ("auto" if dev_name == "cuda" else dev_name)
    elif dev_name == "cuda":
        kwargs["device_map"] = device_map or "auto"

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    if dev_name in ("mps", "cpu") and quant_config is None:
        model = model.to(device)

    return model


def get_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: list[str] | str | None = None,
) -> LoraConfig:
    """Create PEFT LoRA configuration tuned for Qwen3.5 hybrid & standard Qwen models."""
    if target_modules is None:
        target_modules = "all-linear"

    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


def setup_peft_model(
    model: PreTrainedModel,
    lora_config: LoraConfig | None = None,
    is_quantized: bool = False,
    adapter_path: str | Path | None = None,
) -> PeftModel:
    """Wrap model with a fresh or resumed LoRA adapter and log trainable parameter stats."""
    if is_quantized:
        model = prepare_model_for_kbit_training(model)

    resolved_adapter = resolve_adapter_path(adapter_path)
    if resolved_adapter is not None:
        if not (Path(resolved_adapter) / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"Adapter checkpoint not found (missing adapter_config.json): {resolved_adapter}"
            )
        logger.info(
            "Loading existing LoRA adapter in trainable mode",
            extra={"adapter_path": resolved_adapter},
        )
        peft_model = PeftModel.from_pretrained(model, resolved_adapter, is_trainable=True)
    else:
        config = lora_config or get_lora_config()
        peft_model = get_peft_model(model, config)

    trainable_params, all_params = peft_model.get_nb_trainable_parameters()
    logger.info(
        f"Trainable params: {trainable_params:,} || "
        f"All params: {all_params:,} || "
        f"Trainable %: {100 * trainable_params / all_params:.3f}%"
    )
    return peft_model
