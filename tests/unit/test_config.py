"""Unit tests for centralized settings and YAML configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from slm_gita.core.config import (
    PROJECT_ROOT,
    load_yaml_config,
    resolve_training_settings_from_config,
    settings,
    strip_repo_path_prefix,
    to_relative_path,
)


def test_load_generation_yaml_config():
    cfg = load_yaml_config(PROJECT_ROOT / "config" / "generation_config.yaml")
    assert cfg["dataset"]["seed"] == 42
    assert cfg["dataset"]["window_size"] == 3
    assert cfg["dataset"]["holdout_eval_verses"] is True
    assert "hinglish_contemplation_ratio" in cfg["distribution"]


def test_load_train_yaml_config():
    cfg = load_yaml_config(PROJECT_ROOT / "config" / "train_config.yaml")
    assert cfg["model"]["model_id"] == "Qwen/Qwen3.5-4B"
    assert cfg["model"]["tuning_mode"] == "qlora"
    assert cfg["qlora"]["bits"] == 4
    assert cfg["qlora"]["quant_type"] == "nf4"
    assert cfg["qlora"]["double_quant"] is True
    assert cfg["lora"]["r"] == 16
    assert cfg["lora"]["target_modules"] == "all-linear"
    assert cfg["training"]["dataset_text_field"] == "text"
    assert cfg["training"]["max_length"] == 1024
    assert cfg["training"]["learning_rate"] == 1e-4
    assert cfg["training"]["output_dir"] == "./output/qwen-gita-cpt-qlora"
    assert "completion_only_loss" not in cfg["training"]


def test_load_yaml_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_yaml_config(tmp_path / "does_not_exist.yaml")


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SLM_MODEL_ID", "Qwen/Qwen3.5-2B")
    monkeypatch.setenv("SLM_MAX_NEW_TOKENS", "256")
    monkeypatch.setenv("SLM_TOP_K", "6")
    monkeypatch.setenv("SLM_RESPONSE_LANGUAGE", "english")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "slm-gita-custom")
    assert settings.model_id == "Qwen/Qwen3.5-2B"
    assert settings.max_new_tokens == 256
    assert settings.top_k == 6
    assert settings.response_language == "english"
    assert settings.otel_service_name == "slm-gita-custom"

    monkeypatch.setenv("SLM_RESPONSE_LANGUAGE", "spanish")
    with pytest.raises(ValueError, match="Invalid SLM_RESPONSE_LANGUAGE"):
        _ = settings.response_language


def test_settings_lora_and_qlora_env_modes(monkeypatch: pytest.MonkeyPatch):
    for var in (
        "SLM_TUNING_MODE",
        "SLM_USE_4BIT",
        "SLM_USE_8BIT",
        "SLM_QLORA_BITS",
        "SLM_QLORA_QUANT_TYPE",
        "SLM_QLORA_DOUBLE_QUANT",
        "SLM_QLORA_COMPUTE_DTYPE",
    ):
        monkeypatch.delenv(var, raising=False)

    assert settings.tuning_mode == "qlora"
    assert settings.use_4bit is True
    assert settings.use_8bit is False

    monkeypatch.setenv("SLM_TUNING_MODE", "lora")
    assert settings.tuning_mode == "lora"
    assert settings.use_4bit is False

    monkeypatch.delenv("SLM_TUNING_MODE", raising=False)
    monkeypatch.setenv("SLM_USE_4BIT", "false")
    assert settings.tuning_mode == "lora"
    assert settings.use_4bit is False

    monkeypatch.delenv("SLM_USE_4BIT", raising=False)
    monkeypatch.setenv("SLM_TUNING_MODE", "qlora")
    assert settings.tuning_mode == "qlora"
    assert settings.use_4bit is True

    monkeypatch.setenv("SLM_TUNING_MODE", "invalid")
    with pytest.raises(ValueError, match="Invalid SLM_TUNING_MODE"):
        _ = settings.tuning_mode


def test_to_relative_path_and_strip_repo_prefix(tmp_path: Path):
    abs_repo_out = PROJECT_ROOT / "output" / "qwen-gita-cpt-qlora" / "runs" / "r1"
    assert to_relative_path(abs_repo_out) == "output/qwen-gita-cpt-qlora/runs/r1"
    assert to_relative_path("./output/qwen-gita-cpt-qlora") == "output/qwen-gita-cpt-qlora"

    ext_path = tmp_path / "isolated_run"
    assert to_relative_path(ext_path) == str(ext_path)

    cleaned = strip_repo_path_prefix(
        {
            "output_dir": str(abs_repo_out),
            "nested": [f"{PROJECT_ROOT}/output/qwen-gita-cpt-qlora/runs/r1/checkpoint-50"],
        }
    )
    assert cleaned["output_dir"] == "output/qwen-gita-cpt-qlora/runs/r1"
    assert cleaned["nested"][0] == "output/qwen-gita-cpt-qlora/runs/r1/checkpoint-50"


def test_resolve_training_settings_cli_overrides_yaml():
    cfg = load_yaml_config("config/train_config.yaml")
    merged = resolve_training_settings_from_config(
        cfg,
        cli_output_dir="/content/drive/MyDrive/slm-gita-qa/output/custom",
        cli_epochs=4,
        cli_learning_rate=5e-5,
    )
    assert merged["output_dir"] == "/content/drive/MyDrive/slm-gita-qa/output/custom"
    assert merged["epochs"] == 4
    assert merged["learning_rate"] == 5e-5
    assert merged["model_id"] == "Qwen/Qwen3.5-4B"
