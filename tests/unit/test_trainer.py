"""Unit tests for the Unsupervised CPT training pipeline and run versioning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from datasets import Dataset, DatasetDict
from torch import nn
from transformers import (
    GenerationConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)

from slm_gita.models.model_loader import (
    get_lora_config,
    resolve_adapter_path,
    resolve_quantization_settings_from_config,
    resolve_tuning_mode,
)
from slm_gita.training.trainer import (
    GitaCPTTrainingPipeline,
    list_training_runs,
    sanitize_run_output_paths,
)


class DummyConfig(PretrainedConfig):
    model_type = "dummy"
    vocab_size = 200
    hidden_size = 16


class DummyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 200, hidden_size: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids=None, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPast

        return BaseModelOutputWithPast(last_hidden_state=self.proj(self.embed(input_ids)))


class DummyModel(PreTrainedModel):
    config_class = DummyConfig
    base_model_prefix = "model"

    def __init__(self, config):
        super().__init__(config)
        self.model = DummyBackbone(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.generation_config = GenerationConfig()

    def get_output_embeddings(self):
        return self.lm_head

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}

    def forward(self, input_ids=None, labels=None, **kwargs):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        outputs = self.model(input_ids=input_ids, **kwargs)
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)


@pytest.fixture
def dummy_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    tok = Tokenizer(
        WordLevel(
            {
                "<unk>": 0,
                "<pad>": 1,
                "<eos>": 2,
                "[BG": 3,
                "2.47]": 4,
                "karm": 5,
                "shanti": 6,
                "mann": 7,
                "prem": 8,
            },
            unk_token="<unk>",
        )
    )
    tok.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok)
    tokenizer.pad_token = "<pad>"
    tokenizer.eos_token = "<eos>"
    return tokenizer


def test_cpt_rejects_supervised_messages_dataset(tmp_path: Path, dummy_tokenizer):
    pipeline = GitaCPTTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=tmp_path / "cpt_out",
    )
    pipeline.model = DummyModel(DummyConfig())
    pipeline.tokenizer = dummy_tokenizer

    supervised_ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "user", "content": "Q"},
                            {"role": "assistant", "content": "A"},
                        ]
                    }
                ]
            )
        }
    )
    with pytest.raises(ValueError, match="Unsupervised CPT expects raw plain-text field 'text'"):
        pipeline.train(dataset=supervised_ds, gradient_checkpointing=False)


def test_lora_and_quantization_resolution():
    cfg = get_lora_config(r=16, lora_alpha=32)
    assert cfg.target_modules == "all-linear"

    assert resolve_tuning_mode() == ("qlora", True, False)
    assert resolve_tuning_mode(use_4bit=False) == ("lora", False, False)

    resolved = resolve_quantization_settings_from_config(
        {"model": {"tuning_mode": "qlora"}, "qlora": {"bits": 4, "quant_type": "nf4"}},
        cli_tuning_mode="lora",
    )
    assert resolved["tuning_mode"] == "lora"
    assert resolved["use_4bit"] is False


def test_versioned_cpt_pipeline_runs_with_dummy_model(tmp_path: Path, dummy_tokenizer):
    out_dir = tmp_path / "qwen-gita-cpt-qlora"
    pipeline = GitaCPTTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=out_dir,
        versioned=True,
        run_name="run_cpt_01",
        description="Unsupervised CPT unit test run",
    )
    pipeline.model = DummyModel(DummyConfig())
    pipeline.tokenizer = dummy_tokenizer

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "text": "[BG 2.47] karm shanti mann prem",
                        "doc_type": "hinglish_contemplation",
                        "chapter": 2,
                    }
                ]
            ),
            "validation": Dataset.from_list(
                [
                    {
                        "text": "[BG 2.47] mann shanti karm",
                        "doc_type": "verse_bilingual",
                        "chapter": 2,
                    }
                ]
            ),
        }
    )

    metrics = pipeline.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_length=64,
        eval_steps=1,
        gradient_checkpointing=False,
    )
    assert metrics["run_id"] == "run_cpt_01"
    assert metrics["training_mode"] == "unsupervised_cpt"
    assert metrics["tuning_mode"] == "qlora"
    assert "eval_perplexity" in metrics
    assert (out_dir / "latest" / "run_metadata.json").exists()

    runs = list_training_runs(out_dir)
    assert len(runs) == 1
    assert runs[0]["is_latest"] is True
    assert runs[0]["training_mode"] == "unsupervised_cpt"

    (out_dir / "runs" / "run_cpt_01" / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert resolve_adapter_path(out_dir) is not None
    assert sanitize_run_output_paths(out_dir / "runs" / "run_cpt_01") >= 0
    meta = json.loads((out_dir / "runs" / "run_cpt_01" / "run_metadata.json").read_text())
    assert meta["description"] == "Unsupervised CPT unit test run"
    assert meta["training_params"]["training_mode"] == "unsupervised_cpt"
