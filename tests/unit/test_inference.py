"""Unit tests for peaceful Hinglish GitaQAEngine fallback, CPT perplexity, and batching."""

from __future__ import annotations

import json

import torch
from transformers import GenerationConfig, PretrainedConfig, PreTrainedModel

from slm_gita.inference.engine import GitaQAEngine
from slm_gita.retrieval.retriever import GitaRetriever
from slm_gita.training.metrics import is_hinglish_text


def test_engine_fallback_hinglish_and_english_grounded_responses(sample_verses, sample_chapters):
    retriever = GitaRetriever(sample_verses, sample_chapters)
    engine = GitaQAEngine(
        retriever=retriever, load_model_weights=False, response_language="hinglish"
    )

    res = engine.ask("Fal ki chinta kiye bina karm kaise kare?")
    assert res["grounded"] is True
    assert res["language"] == "hinglish"
    assert res["fallback_used"] is True
    assert res["verification"]["is_verified"] is True
    assert any(c["verse_id"] == "BG 2.47" for c in res["citations"])
    assert "[BG 2.47]" in res["answer"]
    assert is_hinglish_text(res["answer"]) is True

    res_en = engine.ask("What does BG 2.47 teach about duty?", language="english")
    assert res_en["grounded"] is True
    assert res_en["language"] == "english"
    assert "[BG 2.47]" in res_en["answer"]

    ood = engine.ask("How do I configure Redis sentinel cluster failover?")
    assert ood["grounded"] is False
    assert ood["citations"] == []
    assert ood["verification"]["is_verified"] is True
    assert is_hinglish_text(ood["answer"]) is True


def test_format_prompt_disables_qwen_thinking_and_handles_legacy(sample_verses, sample_chapters):
    retriever = GitaRetriever(sample_verses, sample_chapters)
    engine = GitaQAEngine(retriever=retriever, load_model_weights=False, enable_thinking=False)
    msgs = engine.build_prompt_messages("Question: Mann ko shant kaise kare?", language="hinglish")
    assert "Hinglish" in msgs[0]["content"]

    class _QwenLikeTokenizer:
        def apply_chat_template(
            self,
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        ):
            assert tokenize is False
            assert add_generation_prompt is True
            return (
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                if not enable_thinking
                else "<|im_start|>assistant\n<think>\n"
            )

    engine.tokenizer = _QwenLikeTokenizer()
    assert engine.format_prompt(msgs).endswith("<think>\n\n</think>\n\n")

    class _LegacyTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return f"PROMPT:{messages[-1]['content']}"

    engine.tokenizer = _LegacyTokenizer()
    assert engine.format_prompt(msgs) == "PROMPT:Question: Mann ko shant kaise kare?"


def test_ask_batch_left_padding_and_oom_backoff(sample_verses, sample_chapters):
    retriever = GitaRetriever(sample_verses, sample_chapters)
    engine = GitaQAEngine(retriever=retriever, load_model_weights=False)
    engine.device = torch.device("cpu")
    engine.enable_thinking = False

    valid_json = json.dumps(
        {
            "grounded": True,
            "answer": "Shanti se samjhein [BG 2.47]: karm karne mein hi adhikar hai, phal ki chinta na karein.",
            "citations": [
                {
                    "verse_id": "BG 2.47",
                    "quote": "karm karne maatr mein tumhara adhikaar hai, phal mein kabhi nahin.",
                }
            ],
            "themes": ["karma_yoga", "nishkama_karma"],
        }
    )

    class _BatchTokenizer:
        pad_token_id = 0
        eos_token_id = 1
        padding_side = "right"

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        ):
            return messages[-1]["content"]

        def __call__(
            self, prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536
        ):
            batch = len(prompts)

            class _Batch(dict):
                def to(self, device):
                    return self

            return _Batch(
                {
                    "input_ids": torch.tensor([[10, 11, 12]] * batch),
                    "attention_mask": torch.tensor([[1, 1, 1]] * batch),
                }
            )

        def decode(self, token_ids, skip_special_tokens=True):
            return valid_json

    call_sizes: list[int] = []

    class _OOMOnceModel:
        def generate(self, input_ids, **kwargs):
            bs = input_ids.shape[0]
            call_sizes.append(bs)
            if bs > 1:
                raise RuntimeError("MPS backend out of memory")
            return torch.cat([input_ids, torch.tensor([[20, 21]] * bs)], dim=1)

    engine.tokenizer = _BatchTokenizer()
    engine.model = _OOMOnceModel()

    results = engine.ask_batch(
        ["BG 2.47 samjhao", "Fal ki chinta kiye bina karm kaise kare?"],
        top_k=4,
        batch_size=2,
        language="hinglish",
    )
    assert call_sizes == [2, 1, 1]
    assert len(results) == 2
    assert all(r["grounded"] is True and r["fallback_used"] is False for r in results)
    assert all(r["verification"]["is_verified"] is True for r in results)


def test_evaluate_cpt_perplexity(sample_verses, sample_chapters):
    class _Cfg(PretrainedConfig):
        model_type = "tiny_cpt"
        vocab_size = 50
        hidden_size = 8

    class _TinyLM(PreTrainedModel):
        config_class = _Cfg

        def __init__(self, cfg):
            super().__init__(cfg)
            self.emb = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size)
            self.generation_config = GenerationConfig()

        def forward(self, input_ids=None, labels=None, **kwargs):
            from transformers.modeling_outputs import CausalLMOutputWithPast

            logits = self.head(self.emb(input_ids))
            loss = None
            if labels is not None:
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(-1, self.config.vocab_size),
                    labels[:, 1:].reshape(-1),
                )
            return CausalLMOutputWithPast(loss=loss, logits=logits)

    class _TinyTok:
        def __call__(self, text, return_tensors="pt", truncation=True, max_length=1024):
            class _Batch(dict):
                def to(self, device):
                    return self

            return _Batch({"input_ids": torch.tensor([[1, 2, 3, 4, 5]])})

    retriever = GitaRetriever(sample_verses, sample_chapters)
    engine = GitaQAEngine(retriever=retriever, load_model_weights=False)
    engine.device = torch.device("cpu")
    engine.model = _TinyLM(_Cfg())
    engine.tokenizer = _TinyTok()

    report = engine.evaluate_cpt_perplexity(["[BG 2.47] karm karo", "[BG 6.35] mann shant karo"])
    assert report.evaluated_samples == 2
    assert report.total_tokens == 8
    assert report.perplexity >= 1.0
