"""Grounded Bhagavad Gita QA inference engine with Hinglish spiritual tone & CPT perplexity eval."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import torch
from opentelemetry.trace import Status, StatusCode
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from slm_gita.core.config import settings, to_relative_path
from slm_gita.core.logging import get_logger
from slm_gita.core.telemetry import get_metrics, get_tracer
from slm_gita.data.schema import Citation, GroundedAnswer, GroundingVerification
from slm_gita.inference.verifier import verify_grounding
from slm_gita.models.model_loader import (
    clear_device_cache,
    get_device_and_dtype,
    get_from_pretrained_dtype_kwargs,
    load_model,
    resolve_adapter_path,
)
from slm_gita.retrieval.retriever import GitaRetriever, RetrievedVerse
from slm_gita.training.metrics import CPTMetricsReport, compute_cpt_metrics, is_hinglish_text

logger = get_logger(__name__)

_DEFAULT_REVISION: str | None = None

HINGLISH_SPIRITUAL_SYSTEM_PROMPT = (
    "You are a serene, compassionate Bhagavad Gita spiritual guide. "
    "Answer the user's question in warm, natural Hinglish (Hindi written in English script) with a "
    "peaceful, comforting, and uplifting spiritual tone that brings inner calm (shanti) and fulfillment (santosh). "
    "Ground every teaching strictly in the provided Bhagavad Gita passages, weave authentic spiritual "
    "terms gently, cite supporting verses inline as [BG chapter.verse], and return valid JSON matching "
    "the GroundedAnswer schema (fields: grounded, answer, citations, themes, language, abstention_reason). "
    "If the provided passages do not support an answer, set grounded=false and gently explain in Hinglish."
)

ENGLISH_SPIRITUAL_SYSTEM_PROMPT = (
    "You are a serene, compassionate Bhagavad Gita spiritual guide. "
    "Answer the user's question in clear, peaceful, and comforting English grounded strictly in the "
    "provided Bhagavad Gita passages. Cite supporting verses inline as [BG chapter.verse] and return "
    "valid JSON matching the GroundedAnswer schema. If the passages do not support an answer, set "
    "grounded=false and gently explain."
)


def _excerpt(text: str, max_len: int = 180) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_len:
        return cleaned
    cutoff = cleaned[:max_len].rsplit(" ", 1)[0].strip()
    return cutoff or cleaned[:max_len]


def _format_grounded_prompt(question: str, context: str, language: str) -> str:
    lang_note = (
        "Response Style: Peaceful, uplifting Hinglish spiritual guidance bringing shanti and santosh."
        if language == "hinglish"
        else "Response Style: Peaceful, uplifting English spiritual guidance."
    )
    return (
        f"{lang_note}\n"
        f"Question: {question.strip()}\n\n"
        f"Retrieved Bhagavad Gita Passages:\n{context.strip()}"
    )


class GitaQAEngine:
    """Production RAG + CPT-adapted SLM engine for peaceful grounded Hinglish Gita guidance."""

    SYSTEM_PROMPT = HINGLISH_SPIRITUAL_SYSTEM_PROMPT

    def __init__(
        self,
        model_id_or_path: str = "Qwen/Qwen3.5-4B",
        adapter_path: str | None = None,
        corpus_path: str | Path | None = None,
        chapters_path: str | Path | None = None,
        retriever: GitaRetriever | None = None,
        embedding_model: str | None = None,
        top_k: int | None = None,
        min_retrieval_score: float | None = None,
        strict_citations: bool | None = None,
        response_language: str | None = None,
        device: str | None = None,
        torch_dtype: torch.dtype | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.01,
        top_p: float = 0.95,
        model_revision: str | None = _DEFAULT_REVISION,
        enable_thinking: bool = False,
        use_4bit: bool = False,
        default_batch_size: int | None = None,
        load_model_weights: bool = True,
    ):
        self.model_id_or_path = (
            to_relative_path(model_id_or_path)
            if Path(model_id_or_path).exists()
            else model_id_or_path
        ) or model_id_or_path
        self.adapter_path = resolve_adapter_path(adapter_path)
        self.corpus_path = str(corpus_path or settings.corpus_path)
        self.chapters_path = str(chapters_path or settings.chapters_path)
        self.top_k = top_k if top_k is not None else settings.top_k
        self.min_retrieval_score = (
            min_retrieval_score if min_retrieval_score is not None else settings.min_retrieval_score
        )
        self.strict_citations = (
            strict_citations if strict_citations is not None else settings.strict_citations
        )
        self.response_language = (response_language or settings.response_language).strip().lower()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.model_revision = model_revision
        self.enable_thinking = enable_thinking
        self.use_4bit = use_4bit

        detected_dev, detected_dtype, _ = get_device_and_dtype()
        self.device = torch.device(device) if device else detected_dev
        self.dtype = torch_dtype or detected_dtype
        self.default_batch_size = default_batch_size or (2 if self.device.type == "mps" else 8)

        self.retriever: GitaRetriever | None = retriever
        if self.retriever is None:
            self._load_retriever(embedding_model=embedding_model)

        self.tokenizer: PreTrainedTokenizer | None = None
        self.model: PreTrainedModel | PeftModel | None = None
        if load_model_weights:
            self._load_engine()

    def _load_retriever(self, embedding_model: str | None = None) -> None:
        if not Path(self.corpus_path).exists():
            logger.warning(
                "Corpus file not found — retrieval disabled until corpus is ingested",
                extra={"corpus_path": self.corpus_path},
            )
            self.retriever = None
            return
        self.retriever = GitaRetriever.from_corpus_files(
            corpus_path=self.corpus_path,
            chapters_path=self.chapters_path,
            embedding_model=embedding_model,
        )
        logger.info(
            "Retriever ready",
            extra={
                "corpus_path": self.corpus_path,
                "verse_count": len(self.retriever.verses),
            },
        )

    def _load_engine(self) -> None:
        """Load tokenizer, base model, and optional CPT LoRA adapter."""
        tracer = get_tracer(__name__)
        with tracer.start_as_current_span("slm.engine.load") as span:
            span.set_attribute("slm.model.id", self.model_id_or_path)
            span.set_attribute("slm.device", str(self.device))
            span.set_attribute("slm.has_adapter", bool(self.adapter_path))

            logger.info(
                "Loading grounded QA inference engine",
                extra={
                    "base_model": self.model_id_or_path,
                    "revision": self.model_revision,
                    "adapter": self.adapter_path,
                },
            )

            try:
                tokenizer_source = (
                    self.adapter_path
                    if self.adapter_path
                    and (Path(self.adapter_path) / "tokenizer_config.json").exists()
                    else self.model_id_or_path
                )
                self.tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_source,
                    trust_remote_code=True,
                    use_fast=True,
                    revision=self.model_revision,
                )
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                if getattr(self, "use_4bit", False):
                    base_model = load_model(
                        model_id=self.model_id_or_path,
                        use_4bit=True,
                        torch_dtype=self.dtype,
                        revision=self.model_revision,
                    )
                else:
                    base_model = AutoModelForCausalLM.from_pretrained(
                        self.model_id_or_path,
                        **get_from_pretrained_dtype_kwargs(self.dtype),
                        trust_remote_code=True,
                        low_cpu_mem_usage=True,
                        revision=self.model_revision,
                    )

                if self.adapter_path and Path(self.adapter_path).exists():
                    logger.info(
                        "Loading CPT LoRA adapter", extra={"adapter_path": self.adapter_path}
                    )
                    self.model = PeftModel.from_pretrained(base_model, self.adapter_path)
                else:
                    self.model = base_model

                if not getattr(self, "use_4bit", False):
                    self.model.to(self.device)
                self.model.eval()
                span.set_attribute("slm.model.loaded", True)
                logger.info(
                    "Inference engine ready",
                    extra={"device": str(self.device), "dtype": str(self.dtype)},
                )
            except Exception as exc:
                span.set_attribute("slm.model.loaded", False)
                span.record_exception(exc)
                logger.warning(
                    "Model weights could not be loaded — operating in grounded extractive fallback mode",
                    extra={"error": str(exc)},
                )
                self.model = None
                self.tokenizer = None

    def release(self) -> None:
        """Unload model/tokenizer references and release device allocator caches."""
        self.model = None
        self.tokenizer = None
        clear_device_cache()

    @staticmethod
    def _is_oom_error(exc: Exception) -> bool:
        oom_cls = getattr(torch, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        return "out of memory" in str(exc).lower()

    def _empty_active_device_cache(self) -> None:
        dev_type = getattr(getattr(self, "device", None), "type", "cpu")
        if dev_type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif dev_type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Language & Prompt helpers
    # ------------------------------------------------------------------

    def _resolve_language(self, question: str, language: str | None = None) -> str:
        eff = (language or getattr(self, "response_language", "hinglish")).strip().lower()
        if eff in ("hinglish", "english"):
            return eff
        return "hinglish" if is_hinglish_text(question) else "english"

    def build_prompt_messages(
        self,
        user_prompt: str,
        *,
        language: str = "hinglish",
    ) -> list[dict[str, str]]:
        sys_prompt = (
            HINGLISH_SPIRITUAL_SYSTEM_PROMPT
            if language == "hinglish"
            else ENGLISH_SPIRITUAL_SYSTEM_PROMPT
        )
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt.strip()},
        ]

    def format_prompt(self, messages: list[dict[str, str]]) -> str:
        """Render chat messages for generation, honoring ``enable_thinking`` when supported."""
        assert self.tokenizer is not None
        use_thinking = getattr(self, "enable_thinking", False)
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=use_thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    # ------------------------------------------------------------------
    # Peaceful Hinglish / English Grounded Fallback
    # ------------------------------------------------------------------

    def _fallback_grounded_answer(
        self,
        question: str,
        retrieved: list[RetrievedVerse],
        *,
        language: str = "hinglish",
    ) -> GroundedAnswer:
        """Deterministic peaceful grounded answer when model weights are unloaded or parse fails."""
        min_score = getattr(self, "min_retrieval_score", 0.15)
        if not retrieved or not GitaRetriever.is_in_scope(retrieved, min_score=min_score):
            if language == "hinglish":
                msg = (
                    "Prem se samajhna zaroori hai ki upalabdh Bhagavad Gita ke shlokon mein is vishay ka "
                    "seedha ullekh nahin milta. Kripya apna prashna jeevan, karm, man ki shanti, bhakti, "
                    "ya kisi shlok (jaise BG 2.47) ke sandarbh mein poochein."
                )
            else:
                msg = (
                    "I could not find sufficiently relevant passages in the Bhagavad Gita to "
                    "answer this question with grounded citations."
                )
            return GroundedAnswer(
                grounded=False,
                answer=msg,
                citations=[],
                themes=[],
                language=language,
                abstention_reason=(
                    "No retrieved Bhagavad Gita verse cleared the minimum relevance threshold."
                ),
            )

        if self.retriever is not None:
            explicit_ids = self.retriever._extract_query_verse_refs(question)
            retrieved_ids = {r.verse.verse_id for r in retrieved}
            if explicit_ids and not any(eid in retrieved_ids for eid in explicit_ids):
                missing = ", ".join(explicit_ids)
                msg = (
                    "Maaf kijiye, manga gaya shlok upalabdh passages mein maujood nahin hai, "
                    "isliye main iska pakka uttar nahin de sakta."
                    if language == "hinglish"
                    else "I cannot answer because the requested verse was not found in the retrieved passages."
                )
                return GroundedAnswer(
                    grounded=False,
                    answer=msg,
                    citations=[],
                    themes=[],
                    language=language,
                    abstention_reason=f"Requested verse(s) {missing} not present in retrieved context.",
                )

        selected: list[RetrievedVerse] = [retrieved[0]]
        if len(retrieved) > 1 and retrieved[0].match_reason != "explicit_citation":
            second = retrieved[1]
            if second.score >= min_score and (retrieved[0].score - second.score) <= 0.25:
                selected.append(second)

        parts: list[str] = []
        citations: list[Citation] = []
        themes: list[str] = []
        for idx, item in enumerate(selected):
            v = item.verse
            hinglish_quote = _excerpt(v.hindi_romanized or v.translation)
            eng_quote = _excerpt(v.translation)
            quote = hinglish_quote if (language == "hinglish" and v.hindi_romanized) else eng_quote
            speaker = v.speaker or "Sri Krishna"

            if language == "hinglish":
                if idx == 0:
                    parts.append(
                        f"Shanti aur prem se samjhein — Bhagavad Gita ke [{v.verse_id}] "
                        f"(Adhyay {v.chapter}: {v.chapter_title}) mein {speaker} humein margdarshan "
                        f'dete hain: "{quote}"'
                    )
                else:
                    parts.append(
                        f'Saath hi [{v.verse_id}] mein bhi yahi pavitra bhav milta hai: "{quote}"'
                    )
            else:
                if idx == 0:
                    parts.append(
                        f"With calm reflection, in [{v.verse_id}] (Chapter {v.chapter}: "
                        f'{v.chapter_title}), {speaker} teaches: "{quote}"'
                    )
                else:
                    parts.append(f'Additionally, [{v.verse_id}] reminds us: "{quote}"')

            citations.append(
                Citation(
                    verse_id=v.verse_id,
                    quote=quote,
                    relevance=f"Matched query ({item.match_reason}, score={item.score:.2f}).",
                )
            )
            for t in v.themes:
                if t not in themes:
                    themes.append(t)

        if language == "hinglish":
            parts.append(
                "Jab hum is updesh ko shant hriday aur nishtha ke saath jeevan mein utaarte hain, "
                "toh chinta door hoti hai aur bheetar ek gehra sukoon, santosh aur poornata ka ehsaas jagta hai."
            )
        else:
            parts.append(
                "Reflecting on this wisdom with steadiness brings inner calm, clarity, and deep fulfillment."
            )

        return GroundedAnswer(
            grounded=True,
            answer=" ".join(parts),
            citations=citations,
            themes=themes[:4],
            language=language,
        )

    # ------------------------------------------------------------------
    # Unsupervised CPT Perplexity Evaluation
    # ------------------------------------------------------------------

    def evaluate_cpt_perplexity(
        self,
        texts: list[str],
        *,
        max_length: int = 1024,
    ) -> CPTMetricsReport:
        """Compute token-weighted cross-entropy loss & perplexity over raw CPT text chunks."""
        if not texts:
            return CPTMetricsReport()
        if self.model is None or self.tokenizer is None:
            raise RuntimeError(
                "Model weights must be loaded to compute CPT perplexity on raw text."
            )

        losses: list[float] = []
        tok_counts: list[int] = []
        for text in texts:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).to(self.device)
            input_ids = inputs["input_ids"]
            n_toks = int(input_ids.shape[1])
            if n_toks < 2:
                continue
            with torch.inference_mode():
                outputs = self.model(input_ids=input_ids, labels=input_ids)
                loss_val = float(outputs.loss.item())
            losses.append(loss_val)
            tok_counts.append(n_toks - 1)
            del inputs, outputs

        self._empty_active_device_cache()
        return compute_cpt_metrics(losses, tok_counts)

    # ------------------------------------------------------------------
    # Generation helpers
    # ------------------------------------------------------------------

    def _run_batch_generate(
        self,
        user_prompts: list[str],
        *,
        languages: list[str],
    ) -> tuple[list[str], int, int]:
        assert self.tokenizer is not None and self.model is not None
        prompts = [
            self.format_prompt(self.build_prompt_messages(p, language=lang))
            for p, lang in zip(user_prompts, languages)
        ]

        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
        ).to(self.device)
        self.tokenizer.padding_side = original_padding_side

        prompt_width = int(inputs["input_ids"].shape[1])
        chunk_input_tokens = int(inputs["attention_mask"].sum().item())

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature if self.temperature > 0 else None,
                do_sample=self.temperature > 0,
                top_p=self.top_p if self.temperature > 0 else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        chunk_output_tokens = int(sum(max(0, len(seq) - prompt_width) for seq in outputs))
        raw_responses = [
            self.tokenizer.decode(seq[prompt_width:], skip_special_tokens=True).strip()
            for seq in outputs
        ]
        del inputs, outputs
        self._empty_active_device_cache()
        return raw_responses, chunk_input_tokens, chunk_output_tokens

    # ------------------------------------------------------------------
    # Single & Batch Grounded QA
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_sources(retrieved: list[RetrievedVerse]) -> list[dict[str, Any]]:
        return [
            {
                "verse_id": item.verse.verse_id,
                "chapter": item.verse.chapter,
                "verse": item.verse.verse,
                "chapter_title": item.verse.chapter_title,
                "speaker": item.verse.speaker,
                "sanskrit": item.verse.sanskrit,
                "transliteration": item.verse.transliteration,
                "translation": item.verse.translation,
                "hindi_romanized": item.verse.hindi_romanized,
                "hindi_translation": item.verse.hindi_translation,
                "translator": item.verse.translator,
                "themes": item.verse.themes,
                "score": item.score,
                "match_reason": item.match_reason,
            }
            for item in retrieved
        ]

    def _package_response(
        self,
        answer: GroundedAnswer,
        verification: GroundingVerification,
        retrieved: list[RetrievedVerse],
        latency_ms: float,
        fallback_used: bool,
        include_sources: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "grounded": answer.grounded,
            "language": answer.language,
            "answer": answer.answer,
            "citations": [c.model_dump(exclude_none=True) for c in answer.citations],
            "themes": answer.themes,
            "verification": verification.model_dump(),
            "latency_ms": latency_ms,
            "fallback_used": fallback_used,
        }
        if answer.abstention_reason:
            payload["abstention_reason"] = answer.abstention_reason
        if include_sources:
            payload["sources"] = self._serialize_sources(retrieved)
        return payload

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        chapter: int | None = None,
        speaker: str | None = None,
        language: str | None = None,
        include_sources: bool = True,
    ) -> dict[str, Any]:
        """Retrieve canonical verses, generate peaceful Hinglish/English answer, and verify citations."""
        start_time = time.perf_counter()
        tracer = get_tracer(__name__)
        otel_metrics = get_metrics()
        model_id = getattr(self, "model_id_or_path", settings.model_id)
        k = top_k if top_k is not None else getattr(self, "top_k", 4)
        eff_lang = self._resolve_language(question, language)

        with tracer.start_as_current_span("slm.gita.ask") as span:
            span.set_attribute("gen_ai.request.model", model_id)
            span.set_attribute("slm.query.length", len(question))
            span.set_attribute("slm.retrieval.top_k", k)
            span.set_attribute("slm.response.language", eff_lang)

            retrieved: list[RetrievedVerse] = []
            if self.retriever is not None:
                retrieved = self.retriever.retrieve(
                    question, top_k=k, chapter=chapter, speaker=speaker
                )
            retrieved_verses = [r.verse for r in retrieved]

            if self.model is None or self.tokenizer is None:
                with tracer.start_as_current_span("slm.gita.fallback") as fb_span:
                    fb_span.set_attribute("slm.fallback.reason", "model_unloaded")
                    raw_ans = self._fallback_grounded_answer(question, retrieved, language=eff_lang)

                repaired_ans, verification = verify_grounding(
                    raw_ans,
                    retrieved_verses,
                    strip_hallucinated=getattr(self, "strict_citations", True),
                )
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                span.set_attribute("slm.fallback.used", True)
                span.set_attribute("slm.grounded", repaired_ans.grounded)
                span.set_attribute("slm.citation.count", len(repaired_ans.citations))

                otel_metrics.fallback_total.add(1, attributes={"reason": "model_unloaded"})
                otel_metrics.requests_total.add(
                    1,
                    attributes={
                        "operation": "single",
                        "mode": "fallback",
                        "status": "ok",
                        "grounded": str(repaired_ans.grounded).lower(),
                    },
                )
                otel_metrics.inference_duration_ms.record(
                    latency_ms, attributes={"operation": "single", "mode": "fallback"}
                )
                return self._package_response(
                    repaired_ans, verification, retrieved, latency_ms, True, include_sources
                )

            context = GitaRetriever.format_context(retrieved)
            user_prompt = _format_grounded_prompt(question, context, eff_lang)
            formatted_prompt = self.format_prompt(
                self.build_prompt_messages(user_prompt, language=eff_lang)
            )

            inputs = self.tokenizer(
                formatted_prompt, return_tensors="pt", truncation=True, max_length=1536
            ).to(self.device)
            input_len = int(inputs["input_ids"].shape[1])

            with tracer.start_as_current_span("slm.gita.generate") as gen_span:
                gen_span.set_attribute("gen_ai.request.model", model_id)
                gen_span.set_attribute("gen_ai.request.max_tokens", self.max_new_tokens)
                gen_span.set_attribute("gen_ai.usage.input_tokens", input_len)

                with torch.inference_mode():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        temperature=self.temperature if self.temperature > 0 else None,
                        do_sample=self.temperature > 0,
                        top_p=self.top_p if self.temperature > 0 else None,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )

                gen_tokens = outputs[0][input_len:]
                output_len = int(gen_tokens.shape[0])
                gen_span.set_attribute("gen_ai.usage.output_tokens", output_len)
                raw_response = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

            del inputs, outputs, gen_tokens
            self._empty_active_device_cache()

            otel_metrics.input_tokens_total.add(input_len, attributes={"operation": "single"})
            otel_metrics.output_tokens_total.add(output_len, attributes={"operation": "single"})

            fallback_used = False
            with tracer.start_as_current_span("slm.gita.verify") as ver_span:
                try:
                    parsed = GroundedAnswer.from_raw_text(raw_response)
                    parsed.language = eff_lang
                    ver_span.set_attribute("slm.parse.valid", True)
                except Exception as exc:
                    ver_span.set_attribute("slm.parse.valid", False)
                    ver_span.record_exception(exc)
                    ver_span.set_status(Status(StatusCode.ERROR, "JSON parse error"))
                    logger.warning(
                        "Failed to parse LLM JSON — using extractive grounded fallback",
                        extra={"error": str(exc)},
                    )
                    parsed = self._fallback_grounded_answer(question, retrieved, language=eff_lang)
                    fallback_used = True
                    otel_metrics.fallback_total.add(1, attributes={"reason": "parse_error"})

                repaired_ans, verification = verify_grounding(
                    parsed,
                    retrieved_verses,
                    strip_hallucinated=getattr(self, "strict_citations", True),
                )
                ver_span.set_attribute("slm.grounding.verified", verification.is_verified)
                ver_span.set_attribute("slm.grounding.score", verification.grounding_score)
                if verification.hallucinated_citations:
                    otel_metrics.hallucinations_caught_total.add(
                        len(verification.hallucinated_citations),
                        attributes={"operation": "single"},
                    )

            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            mode = "fallback" if fallback_used else "model"
            span.set_attribute("slm.fallback.used", fallback_used)
            span.set_attribute("slm.grounded", repaired_ans.grounded)
            span.set_attribute("slm.grounding.verified", verification.is_verified)

            otel_metrics.requests_total.add(
                1,
                attributes={
                    "operation": "single",
                    "mode": mode,
                    "status": "ok",
                    "grounded": str(repaired_ans.grounded).lower(),
                },
            )
            otel_metrics.inference_duration_ms.record(
                latency_ms, attributes={"operation": "single", "mode": mode}
            )
            return self._package_response(
                repaired_ans, verification, retrieved, latency_ms, fallback_used, include_sources
            )

    def ask_batch(
        self,
        questions: list[str],
        *,
        top_k: int | None = None,
        batch_size: int | None = None,
        language: str | None = None,
        include_sources: bool = True,
    ) -> list[dict[str, Any]]:
        """Answer multiple questions with retrieval, micro-batched generation, and verification."""
        if not questions:
            return []

        start_time = time.perf_counter()
        tracer = get_tracer(__name__)
        otel_metrics = get_metrics()
        model_id = getattr(self, "model_id_or_path", settings.model_id)
        k = top_k if top_k is not None else getattr(self, "top_k", 4)
        batch_len = len(questions)
        eff_langs = [self._resolve_language(q, language) for q in questions]

        with tracer.start_as_current_span("slm.gita.ask_batch") as span:
            span.set_attribute("gen_ai.request.model", model_id)
            span.set_attribute("slm.batch.size", batch_len)

            retrieved_per_q: list[list[RetrievedVerse]] = [
                self.retriever.retrieve(q, top_k=k) if self.retriever is not None else []
                for q in questions
            ]

            if self.model is None or self.tokenizer is None:
                results: list[dict[str, Any]] = []
                with tracer.start_as_current_span("slm.gita.fallback") as fb_span:
                    fb_span.set_attribute("slm.fallback.reason", "model_unloaded")
                    for q, ret, eff_lang in zip(questions, retrieved_per_q, eff_langs):
                        t0 = time.perf_counter()
                        ans = self._fallback_grounded_answer(q, ret, language=eff_lang)
                        repaired, verification = verify_grounding(
                            ans,
                            [r.verse for r in ret],
                            strip_hallucinated=getattr(self, "strict_citations", True),
                        )
                        item_ms = round((time.perf_counter() - t0) * 1000, 2)
                        otel_metrics.requests_total.add(
                            1,
                            attributes={
                                "operation": "batch",
                                "mode": "fallback",
                                "status": "ok",
                                "grounded": str(repaired.grounded).lower(),
                            },
                        )
                        results.append(
                            self._package_response(
                                repaired, verification, ret, item_ms, True, include_sources
                            )
                        )

                total_ms = round((time.perf_counter() - start_time) * 1000, 2)
                span.set_attribute("slm.fallback.used", True)
                otel_metrics.fallback_total.add(batch_len, attributes={"reason": "model_unloaded"})
                otel_metrics.batch_size.record(batch_len, attributes={"mode": "fallback"})
                otel_metrics.inference_duration_ms.record(
                    total_ms, attributes={"operation": "batch", "mode": "fallback"}
                )
                return results

            user_prompts = [
                _format_grounded_prompt(q, GitaRetriever.format_context(ret), eff_lang)
                for q, ret, eff_lang in zip(questions, retrieved_per_q, eff_langs)
            ]

            dev_type = getattr(getattr(self, "device", None), "type", "cpu")
            default_bs = getattr(self, "default_batch_size", 2 if dev_type == "mps" else 8)
            chunk_size = max(1, batch_size if batch_size is not None else default_bs)

            raw_responses: list[str] = []
            total_input_tokens = 0
            total_output_tokens = 0

            with tracer.start_as_current_span("slm.gita.generate_batch") as gen_span:
                gen_span.set_attribute("gen_ai.request.model", model_id)
                gen_span.set_attribute("gen_ai.request.max_tokens", self.max_new_tokens)

                for start_idx in range(0, batch_len, chunk_size):
                    chunk = user_prompts[start_idx : start_idx + chunk_size]
                    chunk_langs = eff_langs[start_idx : start_idx + chunk_size]
                    try:
                        chunk_resps, in_toks, out_toks = self._run_batch_generate(
                            chunk, languages=chunk_langs
                        )
                        raw_responses.extend(chunk_resps)
                        total_input_tokens += in_toks
                        total_output_tokens += out_toks
                    except Exception as exc:
                        if not (self._is_oom_error(exc) and len(chunk) > 1):
                            raise
                        logger.warning(
                            "Batch chunk hit device OOM — retrying sequentially",
                            extra={"chunk_size": len(chunk)},
                        )
                        clear_device_cache()
                        for item, item_lang in zip(chunk, chunk_langs):
                            item_resps, in_toks, out_toks = self._run_batch_generate(
                                [item], languages=[item_lang]
                            )
                            raw_responses.extend(item_resps)
                            total_input_tokens += in_toks
                            total_output_tokens += out_toks

                gen_span.set_attribute("gen_ai.usage.input_tokens", total_input_tokens)
                gen_span.set_attribute("gen_ai.usage.output_tokens", total_output_tokens)

            otel_metrics.input_tokens_total.add(
                total_input_tokens, attributes={"operation": "batch"}
            )
            otel_metrics.output_tokens_total.add(
                total_output_tokens, attributes={"operation": "batch"}
            )

            total_ms = round((time.perf_counter() - start_time) * 1000, 2)
            per_item_ms = round(total_ms / batch_len, 2)

            results = []
            fallback_count = 0
            for idx, (q, ret, raw, eff_lang) in enumerate(
                zip(questions, retrieved_per_q, raw_responses, eff_langs)
            ):
                fallback_used = False
                try:
                    parsed = GroundedAnswer.from_raw_text(raw)
                    parsed.language = eff_lang
                except Exception as exc:
                    logger.warning(
                        "Batch item parse failed — using extractive grounded fallback",
                        extra={"index": idx, "error": str(exc)},
                    )
                    parsed = self._fallback_grounded_answer(q, ret, language=eff_lang)
                    fallback_used = True
                    fallback_count += 1

                repaired, verification = verify_grounding(
                    parsed,
                    [r.verse for r in ret],
                    strip_hallucinated=getattr(self, "strict_citations", True),
                )
                if verification.hallucinated_citations:
                    otel_metrics.hallucinations_caught_total.add(
                        len(verification.hallucinated_citations),
                        attributes={"operation": "batch"},
                    )

                item_mode = "fallback" if fallback_used else "model"
                otel_metrics.requests_total.add(
                    1,
                    attributes={
                        "operation": "batch",
                        "mode": item_mode,
                        "status": "ok",
                        "grounded": str(repaired.grounded).lower(),
                    },
                )
                results.append(
                    self._package_response(
                        repaired, verification, ret, per_item_ms, fallback_used, include_sources
                    )
                )

            if fallback_count > 0:
                otel_metrics.fallback_total.add(
                    fallback_count, attributes={"reason": "parse_error"}
                )

            span.set_attribute("slm.fallback.count", fallback_count)
            otel_metrics.batch_size.record(batch_len, attributes={"mode": "model"})
            otel_metrics.inference_duration_ms.record(
                total_ms, attributes={"operation": "batch", "mode": "model"}
            )
            return results
