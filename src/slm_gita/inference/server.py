"""FastAPI microservice for grounded Hinglish/English Bhagavad Gita guidance with citations."""

from __future__ import annotations

import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field, field_validator

from slm_gita.core.config import settings
from slm_gita.core.logging import configure_logging, get_logger
from slm_gita.core.telemetry import (
    configure_telemetry,
    flush_telemetry,
    instrument_fastapi_app,
    record_engine_ready,
    run_in_executor_with_context,
)
from slm_gita.inference.engine import GitaQAEngine
from slm_gita.retrieval.retriever import GitaRetriever

configure_logging(level=settings.log_level, use_json=settings.log_json)
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# API Request / Response Models
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Question about the Bhagavad Gita in Hinglish or English (1–1000 characters)",
        json_schema_extra={
            "example": "Fal ki chinta kiye bina karm kaise kare aur mann ko shanti kaise mile?"
        },
    )
    top_k: int = Field(default=4, ge=1, le=10, description="Number of verses to retrieve")
    chapter: int | None = Field(default=None, ge=1, le=18, description="Optional chapter filter")
    speaker: str | None = Field(default=None, description="Optional speaker filter")
    language: Literal["hinglish", "english", "auto"] | None = Field(
        default=None,
        description="Response style: hinglish (default), english, or auto",
    )
    include_sources: bool = Field(default=True, description="Include full retrieved verse payloads")


class AskResponse(BaseModel):
    success: bool
    grounded: bool
    language: str = "hinglish"
    answer: str
    citations: list[dict[str, Any]]
    themes: list[str]
    abstention_reason: str | None = None
    verification: dict[str, Any]
    sources: list[dict[str, Any]] | None = None
    latency_ms: float
    fallback_used: bool = False


class BatchAskRequest(BaseModel):
    questions: list[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="List of questions (1–20 items, each 1–1000 chars)",
    )
    top_k: int = Field(default=4, ge=1, le=10)
    language: Literal["hinglish", "english", "auto"] | None = Field(default=None)
    include_sources: bool = Field(default=True)

    @field_validator("questions")
    @classmethod
    def validate_each_question(cls, v: list[str]) -> list[str]:
        for i, q in enumerate(v):
            if not (1 <= len(q.strip()) <= 1000):
                raise ValueError(f"questions[{i}] must be 1–1000 characters")
        return v


class BatchAskResponse(BaseModel):
    success: bool
    count: int
    results: list[dict[str, Any]]


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=20)
    chapter: int | None = Field(default=None, ge=1, le=18)
    speaker: str | None = Field(default=None)


class RetrieveResponse(BaseModel):
    success: bool
    count: int
    verses: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager: load retriever & ML engine at startup, drain cleanly at shutdown."""
    configure_telemetry()

    executor = ThreadPoolExecutor(
        max_workers=settings.inference_threads, thread_name_prefix="slm-gita"
    )
    app.state.executor = executor
    app.state.engine: GitaQAEngine | None = None
    app.state.retriever: GitaRetriever | None = None

    if Path(settings.corpus_path).exists():
        try:
            app.state.retriever = GitaRetriever.from_corpus_files(
                corpus_path=settings.corpus_path,
                chapters_path=settings.chapters_path,
                embedding_model=settings.embedding_model,
            )
        except Exception as exc:
            logger.warning("Retriever initialisation failed", extra={"error": str(exc)})

    if not settings.lazy_load:
        try:
            logger.info(
                "Starting grounded Gita QA inference engine",
                extra={
                    "model_id": settings.model_id,
                    "revision": settings.model_revision,
                    "adapter_path": settings.adapter_path,
                },
            )
            app.state.engine = GitaQAEngine(
                model_id_or_path=settings.model_id,
                adapter_path=settings.adapter_path,
                retriever=app.state.retriever,
                model_revision=settings.model_revision,
                max_new_tokens=settings.max_new_tokens,
                temperature=settings.temperature,
                top_p=settings.top_p,
                top_k=settings.top_k,
                min_retrieval_score=settings.min_retrieval_score,
                strict_citations=settings.strict_citations,
                response_language=settings.response_language,
                use_4bit=settings.inference_use_4bit,
            )
            record_engine_ready(True)
            logger.info("Inference engine ready", extra={"model_id": settings.model_id})
        except Exception as exc:
            record_engine_ready(False)
            logger.warning("Engine initialisation deferred", extra={"error": str(exc)})
    else:
        record_engine_ready(False)

    yield

    logger.info(
        "Shutting down — draining in-flight requests",
        extra={"drain_seconds": settings.drain_seconds},
    )
    await asyncio.sleep(settings.drain_seconds)
    record_engine_ready(False)
    flush_telemetry()
    executor.shutdown(wait=False)
    app.state.engine = None
    logger.info("Inference engine released")


def _get_engine(request: Request) -> GitaQAEngine:
    engine: GitaQAEngine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine is not ready. Retry shortly.")
    return engine


def _get_retriever(request: Request) -> GitaRetriever:
    engine: GitaQAEngine | None = getattr(request.app.state, "engine", None)
    if engine is not None and engine.retriever is not None:
        return engine.retriever
    retriever: GitaRetriever | None = getattr(request.app.state, "retriever", None)
    if retriever is not None:
        return retriever
    raise HTTPException(status_code=503, detail="Bhagavad Gita corpus retriever is not loaded.")


def create_app(*, init_telemetry: bool = True) -> FastAPI:
    """Construct and instrument the FastAPI application."""
    if init_telemetry:
        configure_telemetry()

    application = FastAPI(
        title="Grounded Bhagavad Gita QA API",
        description=(
            "Production-grade Microservice powered by Hybrid Hinglish/English Retrieval, "
            "Citation Verification, and Unsupervised CPT Qwen Small Language Models (SLMs)."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Request-ID",
            "traceparent",
            "tracestate",
        ],
    )

    @application.middleware("http")
    async def request_id_middleware(request: Request, call_next) -> Response:
        rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = rid

        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span is not None else None
        if span is not None and span.is_recording():
            span.set_attribute("http.request_id", rid)

        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        if span_ctx is not None and span_ctx.is_valid:
            response.headers["X-Trace-ID"] = format(span_ctx.trace_id, "032x")
        return response

    @application.get("/", tags=["Info"])
    async def root(request: Request):
        engine: GitaQAEngine | None = getattr(request.app.state, "engine", None)
        retriever: GitaRetriever | None = (
            engine.retriever
            if engine and engine.retriever
            else getattr(request.app.state, "retriever", None)
        )
        return {
            "service": "Grounded Bhagavad Gita QA Microservice",
            "model": settings.model_id,
            "training_mode": "unsupervised_cpt",
            "response_language": settings.response_language,
            "status": "online",
            "engine_loaded": engine is not None,
            "corpus_verses": len(retriever.verses) if retriever else 0,
        }

    @application.get("/health/live", tags=["Health"])
    async def liveness():
        return {"status": "alive"}

    @application.get("/health/ready", tags=["Health"])
    async def readiness(request: Request):
        engine = getattr(request.app.state, "engine", None)
        if engine is None:
            raise HTTPException(status_code=503, detail="Engine not ready")
        return {
            "status": "ready",
            "device": str(engine.device),
            "corpus_verses": len(engine.retriever.verses) if engine.retriever else 0,
        }

    @application.get("/health", tags=["Health"], include_in_schema=False)
    async def health_legacy():
        return {"status": "healthy"}

    @application.get("/api/v1/verses/{verse_id}", tags=["Corpus"])
    async def get_canonical_verse(verse_id: str, request: Request):
        """Look up a single canonical verse by reference (e.g. '2.47' or 'BG 2.47')."""
        retriever = _get_retriever(request)
        verse = retriever.get_verse(verse_id)
        if verse is None:
            raise HTTPException(status_code=404, detail=f"Verse not found: {verse_id}")
        return {"success": True, "verse": verse.model_dump(exclude_none=True)}

    @application.post("/api/v1/retrieve", response_model=RetrieveResponse, tags=["Retrieval"])
    async def retrieve_verses(payload: RetrieveRequest, request: Request):
        """Inspect retrieved Bhagavad Gita passages and scores without text generation."""
        retriever = _get_retriever(request)
        hits = await run_in_executor_with_context(
            request.app.state.executor,
            lambda: retriever.retrieve(
                payload.query,
                top_k=payload.top_k,
                chapter=payload.chapter,
                speaker=payload.speaker,
            ),
        )
        serialized = GitaQAEngine._serialize_sources(hits)
        return RetrieveResponse(success=True, count=len(serialized), verses=serialized)

    @application.post("/api/v1/ask", response_model=AskResponse, tags=["Inference"])
    async def ask_question(payload: AskRequest, request: Request):
        """Answer a question in peaceful Hinglish/English grounded in Bhagavad Gita citations."""
        rid = getattr(request.state, "request_id", "-")
        engine = _get_engine(request)
        logger.info(
            "ask_start", extra={"request_id": rid, "question_length": len(payload.question)}
        )

        try:
            result = await run_in_executor_with_context(
                request.app.state.executor,
                lambda: engine.ask(
                    payload.question,
                    top_k=payload.top_k,
                    chapter=payload.chapter,
                    speaker=payload.speaker,
                    language=payload.language,
                    include_sources=payload.include_sources,
                ),
            )
        except Exception as exc:
            span = trace.get_current_span()
            if span is not None and span.is_recording():
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
            logger.error("ask_error", extra={"request_id": rid, "error": str(exc)}, exc_info=True)
            raise HTTPException(status_code=500, detail=f"Inference error: {exc!s}")

        logger.info(
            "ask_done",
            extra={
                "request_id": rid,
                "latency_ms": result["latency_ms"],
                "grounded": result["grounded"],
                "fallback": result["fallback_used"],
            },
        )
        return AskResponse(success=True, **result)

    @application.post("/api/v1/ask/batch", response_model=BatchAskResponse, tags=["Inference"])
    async def ask_batch(payload: BatchAskRequest, request: Request):
        """Answer multiple Bhagavad Gita questions using micro-batched generation."""
        rid = getattr(request.state, "request_id", "-")
        engine = _get_engine(request)
        logger.info(
            "batch_ask_start", extra={"request_id": rid, "batch_size": len(payload.questions)}
        )

        try:
            results = await run_in_executor_with_context(
                request.app.state.executor,
                lambda: engine.ask_batch(
                    payload.questions,
                    top_k=payload.top_k,
                    language=payload.language,
                    include_sources=payload.include_sources,
                ),
            )
        except Exception as exc:
            span = trace.get_current_span()
            if span is not None and span.is_recording():
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
            logger.error(
                "batch_ask_error", extra={"request_id": rid, "error": str(exc)}, exc_info=True
            )
            raise HTTPException(status_code=500, detail=f"Batch inference error: {exc!s}")

        logger.info("batch_ask_done", extra={"request_id": rid, "count": len(results)})
        return BatchAskResponse(success=True, count=len(results), results=results)

    instrument_fastapi_app(application)
    return application


app = create_app()
