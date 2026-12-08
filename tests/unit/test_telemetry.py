"""Tests for OpenTelemetry tracing, metrics, propagation, and log correlation."""

from __future__ import annotations

import json
import logging
import os

from fastapi.testclient import TestClient
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from slm_gita.core.logging import _JsonFormatter
from slm_gita.core.telemetry import configure_telemetry, get_tracer, shutdown_telemetry
from slm_gita.inference.engine import GitaQAEngine
from slm_gita.retrieval.retriever import GitaRetriever


def _collect_metric_points(reader: InMemoryMetricReader) -> dict[str, list]:
    metrics_data = reader.get_metrics_data()
    collected: dict[str, list] = {}
    if not metrics_data:
        return collected
    for resource_metrics in metrics_data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                pts = list(getattr(metric.data, "data_points", []))
                collected.setdefault(metric.name, []).extend(pts)
    return collected


def test_ask_traces_across_executor_and_records_metrics(sample_verses, sample_chapters):
    os.environ["SLM_LAZY_LOAD"] = "true"
    os.environ["SLM_DRAIN_SECONDS"] = "0"

    span_exporter = InMemorySpanExporter()
    metric_reader = InMemoryMetricReader()
    configure_telemetry(
        service_name="slm-gita-test",
        environment="test",
        span_exporter=span_exporter,
        metric_reader=metric_reader,
        force=True,
    )

    try:
        from slm_gita.inference.server import create_app

        app = create_app(init_telemetry=False)
        retriever = GitaRetriever(sample_verses, sample_chapters)
        stub_engine = GitaQAEngine(retriever=retriever, load_model_weights=False)

        with TestClient(app, raise_server_exceptions=True) as client:
            client.app.state.engine = stub_engine
            res = client.post(
                "/api/v1/ask",
                json={"question": "What does BG 2.47 teach about duty?"},
                headers={"X-Request-ID": "req-gita-otel-001"},
            )
            assert res.status_code == 200
            assert res.headers.get("X-Request-ID") == "req-gita-otel-001"
            assert len(res.headers.get("X-Trace-ID", "")) == 32

        spans = span_exporter.get_finished_spans()
        by_name = {s.name: s for s in spans}
        assert "POST /api/v1/ask" in by_name
        assert "slm.gita.ask" in by_name
        assert "slm.gita.retrieve" in by_name
        assert "slm.gita.fallback" in by_name

        http_span = by_name["POST /api/v1/ask"]
        ask_span = by_name["slm.gita.ask"]
        assert http_span.context.trace_id == ask_span.context.trace_id
        assert ask_span.parent is not None
        assert ask_span.parent.span_id == http_span.context.span_id
        assert res.headers["X-Trace-ID"] == format(http_span.context.trace_id, "032x")

        metric_points = _collect_metric_points(metric_reader)
        assert "slm.inference.requests" in metric_points
        assert "slm.retrieval.duration" in metric_points
        assert "slm.inference.fallback.total" in metric_points
    finally:
        shutdown_telemetry()


def test_json_formatter_injects_trace_id():
    span_exporter = InMemorySpanExporter()
    configure_telemetry(span_exporter=span_exporter, force=True)
    try:
        tracer = get_tracer("test.logger")
        formatter = _JsonFormatter()
        with tracer.start_as_current_span("test.span") as span:
            record = logging.LogRecord(
                name="slm_gita.test",
                level=logging.INFO,
                pathname=__file__,
                lineno=1,
                msg="grounded answer ok",
                args=(),
                exc_info=None,
            )
            payload = json.loads(formatter.format(record))
            assert payload["trace_id"] == format(span.get_span_context().trace_id, "032x")
            assert payload["message"] == "grounded answer ok"
    finally:
        shutdown_telemetry()
