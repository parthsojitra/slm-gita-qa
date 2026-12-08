"""HTTP integration tests for the Grounded Hinglish Bhagavad Gita FastAPI server."""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

os.environ["SLM_LAZY_LOAD"] = "true"
os.environ["SLM_DRAIN_SECONDS"] = "0"

from slm_gita.inference.engine import GitaQAEngine  # noqa: E402
from slm_gita.inference.server import create_app  # noqa: E402
from slm_gita.retrieval.retriever import GitaRetriever  # noqa: E402
from slm_gita.training.metrics import is_hinglish_text  # noqa: E402


@pytest.fixture(scope="module")
def client():
    app = create_app(init_telemetry=False)
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


def test_health_and_root_endpoints(client):
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["training_mode"] == "unsupervised_cpt"
    assert client.get("/health/live").json()["status"] == "alive"
    assert client.get("/health").json()["status"] == "healthy"
    assert client.get("/health/ready").status_code == 503


def test_request_id_middleware(client):
    res = client.get("/health/live", headers={"X-Request-ID": "gita-req-123"})
    assert res.headers.get("X-Request-ID") == "gita-req-123"

    res_auto = client.get("/health/live")
    rid = res_auto.headers.get("X-Request-ID", "")
    assert len(rid) == 36 and rid.count("-") == 4


def test_ask_validation_and_503_when_unloaded(client):
    assert client.post("/api/v1/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/v1/ask", json={"question": "x" * 1001}).status_code == 422
    assert (
        client.post("/api/v1/ask", json={"question": "Q", "language": "invalid"}).status_code == 422
    )
    assert client.post("/api/v1/ask", json={"question": "BG 2.47 samjhao"}).status_code == 503
    assert client.post("/api/v1/ask/batch", json={"questions": []}).status_code == 422
    assert client.post("/api/v1/ask/batch", json={"questions": ["q"] * 21}).status_code == 422
    assert (
        client.post("/api/v1/ask/batch", json={"questions": ["BG 2.47 samjhao"]}).status_code == 503
    )


def test_end_to_end_hinglish_ask_retrieve_and_verse_lookup(sample_verses, sample_chapters):
    app = create_app(init_telemetry=False)
    retriever = GitaRetriever(sample_verses, sample_chapters)
    stub_engine = GitaQAEngine(
        retriever=retriever, load_model_weights=False, response_language="hinglish"
    )

    with TestClient(app, raise_server_exceptions=True) as c:
        c.app.state.engine = stub_engine
        c.app.state.retriever = retriever

        # Verse lookup
        v_res = c.get("/api/v1/verses/2.47")
        assert v_res.status_code == 200
        assert v_res.json()["verse"]["verse_id"] == "BG 2.47"
        assert c.get("/api/v1/verses/18.99").status_code == 404

        # Retrieve inspection with Hinglish query
        r_res = c.post(
            "/api/v1/retrieve",
            json={"query": "chanchal mann ko control kaise kare?", "top_k": 2},
        )
        assert r_res.status_code == 200
        assert r_res.json()["verses"][0]["verse_id"] == "BG 6.35"

        # Single grounded Hinglish ask
        a_res = c.post(
            "/api/v1/ask",
            json={
                "question": "Fal ki chinta kiye bina karm kaise kare?",
                "top_k": 3,
                "language": "hinglish",
            },
        )
        assert a_res.status_code == 200
        body = a_res.json()
        assert body["success"] is True
        assert body["grounded"] is True
        assert body["language"] == "hinglish"
        assert body["verification"]["is_verified"] is True
        assert is_hinglish_text(body["answer"]) is True
        assert any(cit["verse_id"] == "BG 2.47" for cit in body["citations"])

        # Batch ask
        b_res = c.post(
            "/api/v1/ask/batch",
            json={
                "questions": ["BG 2.47 samjhao", "What is Kubernetes ingress?"],
                "top_k": 3,
                "language": "hinglish",
            },
        )
        assert b_res.status_code == 200
        b_body = b_res.json()
        assert b_body["count"] == 2
        assert b_body["results"][0]["grounded"] is True
        assert b_body["results"][1]["grounded"] is False
