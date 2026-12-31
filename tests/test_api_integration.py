"""
Integration tests for service/api.py using FastAPI's TestClient.

The corpus ingestion and query pipeline are replaced with fast, deterministic
stubs via monkeypatch — these tests exercise routing, request validation,
lifespan startup/shutdown, and HTTP status-code mapping, not the real
Ollama-backed pipeline (that's covered by the pure-function unit tests
elsewhere and by eval/run_eval.py against a live instance).
"""

import pytest
from fastapi.testclient import TestClient

import service.api as api_module
from rag.generator import USAGE_LIMIT_MESSAGE, UsageLimitError
from service.rate_limiter import RateLimiter
from validator.json_validator import ValidationError

FAKE_CHUNKS = ["chunk one text", "chunk two text"]
FAKE_METADATA = [{"source": "a.txt"}, {"source": "b.txt"}]


class _FakeVectorStore:
    def __len__(self):
        return len(FAKE_CHUNKS)


def _fake_ingest(**kwargs):
    return FAKE_CHUNKS, FAKE_METADATA, _FakeVectorStore()


@pytest.fixture(autouse=True)
def _fresh_rate_limiter(monkeypatch):
    # _query_rate_limiter is a module-level singleton so its state persists
    # across the whole pytest session (module imported once) — without
    # resetting it per test, tests would share a request budget with each
    # other in whatever order they happen to run, which is exactly the kind
    # of cross-test coupling that produces flaky failures under
    # parallelization or when someone adds one more test to this file.
    monkeypatch.setattr(
        api_module,
        "_query_rate_limiter",
        RateLimiter(max_requests=api_module.RATE_LIMIT_PER_MINUTE, window_seconds=60),
    )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api_module, "ingest", _fake_ingest)
    with TestClient(api_module.app) as c:
        yield c


# ── /health ──────────────────────────────────────────────────────────────────


def test_health_check_reports_ok_and_corpus_state(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["documents_loaded"] == 2
    assert "embedding_backend" in body
    assert "embedding_model" in body
    assert "generation_backend" in body
    assert "generation_model" in body


def test_health_check_does_not_invoke_query_pipeline(client, monkeypatch):
    def _boom(**kwargs):
        raise AssertionError("query_pipeline must not be called by /health")

    monkeypatch.setattr(api_module, "query_pipeline", _boom)
    resp = client.get("/health")
    assert resp.status_code == 200


# ── /query — request validation ─────────────────────────────────────────────


def test_query_rejects_empty_string(client):
    resp = client.post("/query", json={"query": "   "})
    assert resp.status_code == 422


def test_query_rejects_missing_field(client):
    resp = client.post("/query", json={})
    assert resp.status_code == 422


def test_query_rejects_wrong_type(client):
    resp = client.post("/query", json={"query": 12345})
    assert resp.status_code == 422


def test_query_rejects_non_json_body(client):
    resp = client.post("/query", content=b"not json", headers={"Content-Type": "application/json"})
    assert resp.status_code == 422


# ── /query — success and error mapping ──────────────────────────────────────


def test_query_success_returns_pipeline_response(client, monkeypatch):
    fake_response = {
        "query": "what is X?",
        "answer": "X is Y.",
        "sources": [{"text": "chunk one text", "source": "a.txt"}],
        "model": "mistral",
    }
    monkeypatch.setattr(api_module, "query_pipeline", lambda **kwargs: fake_response)

    resp = client.post("/query", json={"query": "what is X?"})
    assert resp.status_code == 200
    assert resp.json() == fake_response


def test_query_passes_request_fields_through_to_pipeline(client, monkeypatch):
    captured = {}

    def _capture(**kwargs):
        captured.update(kwargs)
        return {
            "query": kwargs["query"],
            "answer": "a",
            "sources": [{"text": "t", "source": "s"}],
            "model": "m",
        }

    monkeypatch.setattr(api_module, "query_pipeline", _capture)
    client.post("/query", json={"query": "does it thread through?"})

    assert captured["query"] == "does it thread through?"
    assert captured["chunks"] == FAKE_CHUNKS
    assert captured["metadata"] == FAKE_METADATA


def test_query_returns_503_on_connection_error(client, monkeypatch):
    def _raise(**kwargs):
        raise ConnectionError("backend unreachable at http://ollama:11434")

    monkeypatch.setattr(api_module, "query_pipeline", _raise)
    resp = client.post("/query", json={"query": "hello"})
    assert resp.status_code == 503
    assert "backend unreachable" in resp.json()["detail"]


def test_query_returns_500_on_validation_error(client, monkeypatch):
    def _raise(**kwargs):
        raise ValidationError("RAGResponse missing required keys: {'model'}")

    monkeypatch.setattr(api_module, "query_pipeline", _raise)
    resp = client.post("/query", json={"query": "hello"})
    assert resp.status_code == 500
    assert "missing required keys" in resp.json()["detail"]


# ── Startup (lifespan) error handling ───────────────────────────────────────


def test_startup_wraps_missing_data_dir_as_runtime_error(monkeypatch):
    def _raise(**kwargs):
        raise FileNotFoundError("no .txt files found")

    monkeypatch.setattr(api_module, "ingest", _raise)
    with pytest.raises(RuntimeError, match="Data directory error"):
        with TestClient(api_module.app):
            pass


def test_startup_wraps_connection_error_as_runtime_error(monkeypatch):
    def _raise(**kwargs):
        raise ConnectionError("Ollama is not reachable")

    monkeypatch.setattr(api_module, "ingest", _raise)
    with pytest.raises(RuntimeError, match="embedding backend unreachable"):
        with TestClient(api_module.app):
            pass


# ── Request correlation ─────────────────────────────────────────────────────


def test_health_response_includes_request_id_header(client):
    resp = client.get("/health")
    assert "X-Request-ID" in resp.headers
    assert len(resp.headers["X-Request-ID"]) > 0


def test_caller_supplied_request_id_is_echoed_back(client):
    resp = client.get("/health", headers={"X-Request-ID": "caller-supplied-id-123"})
    assert resp.headers["X-Request-ID"] == "caller-supplied-id-123"


def test_different_requests_get_different_generated_request_ids(client):
    id_a = client.get("/health").headers["X-Request-ID"]
    id_b = client.get("/health").headers["X-Request-ID"]
    assert id_a != id_b


# ── Rate limiting ────────────────────────────────────────────────────────────


def test_query_allowed_under_rate_limit(client, monkeypatch):
    monkeypatch.setattr(
        api_module, "_query_rate_limiter", api_module.RateLimiter(max_requests=5, window_seconds=60)
    )
    fake_response = {"query": "q", "answer": "a", "sources": [{"text": "t", "source": "s"}], "model": "m"}
    monkeypatch.setattr(api_module, "query_pipeline", lambda **kwargs: fake_response)

    for _ in range(5):
        resp = client.post("/query", json={"query": "hello"})
        assert resp.status_code == 200


def test_query_returns_429_once_rate_limit_exceeded(client, monkeypatch):
    monkeypatch.setattr(
        api_module, "_query_rate_limiter", api_module.RateLimiter(max_requests=2, window_seconds=60)
    )
    fake_response = {"query": "q", "answer": "a", "sources": [{"text": "t", "source": "s"}], "model": "m"}
    monkeypatch.setattr(api_module, "query_pipeline", lambda **kwargs: fake_response)

    client.post("/query", json={"query": "one"})
    client.post("/query", json={"query": "two"})
    third = client.post("/query", json={"query": "three"})

    assert third.status_code == 429
    assert "Retry-After" in third.headers
    assert "rate limit" in third.json()["detail"].lower()


def test_rate_limit_does_not_apply_to_health_or_ready(client, monkeypatch):
    monkeypatch.setattr(
        api_module, "_query_rate_limiter", api_module.RateLimiter(max_requests=1, window_seconds=60)
    )
    monkeypatch.setattr(api_module, "EMBED_BACKEND", "local")
    monkeypatch.setattr(api_module, "GEN_BACKEND", "anthropic")

    # exhaust the /query limit
    fake_response = {"query": "q", "answer": "a", "sources": [{"text": "t", "source": "s"}], "model": "m"}
    monkeypatch.setattr(api_module, "query_pipeline", lambda **kwargs: fake_response)
    client.post("/query", json={"query": "one"})

    for _ in range(5):
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200


# ── /ready ───────────────────────────────────────────────────────────────────


def test_ready_skips_ollama_check_when_neither_backend_is_ollama(client, monkeypatch):
    monkeypatch.setattr(api_module, "EMBED_BACKEND", "local")
    monkeypatch.setattr(api_module, "GEN_BACKEND", "anthropic")

    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ready", "checked_ollama": False}


def test_ready_returns_200_when_ollama_reachable(client, monkeypatch):
    monkeypatch.setattr(api_module, "ollama_post", lambda url, payload: {"embedding": [0.1]})

    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ready", "checked_ollama": True}


def test_ready_returns_503_when_ollama_unreachable(client, monkeypatch):
    def _raise(url, payload):
        raise ConnectionError("Ollama is not reachable at http://localhost:11434")

    monkeypatch.setattr(api_module, "ollama_post", _raise)

    resp = client.get("/ready")
    assert resp.status_code == 503
    assert "not reachable" in resp.json()["detail"].lower()


# ── Auth ─────────────────────────────────────────────────────────────────────


def test_query_unauthenticated_when_api_key_unset(client, monkeypatch):
    monkeypatch.setattr(api_module, "RAG_API_KEY", None)
    fake_response = {"query": "q", "answer": "a", "sources": [{"text": "t", "source": "s"}], "model": "m"}
    monkeypatch.setattr(api_module, "query_pipeline", lambda **kwargs: fake_response)

    resp = client.post("/query", json={"query": "hello"})
    assert resp.status_code == 200


def test_query_rejects_missing_api_key_when_configured(client, monkeypatch):
    monkeypatch.setattr(api_module, "RAG_API_KEY", "secret123")
    resp = client.post("/query", json={"query": "hello"})
    assert resp.status_code == 401


def test_query_rejects_wrong_api_key(client, monkeypatch):
    monkeypatch.setattr(api_module, "RAG_API_KEY", "secret123")
    resp = client.post("/query", json={"query": "hello"}, headers={"X-API-Key": "wrong"})
    assert resp.status_code == 401


def test_query_accepts_correct_api_key(client, monkeypatch):
    monkeypatch.setattr(api_module, "RAG_API_KEY", "secret123")
    fake_response = {"query": "q", "answer": "a", "sources": [{"text": "t", "source": "s"}], "model": "m"}
    monkeypatch.setattr(api_module, "query_pipeline", lambda **kwargs: fake_response)

    resp = client.post("/query", json={"query": "hello"}, headers={"X-API-Key": "secret123"})
    assert resp.status_code == 200


def test_health_and_ready_do_not_require_api_key(client, monkeypatch):
    monkeypatch.setattr(api_module, "RAG_API_KEY", "secret123")
    monkeypatch.setattr(api_module, "ollama_post", lambda url, payload: {"embedding": [0.1]})
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


# ── /query/stream ────────────────────────────────────────────────────────────


def test_query_stream_rejects_empty_string(client):
    resp = client.post("/query/stream", json={"query": "   "})
    assert resp.status_code == 422


def test_query_stream_requires_api_key_when_configured(client, monkeypatch):
    monkeypatch.setattr(api_module, "RAG_API_KEY", "secret123")
    resp = client.post("/query/stream", json={"query": "hello"})
    assert resp.status_code == 401


def test_query_stream_returns_tokens_then_done(client, monkeypatch):
    monkeypatch.setattr(api_module, "embed_texts", lambda texts, model, backend: [[0.1, 0.2]])
    monkeypatch.setattr(
        api_module,
        "retrieve",
        lambda **kwargs: [{"text": "chunk one text", "score": 0.9, "source": "a.txt"}],
    )
    monkeypatch.setattr(api_module, "generate_answer_stream", lambda **kwargs: iter(["Hello", " world"]))

    resp = client.post("/query/stream", json={"query": "hello"})
    assert resp.status_code == 200
    body = resp.text
    assert 'data: [SOURCES] [{"text": "chunk one text", "source": "a.txt"}]' in body
    assert "data: Hello" in body
    assert "data:  world" in body
    assert "data: [DONE]" in body


def test_query_stream_emits_error_event_on_connection_error(client, monkeypatch):
    monkeypatch.setattr(api_module, "embed_texts", lambda texts, model, backend: [[0.1, 0.2]])
    monkeypatch.setattr(
        api_module,
        "retrieve",
        lambda **kwargs: [{"text": "chunk one text", "score": 0.9, "source": "a.txt"}],
    )

    def _raise(**kwargs):
        raise ConnectionError("Ollama is not reachable")
        yield  # pragma: no cover — makes this a generator function; never reached

    monkeypatch.setattr(api_module, "generate_answer_stream", _raise)

    resp = client.post("/query/stream", json={"query": "hello"})
    assert resp.status_code == 200
    assert "data: [ERROR]" in resp.text
    assert "data: [DONE]" in resp.text


def test_query_returns_429_when_model_usage_limit_reached(client, monkeypatch):
    def _raise(**kwargs):
        raise UsageLimitError(USAGE_LIMIT_MESSAGE)

    monkeypatch.setattr(api_module, "query_pipeline", _raise)

    resp = client.post("/query", json={"query": "hello"})
    assert resp.status_code == 429
    assert resp.json()["detail"] == USAGE_LIMIT_MESSAGE


def test_query_stream_reports_model_usage_limit_as_error_event(client, monkeypatch):
    monkeypatch.setattr(api_module, "embed_texts", lambda *args, **kwargs: [[0.1, 0.2]])
    monkeypatch.setattr(
        api_module,
        "retrieve",
        lambda **kwargs: [{"text": "chunk one text", "score": 0.9, "source": "a.txt"}],
    )

    def _raise(**kwargs):
        raise UsageLimitError(USAGE_LIMIT_MESSAGE)
        yield  # pragma: no cover — makes this a generator function; never reached

    monkeypatch.setattr(api_module, "generate_answer_stream", _raise)

    resp = client.post("/query/stream", json={"query": "hello"})
    assert f"data: [ERROR] {USAGE_LIMIT_MESSAGE}" in resp.text
    assert "data: [DONE]" in resp.text


def test_query_stream_returns_429_once_rate_limit_exceeded(client, monkeypatch):
    monkeypatch.setattr(
        api_module, "_query_rate_limiter", api_module.RateLimiter(max_requests=1, window_seconds=60)
    )
    monkeypatch.setattr(api_module, "embed_texts", lambda texts, model, backend: [[0.1, 0.2]])
    monkeypatch.setattr(
        api_module,
        "retrieve",
        lambda **kwargs: [{"text": "chunk one text", "score": 0.9, "source": "a.txt"}],
    )
    monkeypatch.setattr(api_module, "generate_answer_stream", lambda **kwargs: iter(["ok"]))

    client.post("/query/stream", json={"query": "one"})
    second = client.post("/query/stream", json={"query": "two"})

    assert second.status_code == 429
    assert "Retry-After" in second.headers


def test_query_stream_applies_rerank_when_enabled(client, monkeypatch):
    monkeypatch.setattr(api_module, "RERANK_ENABLED", True)
    monkeypatch.setattr(api_module, "embed_texts", lambda texts, model, backend: [[0.1, 0.2]])
    monkeypatch.setattr(
        api_module,
        "retrieve",
        lambda **kwargs: [{"text": "chunk one text", "score": 0.9, "source": "a.txt"}],
    )
    captured = {}

    def _fake_rerank(query, results):
        captured["called"] = True
        return results

    monkeypatch.setattr(api_module, "rerank", _fake_rerank)
    monkeypatch.setattr(api_module, "generate_answer_stream", lambda **kwargs: iter(["ok"]))

    resp = client.post("/query/stream", json={"query": "hello"})
    assert resp.status_code == 200
    assert captured.get("called") is True


# ── CORS ─────────────────────────────────────────────────────────────────────


def test_cors_disabled_by_default(monkeypatch):
    import importlib

    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    importlib.reload(api_module)
    monkeypatch.setattr(api_module, "ingest", _fake_ingest)
    with TestClient(api_module.app) as c:
        resp = c.get("/health", headers={"Origin": "http://localhost:3000"})
    assert "access-control-allow-origin" not in resp.headers
    importlib.reload(api_module)


def test_cors_allows_configured_origin(monkeypatch):
    import importlib

    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "http://localhost:3000,https://example.vercel.app")
    importlib.reload(api_module)
    monkeypatch.setattr(api_module, "ingest", _fake_ingest)
    with TestClient(api_module.app) as c:
        resp = c.options(
            "/query",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
    assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    importlib.reload(api_module)
