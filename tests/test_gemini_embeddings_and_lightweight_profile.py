from __future__ import annotations

import math
import subprocess
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.gemini_embedding_client import GeminiEmbeddingClient, GeminiEmbeddingError
from src.indexing.vector_store import VectorStore

FAKE_KEY = "AIza-fake-test-key-never-leak"


def _make_response(status_code: int = 200, json_data: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.json.return_value = json_data or {}
    return resp


class TestGeminiEmbeddingClient:
    def test_rejects_text_generation_model_name(self):
        with pytest.raises(GeminiEmbeddingError, match="embedding"):
            GeminiEmbeddingClient(api_key=FAKE_KEY, model="gemini-3.6-flash", dimensions=768)

    def test_missing_api_key_raises_safe_error(self):
        client = GeminiEmbeddingClient(api_key="", model="gemini-embedding-001", dimensions=768)
        with pytest.raises(GeminiEmbeddingError, match="GEMINI_API_KEY"):
            client.embed_single("hello world")

    def test_single_query_uses_retrieval_query_and_normalizes(self):
        raw_vec = [3.0, 4.0] + [0.0] * 766
        client = GeminiEmbeddingClient(api_key=FAKE_KEY, model="gemini-embedding-001", dimensions=768)
        with patch("src.indexing.gemini_embedding_client.requests.post") as mock_post:
            mock_post.return_value = _make_response(200, {"embedding": {"values": raw_vec}})
            vec = client.embed_single("test query")

        assert len(vec) == 768
        assert math.isclose(np.linalg.norm(vec), 1.0, rel_tol=1e-5)
        assert math.isclose(vec[0], 0.6, rel_tol=1e-5)
        assert math.isclose(vec[1], 0.8, rel_tol=1e-5)
        _, kwargs = mock_post.call_args
        assert kwargs["headers"]["x-goog-api-key"] == FAKE_KEY
        assert kwargs["json"]["taskType"] == "RETRIEVAL_QUERY"
        assert kwargs["json"]["outputDimensionality"] == 768
        assert FAKE_KEY not in mock_post.call_args.args[0]

    def test_batch_documents_uses_batch_endpoint_and_splits_batches(self):
        v = [1.0] + [0.0] * 767
        client = GeminiEmbeddingClient(
            api_key=FAKE_KEY,
            model="gemini-embedding-001",
            dimensions=768,
            batch_size=2,
        )
        with patch("src.indexing.gemini_embedding_client.requests.post") as mock_post:
            mock_post.side_effect = [
                _make_response(200, {"embeddings": [{"values": v}, {"values": v}]}),
                _make_response(200, {"embeddings": [{"values": v}]}),
            ]
            out = client.embed_batch(["doc 1", "doc 2", "doc 3"], task_type="RETRIEVAL_DOCUMENT")

        assert len(out) == 3
        assert mock_post.call_count == 2
        first_url = mock_post.call_args_list[0].args[0]
        assert first_url.endswith(":batchEmbedContents")
        first_reqs = mock_post.call_args_list[0].kwargs["json"]["requests"]
        assert len(first_reqs) == 2
        assert all(r["taskType"] == "RETRIEVAL_DOCUMENT" for r in first_reqs)

    def test_dimension_mismatch_and_non_finite_rejected(self):
        client = GeminiEmbeddingClient(api_key=FAKE_KEY, model="gemini-embedding-001", dimensions=768)
        with patch("src.indexing.gemini_embedding_client.requests.post") as mock_post:
            mock_post.return_value = _make_response(200, {"embedding": {"values": [1.0, 2.0]}})
            with pytest.raises(GeminiEmbeddingError, match="dimension mismatch"):
                client.embed_single("q")

        bad = [float("nan")] + [0.0] * 767
        with patch("src.indexing.gemini_embedding_client.requests.post") as mock_post:
            mock_post.return_value = _make_response(200, {"embedding": {"values": bad}})
            with pytest.raises(GeminiEmbeddingError, match="non-finite"):
                client.embed_single("q")

    @pytest.mark.parametrize("status,category", [(401, "auth_error"), (429, "rate_limit_or_quota"), (503, "server_error")])
    def test_http_errors_do_not_leak_key(self, status, category):
        client = GeminiEmbeddingClient(api_key=FAKE_KEY, model="gemini-embedding-001", dimensions=768)
        with patch("src.indexing.gemini_embedding_client.requests.post") as mock_post:
            mock_post.return_value = _make_response(status, {"error": {"message": f"bad {FAKE_KEY}"}})
            with pytest.raises(GeminiEmbeddingError) as exc_info:
                client.embed_single("q")
        assert exc_info.value.category == category
        assert FAKE_KEY not in str(exc_info.value)


class TestVectorStoreEmbeddingCompatibility:
    def test_persists_and_enforces_embedding_metadata(self, tmp_path):
        store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="compat_test")
        local_spec = {
            "embedding_provider": "local",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dimensions": 384,
            "embedding_config_version": "v1",
        }
        gemini_spec = {
            "embedding_provider": "gemini",
            "embedding_model": "gemini-embedding-001",
            "embedding_dimensions": 768,
            "embedding_config_version": "v1",
        }
        stored = store.ensure_embedding_compatible(local_spec)
        assert stored["embedding_provider"] == "local"
        assert store.get_embedding_metadata() == local_spec

        # Re-checking same spec succeeds
        store.ensure_embedding_compatible(local_spec)

        # Mismatching provider/model/dimensions raises
        with pytest.raises(ValueError, match="incompatibility"):
            store.ensure_embedding_compatible(gemini_spec)

    def test_legacy_non_empty_collection_rejects_gemini(self, tmp_path):
        store = VectorStore(persist_dir=tmp_path / "legacy", collection_name="legacy_test")
        store.upsert_chunks(
            [{"id": "c1", "text": "legacy chunk", "metadata": {"file_id": "f1"}}],
            [[0.1] * 384],
        )
        assert store.get_embedding_metadata() == {}
        with pytest.raises(ValueError, match="legacy"):
            store.ensure_embedding_compatible(
                {
                    "embedding_provider": "gemini",
                    "embedding_model": "gemini-embedding-001",
                    "embedding_dimensions": 768,
                    "embedding_config_version": "v1",
                }
            )


class TestLightweightImports:
    def test_gemini_embedding_service_and_app_do_not_import_torch(self):
        code = (
            "import os, sys; "
            "os.environ['DEPLOYMENT_PROFILE']='render_free_demo'; "
            "os.environ['EMBEDDING_PROVIDER']='gemini'; "
            "os.environ['RERANKER_ENABLED']='false'; "
            "os.environ['GEMINI_API_KEY']='dummy-key'; "
            "sys.path.insert(0, 'backend'); "
            "import backend.api.main; "
            "from src.indexing.embedding_service import EmbeddingService; "
            "svc = EmbeddingService(); "
            "assert svc.provider == 'gemini'; "
            "assert svc.tokenizer is None; "
            "assert svc.embedding_dimension == 768; "
            "assert 'torch' not in sys.modules, 'torch was imported!'; "
            "assert 'sentence_transformers' not in sys.modules, 'sentence_transformers was imported!'; "
            "print('LIGHTWEIGHT_OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert "LIGHTWEIGHT_OK" in proc.stdout

    def test_embedding_service_gemini_provider_metadata(self, monkeypatch):
        monkeypatch.setattr(Config, "EMBEDDING_PROVIDER", "gemini")
        monkeypatch.setattr(Config, "GEMINI_API_KEY", FAKE_KEY)
        monkeypatch.setattr(Config, "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        monkeypatch.setattr(Config, "GEMINI_EMBEDDING_DIMENSIONS", 768)
        svc = EmbeddingService()
        assert svc.get_metadata() == {
            "embedding_provider": "gemini",
            "embedding_model": "gemini-embedding-001",
            "embedding_dimensions": 768,
            "embedding_config_version": Config.EMBEDDING_CONFIG_VERSION,
        }
