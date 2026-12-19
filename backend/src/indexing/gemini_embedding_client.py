import numpy as np
import requests

from config import Config

GEMINI_EMBEDDING_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_FULL_DIM_GEMINI_EMBEDDING = 3072


def _normalize_vector(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0 or not np.isfinite(norm):
        raise RuntimeError("Gemini embedding vector has invalid norm.")
    return vec / norm


class GeminiEmbeddingError(RuntimeError):
    """Safe, credential-free exception for Gemini Embedding API failures."""

    def __init__(self, message: str, status_code: int | None = None, category: str = "provider_error") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.category = category


class GeminiEmbeddingClient:
    """HTTP client for the official Google Gemini Embeddings REST API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
        timeout_seconds: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.api_key = (Config.GEMINI_API_KEY if api_key is None else api_key).strip()
        self.model = (model or Config.GEMINI_EMBEDDING_MODEL).strip()
        if self.model.startswith("models/"):
            self.model = self.model[len("models/"):]
        if not self.model or "embedding" not in self.model.lower():
            raise GeminiEmbeddingError(
                f"Invalid Gemini embedding model '{self.model}'. Expected an embedding model such as 'gemini-embedding-001'.",
                category="invalid_config",
            )
        self.dimensions = int(dimensions if dimensions is not None else Config.GEMINI_EMBEDDING_DIMENSIONS)
        if self.dimensions < 1:
            raise GeminiEmbeddingError("GEMINI_EMBEDDING_DIMENSIONS must be a positive integer.", category="invalid_config")
        self.timeout_seconds = max(
            1, int(timeout_seconds if timeout_seconds is not None else Config.GEMINI_EMBEDDING_TIMEOUT_SECONDS)
        )
        self.batch_size = max(
            1, min(100, int(batch_size if batch_size is not None else Config.GEMINI_EMBEDDING_BATCH_SIZE))
        )

    def _require_api_key(self) -> str:
        if not self.api_key:
            raise GeminiEmbeddingError(
                "GEMINI_API_KEY is not configured for Gemini embeddings.",
                category="missing_credentials",
            )
        return self.api_key

    def _handle_http_error(self, response: requests.Response) -> None:
        code = response.status_code
        if code in (401, 403):
            raise GeminiEmbeddingError(
                f"Gemini Embedding API authentication failed (HTTP {code}).",
                status_code=code,
                category="auth_error",
            )
        if code == 429:
            raise GeminiEmbeddingError(
                "Gemini Embedding API rate limit or quota exceeded (HTTP 429).",
                status_code=code,
                category="rate_limit_or_quota",
            )
        if code >= 500:
            raise GeminiEmbeddingError(
                f"Gemini Embedding API server error (HTTP {code}).",
                status_code=code,
                category="server_error",
            )
        detail = ""
        try:
            err = response.json().get("error") or {}
            msg = str(err.get("message") or "").strip()
            if msg and self.api_key not in msg:
                detail = f" {msg[:200]}"
        except Exception:
            detail = ""
        raise GeminiEmbeddingError(
            f"Gemini Embedding API request failed (HTTP {code}).{detail}",
            status_code=code,
            category="request_error",
        )

    def _validate_and_normalize(self, raw_values: list, normalize: bool = True) -> list[float]:
        arr = np.asarray(raw_values, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.dimensions:
            raise GeminiEmbeddingError(
                f"Embedding dimension mismatch: expected {self.dimensions}, got {arr.shape}.",
                category="invalid_response",
            )
        if not np.isfinite(arr).all():
            raise GeminiEmbeddingError(
                "Gemini embedding contains non-finite (NaN/Inf) values.",
                category="invalid_response",
            )
        if normalize and self.dimensions < _FULL_DIM_GEMINI_EMBEDDING:
            arr = _normalize_vector(arr)
        return arr.tolist()

    def embed_single(self, text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Cannot generate embedding for empty or non-string text.")
        key = self._require_api_key()
        url = f"{GEMINI_EMBEDDING_BASE_URL}/models/{self.model}:embedContent"
        payload = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
            "outputDimensionality": self.dimensions,
        }
        try:
            resp = requests.post(
                url,
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.Timeout as exc:
            raise GeminiEmbeddingError(
                f"Gemini Embedding API request timed out after {self.timeout_seconds}s.",
                category="timeout",
            ) from exc
        except requests.RequestException as exc:
            raise GeminiEmbeddingError(
                "Gemini Embedding API network error.",
                category="network_error",
            ) from exc

        if not resp.ok:
            self._handle_http_error(resp)

        try:
            data = resp.json()
            values = data["embedding"]["values"]
        except Exception as exc:
            raise GeminiEmbeddingError(
                "Gemini Embedding API returned an unexpected response payload.",
                category="invalid_response",
            ) from exc
        return self._validate_and_normalize(values)

    def embed_batch(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        batch_size: int | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Cannot generate embeddings for empty or non-string text.")

        if len(texts) == 1:
            return [self.embed_single(texts[0], task_type=task_type)]

        key = self._require_api_key()
        effective_batch = max(1, min(100, int(batch_size or self.batch_size)))
        url = f"{GEMINI_EMBEDDING_BASE_URL}/models/{self.model}:batchEmbedContents"
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), effective_batch):
            chunk = texts[start:start + effective_batch]
            payload = {
                "requests": [
                    {
                        "model": f"models/{self.model}",
                        "content": {"parts": [{"text": text}]},
                        "taskType": task_type,
                        "outputDimensionality": self.dimensions,
                    }
                    for text in chunk
                ]
            }
            try:
                resp = requests.post(
                    url,
                    headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            except requests.Timeout as exc:
                raise GeminiEmbeddingError(
                    f"Gemini batch Embedding API request timed out after {self.timeout_seconds}s.",
                    category="timeout",
                ) from exc
            except requests.RequestException as exc:
                raise GeminiEmbeddingError(
                    "Gemini batch Embedding API network error.",
                    category="network_error",
                ) from exc

            if not resp.ok:
                self._handle_http_error(resp)

            try:
                data = resp.json()
                embeddings = data["embeddings"]
                if len(embeddings) != len(chunk):
                    raise ValueError("Batch embedding count mismatch.")
            except Exception as exc:
                raise GeminiEmbeddingError(
                    "Gemini batch Embedding API returned an unexpected response payload.",
                    category="invalid_response",
                ) from exc

            for entry in embeddings:
                all_vectors.append(self._validate_and_normalize(entry["values"]))

        return all_vectors
