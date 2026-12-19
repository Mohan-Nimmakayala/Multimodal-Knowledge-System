from typing import Any

import numpy as np

from config import Config

_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def resolve_device(requested: str = Config.EMBEDDING_DEVICE) -> str:
    """Select GPU only when requested/auto and CUDA is actually available."""
    choice = (requested or "auto").strip().lower()
    if choice == "cpu":
        return "cpu"
    import torch

    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device was requested, but CUDA is not available.")
        return "cuda"
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cpu"


class EmbeddingService:
    """Embedding service supporting local Sentence-Transformers (default) and Gemini Embeddings API."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        provider: str | None = None,
        dimensions: int | None = None,
    ) -> None:
        self.provider = (provider or Config.EMBEDDING_PROVIDER or "local").strip().lower() or "local"
        self.config_version = (Config.EMBEDDING_CONFIG_VERSION or "v1").strip() or "v1"
        self._model: Any = None
        self._gemini_client: Any = None

        if self.provider == "gemini":
            from src.indexing.gemini_embedding_client import GeminiEmbeddingClient

            resolved_model = (model_name or Config.GEMINI_EMBEDDING_MODEL).strip()
            resolved_dims = int(
                dimensions if dimensions is not None else Config.GEMINI_EMBEDDING_DIMENSIONS
            )
            self._gemini_client = GeminiEmbeddingClient(
                model=resolved_model,
                dimensions=resolved_dims,
            )
            self.model_name = self._gemini_client.model
            self.device = "api"
            self.embedding_dimension = self._gemini_client.dimensions
            self.max_seq_length = 2048
            self.tokenizer = None
            return

        if self.provider != "local":
            raise ValueError(
                f"Unsupported EMBEDDING_PROVIDER '{self.provider}'. Expected 'local' or 'gemini'."
            )

        self.model_name = (model_name or Config.EMBEDDING_MODEL).strip()
        self.device = resolve_device(device or Config.EMBEDDING_DEVICE)
        self._model = self._get_or_load_model(self.model_name, self.device)
        dim_fn = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        self.embedding_dimension = int(dim_fn())
        self.max_seq_length = int(self._model.max_seq_length)
        self.tokenizer = self._model.tokenizer

    @staticmethod
    def _get_or_load_model(model_name: str, device: str) -> Any:
        cache_key = (model_name, device)
        if cache_key not in _MODEL_CACHE:
            try:
                from sentence_transformers import SentenceTransformer

                _MODEL_CACHE[cache_key] = SentenceTransformer(model_name, device=device)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load embedding model '{model_name}' on device '{device}': {exc}"
                ) from exc
        return _MODEL_CACHE[cache_key]

    def get_metadata(self) -> dict[str, Any]:
        """Return canonical embedding metadata for vector-index compatibility verification."""
        return {
            "embedding_provider": self.provider,
            "embedding_model": self.model_name,
            "embedding_dimensions": int(self.embedding_dimension),
            "embedding_config_version": self.config_version,
        }

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int | None = None,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Generate and validate dense embeddings for a list of text strings."""
        if not texts:
            return []

        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Cannot generate embeddings for empty or non-string text.")

        if self.provider == "gemini":
            return self._gemini_client.embed_batch(
                texts,
                task_type=task_type,
                batch_size=batch_size,
            )

        effective_batch = batch_size if batch_size is not None else Config.EMBEDDING_BATCH_SIZE
        try:
            vectors = self._model.encode(
                texts,
                batch_size=effective_batch,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Embedding generation failed: {exc}") from exc

        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise RuntimeError(
                f"Unexpected embedding shape {vectors.shape} for {len(texts)} input texts."
            )
        if vectors.shape[1] != self.embedding_dimension:
            raise RuntimeError(
                f"Embedding dimension mismatch: expected {self.embedding_dimension}, got {vectors.shape[1]}."
            )
        if not np.isfinite(vectors).all():
            raise RuntimeError("Generated embeddings contain non-finite (NaN/Inf) values.")

        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Generate a single query embedding using RETRIEVAL_QUERY task semantics."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Cannot generate embedding for empty or non-string query.")
        if self.provider == "gemini":
            return self._gemini_client.embed_single(query, task_type="RETRIEVAL_QUERY")
        return self.embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
