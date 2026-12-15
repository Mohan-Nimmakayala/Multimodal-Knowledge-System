import threading
from typing import Any

import numpy as np

from config import Config
from src.indexing.embedding_service import resolve_device

_ML_MODEL_LOCK = threading.Lock()
_ML_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _is_e5_model(model_name: str) -> bool:
    return "e5" in (model_name or "").lower()


def format_query_for_model(query: str, model_name: str) -> str:
    clean = (query or "").strip()
    if not clean:
        return ""
    if _is_e5_model(model_name) and not clean.lower().startswith("query:"):
        return f"query: {clean}"
    return clean


def format_passage_for_model(text: str, model_name: str) -> str:
    clean = (text or "").strip()
    if not clean:
        return ""
    if _is_e5_model(model_name) and not clean.lower().startswith("passage:"):
        return f"passage: {clean}"
    return clean


class MultilingualEmbeddingService:
    """Lazy-cached local multilingual embedding service with E5 query/passage prefixes."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        model_loader: Any = None,
    ) -> None:
        self.model_name = (model_name or Config.MULTILINGUAL_EMBEDDING_MODEL).strip()
        self.device = resolve_device(device or Config.EMBEDDING_DEVICE)
        self._model_loader = model_loader
        self._model: Any = None
        self.embedding_dimension: int | None = None
        self.max_seq_length: int | None = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        cache_key = (self.model_name, self.device)
        with _ML_MODEL_LOCK:
            if self._model_loader is not None:
                model = self._model_loader(self.model_name, self.device)
            elif cache_key in _ML_MODEL_CACHE:
                model = _ML_MODEL_CACHE[cache_key]
            else:
                try:
                    from sentence_transformers import SentenceTransformer

                    model = SentenceTransformer(self.model_name, device=self.device)
                    _ML_MODEL_CACHE[cache_key] = model
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to load multilingual embedding model '{self.model_name}': {exc}"
                    ) from exc

        dim_fn = getattr(
            model,
            "get_embedding_dimension",
            getattr(model, "get_sentence_embedding_dimension", None),
        )
        self.embedding_dimension = int(dim_fn()) if dim_fn else None
        self.max_seq_length = int(getattr(model, "max_seq_length", 512))
        self._model = model
        return model

    def _encode(self, texts: list[str], batch_size: int = Config.EMBEDDING_BATCH_SIZE) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Cannot embed empty or non-string text.")
        model = self._ensure_loaded()
        try:
            vectors = model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Multilingual embedding generation failed: {exc}") from exc

        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            raise RuntimeError(f"Unexpected embedding shape {arr.shape} for {len(texts)} inputs.")
        if self.embedding_dimension and arr.shape[1] != self.embedding_dimension:
            raise RuntimeError(
                f"Embedding dimension mismatch: expected {self.embedding_dimension}, got {arr.shape[1]}."
            )
        if not np.isfinite(arr).all():
            raise RuntimeError("Multilingual embedding output contained NaN or Inf.")
        return arr.tolist()

    def embed_query(self, query: str) -> list[float]:
        formatted = format_query_for_model(query, self.model_name)
        if not formatted:
            raise ValueError("Query cannot be empty.")
        return self._encode([formatted], batch_size=1)[0]

    def embed_passages(
        self,
        texts: list[str],
        batch_size: int = Config.EMBEDDING_BATCH_SIZE,
    ) -> list[list[float]]:
        formatted = [format_passage_for_model(t, self.model_name) for t in texts]
        return self._encode(formatted, batch_size=batch_size)
