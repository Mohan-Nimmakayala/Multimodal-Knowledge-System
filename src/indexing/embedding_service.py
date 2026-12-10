import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from config import Config

_MODEL_CACHE: dict[tuple[str, str], SentenceTransformer] = {}


def resolve_device(requested: str = Config.EMBEDDING_DEVICE) -> str:
    """Select GPU only when requested/auto and CUDA is actually available."""
    choice = (requested or "auto").strip().lower()
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device was requested, but CUDA is not available.")
        return "cuda"
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cpu"


class EmbeddingService:
    """Wrapper around Sentence-Transformers with cached model loading and validation."""

    def __init__(
        self,
        model_name: str = Config.EMBEDDING_MODEL,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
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
    def _get_or_load_model(model_name: str, device: str) -> SentenceTransformer:
        cache_key = (model_name, device)
        if cache_key not in _MODEL_CACHE:
            try:
                _MODEL_CACHE[cache_key] = SentenceTransformer(model_name, device=device)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load embedding model '{model_name}' on device '{device}': {exc}"
                ) from exc
        return _MODEL_CACHE[cache_key]

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = Config.EMBEDDING_BATCH_SIZE,
    ) -> list[list[float]]:
        """Generate and validate dense embeddings for a list of text strings."""
        if not texts:
            return []

        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Cannot generate embeddings for empty or non-string text.")

        try:
            vectors = self._model.encode(
                texts,
                batch_size=batch_size,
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
