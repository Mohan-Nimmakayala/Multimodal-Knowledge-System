import threading

from fastapi import Request

from src.indexing.embedding_service import EmbeddingService


class RuntimeResourceManager:
    """Process-scoped manager for shared heavy backend resources."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._embedding_service: EmbeddingService | None = None
        self._embedding_error: str | None = None

    def get_embedding_service(self) -> EmbeddingService:
        """Lazily initialize and return the singleton EmbeddingService."""
        if self._embedding_service is not None:
            return self._embedding_service
        with self._lock:
            if self._embedding_service is not None:
                return self._embedding_service
            try:
                self._embedding_service = EmbeddingService()
                self._embedding_error = None
                return self._embedding_service
            except Exception as exc:
                self._embedding_error = str(exc)
                raise RuntimeError(f"Embedding service initialization failed: {exc}") from exc

    def shutdown(self) -> None:
        with self._lock:
            self._embedding_service = None
            self._embedding_error = None


def get_runtime_manager(request: Request) -> RuntimeResourceManager:
    manager = getattr(request.app.state, "runtime_manager", None)
    if manager is None:
        manager = RuntimeResourceManager()
        request.app.state.runtime_manager = manager
    return manager


def get_embedding_service(request: Request) -> EmbeddingService:
    return get_runtime_manager(request).get_embedding_service()
