import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Centralized configuration for the Multimodal Knowledge Intelligence System."""

    APP_TITLE = "Multimodal Knowledge Intelligence System"
    BASE_DIR = BASE_DIR

    # Storage paths
    DATA_DIR = BASE_DIR / "data"
    UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(DATA_DIR / "uploads")))
    if not UPLOAD_DIR.is_absolute():
        UPLOAD_DIR = BASE_DIR / UPLOAD_DIR

    CHROMA_PERSIST_DIR = Path(
        os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "vector_store"))
    )
    if not CHROMA_PERSIST_DIR.is_absolute():
        CHROMA_PERSIST_DIR = BASE_DIR / CHROMA_PERSIST_DIR

    CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "knowledge_base")
    LIBRARY_MANIFEST_PATH = Path(
        os.getenv("LIBRARY_MANIFEST_PATH", str(DATA_DIR / "library_manifest.json"))
    )
    if not LIBRARY_MANIFEST_PATH.is_absolute():
        LIBRARY_MANIFEST_PATH = BASE_DIR / LIBRARY_MANIFEST_PATH

    # Supported upload formats and limits (implementation defaults, not DPR mandates)
    SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg")
    MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "20"))

    # OCR configuration
    TESSERACT_CMD = os.getenv("TESSERACT_CMD", "").strip()
    OCR_LANGUAGE = os.getenv("OCR_LANGUAGE", "eng").strip() or "eng"

    # Text processing and retrieval parameters (implementation defaults, not DPR mandates)
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "180"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))
    RETRIEVAL_TOP_K = int(
        os.getenv("RETRIEVAL_TOP_K", os.getenv("TOP_K_RESULTS", "5"))
    )
    TOP_K_RESULTS = RETRIEVAL_TOP_K
    MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.19"))
    MAX_CONTEXT_CHUNKS = int(os.getenv("MAX_CONTEXT_CHUNKS", "5"))

    # Embedding model configuration
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "auto").strip() or "auto"

    # Optional LLM provider configuration
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip()
    LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
    LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip()
    LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "30"))

    @classmethod
    def is_llm_configured(cls) -> bool:
        """Return True when an LLM provider and API key are configured."""
        return bool(cls.LLM_PROVIDER and cls.LLM_API_KEY)
