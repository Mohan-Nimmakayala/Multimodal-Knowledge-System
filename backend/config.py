import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Centralized configuration for the Multimodal Knowledge Intelligence System."""

    APP_TITLE = "Multimodal Knowledge Intelligence System"
    BASE_DIR = BASE_DIR
    APP_PROFILE = os.getenv("APP_PROFILE", "local").strip().lower() or "local"
    APP_ENV = os.getenv("APP_ENV", "development").strip().lower() or "development"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"

    _raw_data_dir = Path(os.getenv("APP_DATA_DIR", str(BASE_DIR / "data")))
    DATA_DIR = _raw_data_dir if _raw_data_dir.is_absolute() else (BASE_DIR / _raw_data_dir)
    UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(DATA_DIR / "uploads")))
    if not UPLOAD_DIR.is_absolute():
        UPLOAD_DIR = BASE_DIR / UPLOAD_DIR
    DOCUMENT_VERSIONS_DIR = Path(
        os.getenv("DOCUMENT_VERSIONS_DIR", str(DATA_DIR / "document_versions"))
    )
    if not DOCUMENT_VERSIONS_DIR.is_absolute():
        DOCUMENT_VERSIONS_DIR = BASE_DIR / DOCUMENT_VERSIONS_DIR

    CHROMA_PERSIST_DIR = Path(
        os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "vector_store"))
    )
    if not CHROMA_PERSIST_DIR.is_absolute():
        CHROMA_PERSIST_DIR = BASE_DIR / CHROMA_PERSIST_DIR

    CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "knowledge_base")
    VISUAL_ANALYSIS_DIR = Path(
        os.getenv("VISUAL_ANALYSIS_DIR", str(DATA_DIR / "visual_analysis"))
    )
    if not VISUAL_ANALYSIS_DIR.is_absolute():
        VISUAL_ANALYSIS_DIR = BASE_DIR / VISUAL_ANALYSIS_DIR
    LEXICAL_INDEX_DIR = Path(
        os.getenv("LEXICAL_INDEX_DIR", str(DATA_DIR / "lexical_index"))
    )
    if not LEXICAL_INDEX_DIR.is_absolute():
        LEXICAL_INDEX_DIR = BASE_DIR / LEXICAL_INDEX_DIR
    LIBRARY_MANIFEST_PATH = Path(
        os.getenv("LIBRARY_MANIFEST_PATH", str(DATA_DIR / "library_manifest.json"))
    )
    if not LIBRARY_MANIFEST_PATH.is_absolute():
        LIBRARY_MANIFEST_PATH = BASE_DIR / LIBRARY_MANIFEST_PATH
    WORKSPACE_MANIFEST_PATH = Path(
        os.getenv("WORKSPACE_MANIFEST_PATH", str(DATA_DIR / "workspace_manifest.json"))
    )
    if not WORKSPACE_MANIFEST_PATH.is_absolute():
        WORKSPACE_MANIFEST_PATH = BASE_DIR / WORKSPACE_MANIFEST_PATH
    CONVERSATIONS_DIR = Path(
        os.getenv("CONVERSATIONS_DIR", str(DATA_DIR / "conversations"))
    )
    if not CONVERSATIONS_DIR.is_absolute():
        CONVERSATIONS_DIR = BASE_DIR / CONVERSATIONS_DIR
    GRAPH_DB_PATH = Path(
        os.getenv("GRAPH_DB_PATH", str(DATA_DIR / "knowledge_graph" / "graph.db"))
    )
    if not GRAPH_DB_PATH.is_absolute():
        GRAPH_DB_PATH = BASE_DIR / GRAPH_DB_PATH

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

    # Hybrid search & Reciprocal Rank Fusion (RRF) parameters
    RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower() or "hybrid"
    RRF_K = int(os.getenv("RRF_K", "60"))
    DENSE_RRF_WEIGHT = float(os.getenv("DENSE_RRF_WEIGHT", "1.0"))
    BM25_RRF_WEIGHT = float(os.getenv("BM25_RRF_WEIGHT", "1.0"))
    DENSE_CANDIDATE_K = int(os.getenv("DENSE_CANDIDATE_K", "20"))
    BM25_CANDIDATE_K = int(os.getenv("BM25_CANDIDATE_K", "20"))
    HYBRID_FINAL_TOP_K = int(os.getenv("HYBRID_FINAL_TOP_K", str(RETRIEVAL_TOP_K)))

    # Stage 11: Cross-Encoder Reranking & Query Refinement
    RERANKER_ENABLED = (
        os.getenv("RERANKER_ENABLED", "true").strip().lower() == "true"
    )
    RERANKER_MODEL_ID = (
        os.getenv("RERANKER_MODEL_ID", "cross-encoder/ms-marco-MiniLM-L6-v2").strip()
        or "cross-encoder/ms-marco-MiniLM-L6-v2"
    )
    RERANK_CANDIDATE_K = int(os.getenv("RERANK_CANDIDATE_K", "20"))
    RERANK_FINAL_TOP_K = int(os.getenv("RERANK_FINAL_TOP_K", str(HYBRID_FINAL_TOP_K)))
    RERANK_BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", "16"))
    RERANK_MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "512"))

    QUERY_REFINEMENT_ENABLED = (
        os.getenv("QUERY_REFINEMENT_ENABLED", "true").strip().lower() == "true"
    )
    MAX_RETRIEVAL_QUERIES = int(os.getenv("MAX_RETRIEVAL_QUERIES", "3"))
    QUERY_REFINEMENT_TIMEOUT_SECONDS = int(
        os.getenv("QUERY_REFINEMENT_TIMEOUT_SECONDS", "30")
    )

    # Embedding model configuration
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "auto").strip() or "auto"

    # Optional LLM provider configuration (Ollama local default; OpenAI-compatible also supported)
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip()
    LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
    LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip()
    LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "30"))

    # Local Ollama configuration
    OLLAMA_BASE_URL = (
        os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
        or "http://localhost:11434"
    )
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b").strip()
    OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180"))
    OLLAMA_VISION_TIMEOUT_SECONDS = int(
        os.getenv("OLLAMA_VISION_TIMEOUT_SECONDS", "240")
    )
    OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))
    OLLAMA_ALLOW_REMOTE = (
        os.getenv("OLLAMA_ALLOW_REMOTE", "false").strip().lower() == "true"
    )
    ENABLE_IMAGE_VISION = (
        os.getenv("ENABLE_IMAGE_VISION", "true").strip().lower() == "true"
    )

    # Stage 16: Conversational Assistant & History
    CONVERSATION_CONTEXT_ENABLED = (
        os.getenv("CONVERSATION_CONTEXT_ENABLED", "true").strip().lower() == "true"
    )
    CONVERSATION_MAX_CONTEXT_MESSAGES = int(
        os.getenv("CONVERSATION_MAX_CONTEXT_MESSAGES", "8")
    )
    CONVERSATION_MAX_CONTEXT_CHARS = int(
        os.getenv("CONVERSATION_MAX_CONTEXT_CHARS", "12000")
    )
    CONVERSATION_CONTEXT_TIMEOUT_SECONDS = int(
        os.getenv("CONVERSATION_CONTEXT_TIMEOUT_SECONDS", "30")
    )
    CONVERSATION_PERSISTENCE_ENABLED = (
        os.getenv("CONVERSATION_PERSISTENCE_ENABLED", "true").strip().lower() == "true"
    )

    # Stage 17: Knowledge Graph Extraction & Construction
    GRAPH_EXTRACTION_ENABLED = (
        os.getenv("GRAPH_EXTRACTION_ENABLED", "true").strip().lower() == "true"
    )
    GRAPH_MODEL_ID = os.getenv("GRAPH_MODEL_ID", OLLAMA_MODEL).strip() or OLLAMA_MODEL
    GRAPH_EXTRACTION_TIMEOUT_SECONDS = int(
        os.getenv("GRAPH_EXTRACTION_TIMEOUT_SECONDS", "90")
    )
    GRAPH_MAX_CHUNKS_PER_RUN = int(os.getenv("GRAPH_MAX_CHUNKS_PER_RUN", "20"))
    GRAPH_MAX_ENTITIES_PER_CHUNK = int(
        os.getenv("GRAPH_MAX_ENTITIES_PER_CHUNK", "12")
    )
    GRAPH_MAX_RELATIONS_PER_CHUNK = int(
        os.getenv("GRAPH_MAX_RELATIONS_PER_CHUNK", "16")
    )
    GRAPH_RETRY_FAILED_CHUNKS = (
        os.getenv("GRAPH_RETRY_FAILED_CHUNKS", "false").strip().lower() == "true"
    )

    # Stage 18: Graph RAG Retrieval & Reasoning
    GRAPH_RETRIEVAL_ENABLED = (
        os.getenv("GRAPH_RETRIEVAL_ENABLED", "true").strip().lower() == "true"
    )
    GRAPH_RETRIEVAL_MODE = (
        os.getenv("GRAPH_RETRIEVAL_MODE", "hybrid_graph").strip().lower()
        or "hybrid_graph"
    )
    GRAPH_MAX_HOPS = max(1, min(3, int(os.getenv("GRAPH_MAX_HOPS", "2"))))
    GRAPH_MAX_SEED_ENTITIES = max(1, int(os.getenv("GRAPH_MAX_SEED_ENTITIES", "5")))
    GRAPH_MAX_NEIGHBORS_PER_ENTITY = max(
        1, int(os.getenv("GRAPH_MAX_NEIGHBORS_PER_ENTITY", "10"))
    )
    GRAPH_MAX_PATHS = max(1, int(os.getenv("GRAPH_MAX_PATHS", "20")))
    GRAPH_MAX_CANDIDATE_CHUNKS = max(
        1, int(os.getenv("GRAPH_MAX_CANDIDATE_CHUNKS", "20"))
    )
    GRAPH_TRAVERSAL_TIMEOUT_SECONDS = float(
        os.getenv("GRAPH_TRAVERSAL_TIMEOUT_SECONDS", "5")
    )
    GRAPH_RRF_WEIGHT = float(os.getenv("GRAPH_RRF_WEIGHT", "1.0"))
    GRAPH_DIRECT_MATCH_WEIGHT = float(os.getenv("GRAPH_DIRECT_MATCH_WEIGHT", "1.0"))
    GRAPH_PATH_LENGTH_PENALTY = (
        os.getenv("GRAPH_PATH_LENGTH_PENALTY", "true").strip().lower() == "true"
    )

    # Stage 19: Bounded Agentic RAG
    AGENTIC_RAG_ENABLED = (
        os.getenv("AGENTIC_RAG_ENABLED", "true").strip().lower() == "true"
    )
    AGENT_MAX_RETRIEVAL_ROUNDS = max(
        1, min(3, int(os.getenv("AGENT_MAX_RETRIEVAL_ROUNDS", "2")))
    )
    AGENT_MAX_TOOL_CALLS = max(1, int(os.getenv("AGENT_MAX_TOOL_CALLS", "4")))
    AGENT_MAX_TOTAL_CANDIDATES = max(
        5, int(os.getenv("AGENT_MAX_TOTAL_CANDIDATES", "40"))
    )
    AGENT_MAX_QUERY_VARIANTS = max(
        1, min(3, int(os.getenv("AGENT_MAX_QUERY_VARIANTS", "3")))
    )
    AGENT_PLANNER_TIMEOUT_SECONDS = int(
        os.getenv("AGENT_PLANNER_TIMEOUT_SECONDS", "30")
    )
    AGENT_EVIDENCE_ASSESSMENT_TIMEOUT_SECONDS = int(
        os.getenv("AGENT_EVIDENCE_ASSESSMENT_TIMEOUT_SECONDS", "20")
    )
    AGENT_TOTAL_EXECUTION_TIMEOUT_SECONDS = float(
        os.getenv("AGENT_TOTAL_EXECUTION_TIMEOUT_SECONDS", "60")
    )
    AGENT_ENABLE_SECOND_RETRIEVAL = (
        os.getenv("AGENT_ENABLE_SECOND_RETRIEVAL", "true").strip().lower() == "true"
    )

    # Stage 20: Analytics, Evaluation Dashboard & Multilingual Retrieval
    ANALYTICS_ENABLED = (
        os.getenv("ANALYTICS_ENABLED", "true").strip().lower() == "true"
    )
    ANALYTICS_DB_PATH = Path(
        os.getenv("ANALYTICS_DB_PATH", str(DATA_DIR / "analytics" / "analytics.db"))
    )
    if not ANALYTICS_DB_PATH.is_absolute():
        ANALYTICS_DB_PATH = BASE_DIR / ANALYTICS_DB_PATH
    ANALYTICS_RETENTION_DAYS = max(1, int(os.getenv("ANALYTICS_RETENTION_DAYS", "90")))
    ANALYTICS_STORE_QUERY_TEXT = (
        os.getenv("ANALYTICS_STORE_QUERY_TEXT", "false").strip().lower() == "true"
    )
    ANALYTICS_BATCH_SIZE = max(1, int(os.getenv("ANALYTICS_BATCH_SIZE", "50")))

    MULTILINGUAL_RETRIEVAL_ENABLED = (
        os.getenv("MULTILINGUAL_RETRIEVAL_ENABLED", "true").strip().lower() == "true"
    )
    MULTILINGUAL_EMBEDDING_MODEL = (
        os.getenv("MULTILINGUAL_EMBEDDING_MODEL", "intfloat/multilingual-e5-small").strip()
        or "intfloat/multilingual-e5-small"
    )
    MULTILINGUAL_CHROMA_COLLECTION = (
        os.getenv("MULTILINGUAL_CHROMA_COLLECTION", "knowledge_base_multilingual").strip()
        or "knowledge_base_multilingual"
    )
    MULTILINGUAL_EMBEDDING_SCHEMA_VERSION = (
        os.getenv("MULTILINGUAL_EMBEDDING_SCHEMA_VERSION", "me5_v1").strip()
        or "me5_v1"
    )
    MULTILINGUAL_INDEX_BATCH_SIZE = max(
        1, int(os.getenv("MULTILINGUAL_INDEX_BATCH_SIZE", "25"))
    )
    MULTILINGUAL_MIN_RELEVANCE_SCORE = float(
        os.getenv("MULTILINGUAL_MIN_RELEVANCE_SCORE", "0.65")
    )
    OCR_LANGUAGES = os.getenv("OCR_LANGUAGES", OCR_LANGUAGE).strip() or OCR_LANGUAGE

    @classmethod
    def is_llm_configured(cls) -> bool:
        """Return True when a supported LLM provider has its required configuration."""
        provider = cls.LLM_PROVIDER.lower()
        if provider == "ollama":
            return bool(cls.OLLAMA_MODEL)
        return bool(provider and cls.LLM_API_KEY)

    @classmethod
    def validate_runtime(cls) -> dict:
        errors = []
        warnings = []
        if cls.MAX_FILE_SIZE_MB < 1:
            errors.append("MAX_FILE_SIZE_MB must be at least 1.")
        provider = cls.LLM_PROVIDER.strip().lower()
        if provider in ("openai", "openai_compatible") and not cls.LLM_API_KEY:
            warnings.append("LLM_API_KEY is not set; retrieval-only fallback will be used.")
        elif provider == "ollama":
            from urllib.parse import urlparse

            host = (urlparse(cls.OLLAMA_BASE_URL).hostname or "").lower()
            if host not in ("localhost", "127.0.0.1", "::1") and not cls.OLLAMA_ALLOW_REMOTE:
                warnings.append("Remote OLLAMA_BASE_URL is blocked unless OLLAMA_ALLOW_REMOTE=true.")
        return {
            "ok": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "app_env": cls.APP_ENV,
            "data_dir": str(cls.DATA_DIR),
            "llm_provider": provider or "none",
        }
