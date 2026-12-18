import os
import re
import secrets
import tempfile
from pathlib import Path

from config import Config

CLOUD_SESSION_NAMESPACE = "sessions_v2"
_SESSION_ID_RE = re.compile(r"^[a-f0-9]{32,64}$")


def generate_session_id() -> str:
    """Generate a cryptographically secure 256-bit hex session identifier."""
    return secrets.token_hex(32)


def is_valid_session_id(session_id: str | None) -> bool:
    """Validate that a session identifier is a strict lowercase hex token."""
    if not session_id or not isinstance(session_id, str):
        return False
    return bool(_SESSION_ID_RE.fullmatch(session_id.strip()))


def resolve_runtime_storage_paths(
    session_id: str | None = None,
    profile: str | None = None,
    base_data_dir: Path | None = None,
) -> dict:
    """Resolve persistent local paths or session-isolated hosted paths under sessions_v2."""
    active_profile = (profile or Config.APP_PROFILE or "local").strip().lower() or "local"
    if active_profile != "community_cloud":
        return {
            "profile": active_profile,
            "session_id": "",
            "session_root": Config.DATA_DIR,
            "chroma_persist_dir": Config.CHROMA_PERSIST_DIR,
            "chroma_collection_name": Config.CHROMA_COLLECTION_NAME,
            "upload_dir": Config.UPLOAD_DIR,
            "library_manifest_path": Config.LIBRARY_MANIFEST_PATH,
            "workspace_manifest_path": Config.WORKSPACE_MANIFEST_PATH,
            "lexical_index_dir": Config.LEXICAL_INDEX_DIR,
            "visual_analysis_dir": Config.VISUAL_ANALYSIS_DIR,
            "document_versions_dir": Config.DOCUMENT_VERSIONS_DIR,
            "conversations_dir": Config.CONVERSATIONS_DIR,
        }

    sid = session_id.strip() if is_valid_session_id(session_id) else generate_session_id()
    if base_data_dir is not None:
        cloud_root = Path(base_data_dir).resolve()
    elif os.getenv("APP_DATA_DIR", "").strip():
        cloud_root = Config.DATA_DIR.resolve()
    else:
        cloud_root = (Path(tempfile.gettempdir()) / "mkis-community-cloud-data").resolve()

    session_root = (cloud_root / CLOUD_SESSION_NAMESPACE / sid).resolve()
    if not session_root.is_relative_to(cloud_root):
        raise ValueError("Resolved session storage path escaped configured cloud root.")

    return {
        "profile": active_profile,
        "session_id": sid,
        "session_root": session_root,
        "chroma_persist_dir": session_root / "vector_store",
        "chroma_collection_name": f"kb_session_{sid[:16]}",
        "upload_dir": session_root / "uploads",
        "library_manifest_path": session_root / "library_manifest.json",
        "workspace_manifest_path": session_root / "workspace_manifest.json",
        "lexical_index_dir": session_root / "lexical_index",
        "visual_analysis_dir": session_root / "visual_analysis",
        "document_versions_dir": session_root / "document_versions",
        "conversations_dir": session_root / "conversations",
    }
