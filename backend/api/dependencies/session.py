from fastapi import Request, Response

from config import Config
from src.services.migration_service import migrate_to_phase4
from src.services.session_storage import (
    generate_session_id,
    is_valid_session_id,
    resolve_runtime_storage_paths,
)


def _ensure_migrated(storage: dict) -> dict:
    migrate_to_phase4(
        workspace_manifest_path=storage["workspace_manifest_path"],
        library_manifest_path=storage["library_manifest_path"],
        conversations_dir=storage["conversations_dir"],
        lexical_index_dir=storage["lexical_index_dir"],
        chroma_persist_dir=storage["chroma_persist_dir"],
        chroma_collection_name=storage["chroma_collection_name"],
    )
    return storage


def get_session_storage(request: Request, response: Response) -> dict:
    """Resolve storage paths for the current request (local persistent or HttpOnly cookie session)."""
    profile = (Config.APP_PROFILE or "local").strip().lower()
    if profile != "community_cloud":
        return _ensure_migrated(resolve_runtime_storage_paths(profile=profile))

    raw_sid = request.cookies.get(Config.SESSION_COOKIE_NAME)
    if is_valid_session_id(raw_sid):
        sid = raw_sid.strip()
    else:
        sid = generate_session_id()
        response.set_cookie(
            key=Config.SESSION_COOKIE_NAME,
            value=sid,
            httponly=True,
            samesite=Config.SESSION_COOKIE_SAMESITE,
            secure=Config.SESSION_COOKIE_SECURE,
            path="/",
        )
    return _ensure_migrated(resolve_runtime_storage_paths(session_id=sid, profile="community_cloud"))
