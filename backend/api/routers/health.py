from fastapi import APIRouter
from fastapi.responses import JSONResponse

from config import Config
from runtime_health import check_storage_writable
from src.qa.provider_router import get_provider_status
from src.services.session_storage import resolve_runtime_storage_paths

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check():
    """Return non-sensitive application, storage, and Gemini configuration readiness."""
    profile = (Config.APP_PROFILE or "local").strip().lower() or "local"
    storage_paths = resolve_runtime_storage_paths(profile=profile)
    target_dir = (
        storage_paths["session_root"].parent.parent
        if profile == "community_cloud"
        else storage_paths["session_root"]
    )
    storage_ready, _ = check_storage_writable(target_dir)
    provider_status = get_provider_status()

    payload = {
        "status": "ok" if storage_ready else "degraded",
        "application": "Multimodal Knowledge Assistant",
        "profile": profile,
        "storage_ready": bool(storage_ready),
        **provider_status,
    }
    status_code = 200 if storage_ready else 503
    return JSONResponse(status_code=status_code, content=payload)
