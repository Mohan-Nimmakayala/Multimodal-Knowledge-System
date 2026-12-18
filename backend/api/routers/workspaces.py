import re

from fastapi import APIRouter, Depends, HTTPException, Response

from backend.api.dependencies.session import get_session_storage
from backend.api.schemas import (
    WorkspaceCreateRequest,
    WorkspaceListResponse,
    WorkspaceMutationResponse,
    WorkspaceRenameRequest,
)
from runtime_health import get_logger
from src.services.workspace_service import (
    create_workspace,
    delete_workspace,
    list_workspaces,
    rename_workspace,
)

router = APIRouter(prefix="/workspaces", tags=["workspaces"])
logger = get_logger("mkis.api.workspaces")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_id(value: str, label: str = "workspace_id") -> str:
    if not value or not _ID_RE.fullmatch(value):
        raise HTTPException(status_code=400, detail=f"Invalid {label} format.")
    return value


@router.get("", response_model=WorkspaceListResponse)
def api_list_workspaces(storage: dict = Depends(get_session_storage)):
    try:
        items = list_workspaces(manifest_path=storage["workspace_manifest_path"])
        return {"workspaces": items}
    except RuntimeError as exc:
        logger.warning("Workspace registry read error: %s", exc)
        raise HTTPException(status_code=500, detail="Workspace registry could not be read.")
    except Exception as exc:
        logger.exception("Unexpected error listing workspaces: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to list workspaces.")


@router.post("", response_model=WorkspaceMutationResponse, status_code=201)
def api_create_workspace(
    body: WorkspaceCreateRequest,
    storage: dict = Depends(get_session_storage),
):
    try:
        res = create_workspace(body.name, manifest_path=storage["workspace_manifest_path"])
    except RuntimeError as exc:
        logger.warning("Workspace registry error on create: %s", exc)
        raise HTTPException(status_code=500, detail="Workspace registry could not be updated.")

    if not res["success"]:
        err = res.get("error") or "Failed to create workspace."
        code = 409 if "already exists" in err.lower() else 400
        raise HTTPException(status_code=code, detail=err)
    return {"workspace": res["workspace"]}


@router.patch("/{workspace_id}", response_model=WorkspaceMutationResponse)
def api_rename_workspace(
    workspace_id: str,
    body: WorkspaceRenameRequest,
    storage: dict = Depends(get_session_storage),
):
    _validate_id(workspace_id, "workspace_id")
    try:
        res = rename_workspace(
            workspace_id,
            body.name,
            manifest_path=storage["workspace_manifest_path"],
        )
    except RuntimeError as exc:
        logger.warning("Workspace registry error on rename: %s", exc)
        raise HTTPException(status_code=500, detail="Workspace registry could not be updated.")

    if not res["success"]:
        err = res.get("error") or "Failed to rename workspace."
        low = err.lower()
        if "not found" in low:
            raise HTTPException(status_code=404, detail=err)
        if "already exists" in low:
            raise HTTPException(status_code=409, detail=err)
        raise HTTPException(status_code=400, detail=err)
    return {"workspace": res["workspace"]}


@router.delete("/{workspace_id}", status_code=204)
def api_delete_workspace(
    workspace_id: str,
    storage: dict = Depends(get_session_storage),
):
    _validate_id(workspace_id, "workspace_id")
    try:
        res = delete_workspace(
            workspace_id,
            manifest_path=storage["workspace_manifest_path"],
            conversations_dir=storage["conversations_dir"],
            library_manifest_path=storage["library_manifest_path"],
        )
    except RuntimeError as exc:
        logger.warning("Workspace registry error on delete: %s", exc)
        raise HTTPException(status_code=500, detail="Workspace registry could not be updated.")

    if not res["success"]:
        err = res.get("error") or "Failed to delete workspace."
        low = err.lower()
        if "not found" in low:
            raise HTTPException(status_code=404, detail=err)
        if "cannot delete" in low or "still contains" in low:
            raise HTTPException(status_code=409, detail=err)
        raise HTTPException(status_code=400, detail=err)
    return Response(status_code=204)
