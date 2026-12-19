import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Config
from runtime_health import run_startup_checks
from backend.api.dependencies.runtime import RuntimeResourceManager
from backend.api.routers import (
    chat,
    conversations,
    documents,
    health,
    sources,
    workspaces,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.runtime_manager = RuntimeResourceManager()
    app.state.startup_status = run_startup_checks(check_inference=False)
    yield
    app.state.runtime_manager.shutdown()


def _mount_frontend_spa(app: FastAPI, dist_dir: Path | None = None) -> None:
    """Serve the built React SPA when FRONTEND_DIST_DIR contains index.html."""
    target = Path(dist_dir if dist_dir is not None else Config.FRONTEND_DIST_DIR).resolve()
    index_file = target / "index.html"
    if not target.is_dir() or not index_file.is_file():
        return

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        clean_path = full_path.lstrip("/")
        if clean_path == "api" or clean_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found.")

        if clean_path:
            candidate = (target / clean_path).resolve()
            if candidate.is_relative_to(target) and candidate.is_file():
                return FileResponse(candidate)

        return FileResponse(index_file)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Multimodal Knowledge Assistant API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=Config.CORS_ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "error_type": "http_error"},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": jsonable_encoder(exc.errors()), "error_type": "validation_error"},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "error_type": "internal_error"},
        )

    app.include_router(health.router, prefix="/api")
    app.include_router(workspaces.router, prefix="/api")
    app.include_router(conversations.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(sources.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")
    _mount_frontend_spa(app)
    return app


app = create_app()
