import logging
from pathlib import Path
from typing import Any

from config import Config
from src.qa.ollama_client import check_ollama_health


def get_logger(name: str = "mkis") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    level = getattr(logging, Config.LOG_LEVEL, logging.INFO)
    logger.setLevel(level)
    return logger


def check_storage_writable(target_dir: Path) -> tuple[bool, str | None]:
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        probe = target_dir / ".write_probe.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True, None
    except Exception as exc:
        return False, str(exc)


def run_startup_checks(check_inference: bool = False) -> dict[str, Any]:
    logger = get_logger()
    runtime = Config.validate_runtime()
    errors = list(runtime["errors"])
    warnings = list(runtime["warnings"])

    required_dirs = [
        Config.DATA_DIR,
        Config.UPLOAD_DIR,
        Config.DOCUMENT_VERSIONS_DIR,
        Config.CHROMA_PERSIST_DIR,
        Config.LEXICAL_INDEX_DIR,
        Config.CONVERSATIONS_DIR,
    ]
    storage_ok = True
    for d in required_dirs:
        ok, err = check_storage_writable(d)
        if not ok:
            storage_ok = False
            errors.append(f"Storage path '{d}' is not writable: {err}")

    inference_status: dict[str, Any] = {"provider": runtime["llm_provider"], "checked": False}
    if check_inference and runtime["llm_provider"] == "ollama":
        h = check_ollama_health(
            base_url=Config.OLLAMA_BASE_URL,
            model_name=Config.OLLAMA_MODEL,
            allow_remote=Config.OLLAMA_ALLOW_REMOTE,
            timeout=3,
        )
        inference_status = {"provider": "ollama", "checked": True, "status": h.get("status"), "reachable": h.get("server_reachable")}
        if not h.get("server_reachable"):
            warnings.append(h.get("message") or "Ollama server is not reachable; retrieval-only fallback active.")

    if errors:
        logger.error("Startup validation errors: %s", "; ".join(errors))
    elif warnings:
        logger.warning("Startup validation warnings: %s", "; ".join(warnings))

    return {
        "ok": len(errors) == 0 and storage_ok,
        "storage_ok": storage_ok,
        "errors": errors,
        "warnings": warnings,
        "runtime": runtime,
        "inference": inference_status,
    }
