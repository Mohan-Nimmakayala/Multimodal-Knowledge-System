import json
from urllib.parse import urlparse

import requests

from config import Config

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

OLLAMA_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["answered", "insufficient_evidence"],
        },
        "answer_markdown": {"type": "string"},
        "citation_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "limitations": {"type": "string"},
    },
    "required": ["status", "answer_markdown", "citation_ids", "limitations"],
}


def is_local_ollama_url(base_url: str) -> bool:
    """Return True only when base_url points to the local loopback host."""
    try:
        parsed = urlparse((base_url or "").strip())
        host = (parsed.hostname or "").lower()
        return parsed.scheme in ("http", "https") and host in LOCAL_HOSTS
    except ValueError:
        return False


def check_ollama_health(
    base_url: str = Config.OLLAMA_BASE_URL,
    model_name: str = Config.OLLAMA_MODEL,
    allow_remote: bool = Config.OLLAMA_ALLOW_REMOTE,
    timeout: int = 5,
) -> dict:
    """Check whether the local Ollama server is reachable and the configured model is installed."""
    clean_url = (base_url or "").strip().rstrip("/")
    clean_model = (model_name or "").strip()

    if not is_local_ollama_url(clean_url) and not allow_remote:
        return {
            "server_reachable": False,
            "model_configured": bool(clean_model),
            "model_available": False,
            "installed_models": [],
            "status": "blocked_non_local",
            "message": (
                f"Non-local Ollama endpoint '{clean_url}' is blocked unless "
                "OLLAMA_ALLOW_REMOTE=true is explicitly configured."
            ),
        }

    try:
        resp = requests.get(f"{clean_url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        models = [
            str(m.get("name") or m.get("model"))
            for m in (payload.get("models") or [])
            if m.get("name") or m.get("model")
        ]
    except Exception as exc:
        return {
            "server_reachable": False,
            "model_configured": bool(clean_model),
            "model_available": False,
            "installed_models": [],
            "status": "server_unavailable",
            "message": f"Ollama server is unavailable at '{clean_url}': {exc}",
        }

    if not clean_model:
        return {
            "server_reachable": True,
            "model_configured": False,
            "model_available": False,
            "installed_models": models,
            "status": "model_not_configured",
            "message": "Ollama is running, but OLLAMA_MODEL is not configured.",
        }

    if clean_model not in models:
        return {
            "server_reachable": True,
            "model_configured": True,
            "model_available": False,
            "installed_models": models,
            "status": "model_not_installed",
            "message": f"Ollama is running, but model '{clean_model}' is not installed.",
        }

    return {
        "server_reachable": True,
        "model_configured": True,
        "model_available": True,
        "installed_models": models,
        "status": "ready",
        "message": f"Ollama connected; model '{clean_model}' is available.",
    }


def call_ollama_chat(
    system_prompt: str,
    user_prompt: str,
    model: str,
    base_url: str = Config.OLLAMA_BASE_URL,
    temperature: float = Config.OLLAMA_TEMPERATURE,
    timeout: int = Config.OLLAMA_TIMEOUT_SECONDS,
    allow_remote: bool = Config.OLLAMA_ALLOW_REMOTE,
) -> dict:
    """Invoke Ollama's native /api/chat endpoint with JSON Schema structured output."""
    clean_url = (base_url or "").strip().rstrip("/")
    if not is_local_ollama_url(clean_url) and not allow_remote:
        raise ValueError(
            f"Refusing to send document evidence to non-local Ollama URL '{clean_url}'."
        )

    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "format": OLLAMA_RESPONSE_SCHEMA,
        "options": {"temperature": float(temperature), "num_ctx": 8192},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    resp = requests.post(f"{clean_url}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    message = data.get("message") or {}
    raw_content = (message.get("content") or "").strip()
    if not raw_content:
        raise ValueError("Ollama response message content was empty.")

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Ollama returned malformed JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Ollama structured output must be a JSON object.")

    for req_key in ("status", "answer_markdown", "citation_ids", "limitations"):
        if req_key not in parsed:
            raise ValueError(f"Ollama structured output missing required field '{req_key}'.")

    if parsed["status"] not in ("answered", "insufficient_evidence"):
        raise ValueError(f"Invalid Ollama response status: {parsed['status']!r}")

    if not isinstance(parsed["citation_ids"], list):
        raise ValueError("Ollama 'citation_ids' field must be a list.")

    return parsed
