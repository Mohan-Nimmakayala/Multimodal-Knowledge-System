import json
import random
import re
import time
from typing import Any

import requests

from config import Config

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._\-]+", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)


class GeminiCallError(RuntimeError):
    """Sanitized Gemini API error carrying a failure category without secrets."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


ProviderCallError = GeminiCallError


def classify_http_error(status_code: int) -> tuple[str, str]:
    """Map an HTTP status code from the Gemini OpenAI-compatible API to a safe category and message."""
    mapping = {
        400: ("invalid_request", "LLM provider rejected the request parameters (HTTP 400)."),
        401: ("auth_error", "LLM API authentication failed (HTTP 401). Check configured API key."),
        403: ("permission_denied", "LLM API access denied or project permission issue (HTTP 403)."),
        404: ("not_found", "LLM model or endpoint was not found (HTTP 404)."),
        429: ("rate_limit_or_quota", "LLM API quota or rate limit exceeded (HTTP 429). Please try again later."),
    }
    if status_code in mapping:
        return mapping[status_code]
    if 500 <= status_code < 600:
        return ("server_error", f"LLM provider encountered a server error (HTTP {status_code}).")
    return ("http_error", f"LLM provider returned HTTP {status_code}.")


def sanitize_provider_error(message: str | None, *secrets: str) -> str:
    """Redact API keys and bearer tokens from any error text."""
    clean = str(message or "").strip() or "Provider request failed."
    for secret in secrets:
        if secret and secret in clean:
            clean = clean.replace(secret, "[REDACTED]")
    clean = _BEARER_RE.sub("Bearer [REDACTED]", clean)
    return clean


def sanitize_gemini_error(message: str | None, api_key: str = "") -> str:
    """Redact Gemini API keys and bearer tokens from any error text."""
    return sanitize_provider_error(message, api_key)


def resolve_gemini_settings(
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int | None = None,
) -> tuple[str, str, str, int]:
    resolved_key = (Config.GEMINI_API_KEY if api_key is None else api_key).strip()
    resolved_model = (
        (Config.GEMINI_MODEL if model is None else model).strip() or DEFAULT_GEMINI_MODEL
    )
    resolved_url = (base_url or GEMINI_OPENAI_BASE_URL).strip().rstrip("/")
    resolved_timeout = max(
        1,
        int(Config.LLM_TIMEOUT_SECONDS if timeout is None else timeout),
    )
    return resolved_key, resolved_model, resolved_url, resolved_timeout


def is_gemini_configured(
    api_key: str | None = None,
    model: str | None = None,
) -> bool:
    """Return True when Gemini credentials and model are configured."""
    resolved_key, resolved_model, _, _ = resolve_gemini_settings(
        api_key=api_key,
        model=model,
    )
    return bool(resolved_key and resolved_model)


def _post_gemini_chat(
    messages: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int | None = None,
    temperature: float | None = 0.0,
    response_format: dict[str, Any] | None = None,
    max_retries: int = 1,
) -> str:
    resolved_key, resolved_model, resolved_url, resolved_timeout = resolve_gemini_settings(
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout=timeout,
    )
    if not resolved_key:
        raise GeminiCallError("missing_credentials", "GEMINI_API_KEY is not configured.")
    if not resolved_model:
        raise GeminiCallError("missing_configuration", "GEMINI_MODEL is not configured.")

    url = f"{resolved_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {resolved_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": resolved_model,
        "messages": messages,
    }
    if temperature is not None and not resolved_model.lower().startswith("gemini-3.6-flash"):
        payload["temperature"] = float(temperature)
    if response_format is not None:
        payload["response_format"] = response_format

    transient_categories = frozenset({"server_error", "timeout", "connection_error"})
    attempts = max(1, min(3, 1 + int(max_retries)))
    response = None
    for attempt in range(attempts):
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=resolved_timeout)
            response.raise_for_status()
            break
        except requests.exceptions.Timeout:
            err = GeminiCallError(
                "timeout", f"LLM provider request timed out after {resolved_timeout}s."
            )
        except requests.exceptions.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else 0
            cat, msg = classify_http_error(code)
            err = GeminiCallError(cat, msg)
        except requests.exceptions.RequestException:
            err = GeminiCallError("connection_error", "LLM provider connection failed.")
        except Exception as exc:
            err = GeminiCallError("provider_error", sanitize_gemini_error(str(exc), resolved_key))

        if attempt + 1 >= attempts or err.category not in transient_categories:
            raise err from None
        delay = (0.2 * (2 ** attempt)) + random.uniform(0.0, 0.1)
        time.sleep(delay)

    try:
        data = response.json()
    except ValueError:
        raise GeminiCallError("malformed_response", "LLM response was not valid JSON.") from None

    if not isinstance(data, dict):
        raise GeminiCallError("malformed_response", "LLM response payload had an unexpected structure.")

    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise GeminiCallError("malformed_response", "LLM response contained no choices.")

    message = choices[0].get("message") or {}
    content = (message.get("content") or "").strip()
    if not content:
        raise GeminiCallError("malformed_response", "LLM response content was empty.")

    return content


def call_gemini_text(
    system_prompt: str,
    user_prompt: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int | None = None,
    temperature: float | None = 0.0,
    response_format: dict[str, Any] | None = None,
    max_retries: int = 1,
) -> str:
    """Execute a text-generation request against Gemini's OpenAI-compatible chat completions API."""
    return _post_gemini_chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout=timeout,
        temperature=temperature,
        response_format=response_format,
        max_retries=max_retries,
    )


def _strip_json_fences(raw_text: str) -> str:
    clean = (raw_text or "").strip()
    m = _CODE_FENCE_RE.match(clean)
    if m:
        return m.group(1).strip()
    return clean


def call_gemini_json(
    system_prompt: str,
    user_prompt: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int | None = None,
    temperature: float | None = 0.0,
    required_keys: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Execute a structured JSON-output request against Gemini and validate the parsed object."""
    raw_content = call_gemini_text(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout=timeout,
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    cleaned = _strip_json_fences(raw_content)
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        raise GeminiCallError(
            "malformed_response", "LLM structured response was not valid JSON."
        ) from None

    if not isinstance(parsed, dict):
        raise GeminiCallError(
            "invalid_schema", "LLM structured response must be a JSON object."
        )

    if required_keys:
        missing = [k for k in required_keys if k not in parsed]
        if missing:
            raise GeminiCallError(
                "invalid_schema",
                f"LLM structured response missing required key(s): {', '.join(missing)}.",
            )

    return parsed


def call_gemini_vision_json(
    system_prompt: str,
    user_prompt: str,
    image_b64: str,
    mime_type: str = "image/png",
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int | None = None,
    temperature: float | None = 0.0,
    required_keys: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Execute a multimodal image+text JSON request against Gemini's OpenAI-compatible API."""
    if not image_b64:
        raise GeminiCallError("invalid_request", "Image payload is empty.")

    raw_content = _post_gemini_chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{image_b64}"},
                    },
                ],
            },
        ],
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout=timeout,
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    cleaned = _strip_json_fences(raw_content)
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        raise GeminiCallError(
            "malformed_response", "LLM structured vision response was not valid JSON."
        ) from None

    if not isinstance(parsed, dict):
        raise GeminiCallError(
            "invalid_schema", "LLM structured vision response must be a JSON object."
        )

    if required_keys:
        missing = [k for k in required_keys if k not in parsed]
        if missing:
            raise GeminiCallError(
                "invalid_schema",
                f"LLM structured vision response missing required key(s): {', '.join(missing)}.",
            )

    return parsed
