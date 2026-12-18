import json
from typing import Any

import requests

from config import Config
from src.qa.gemini_client import (
    ProviderCallError,
    _strip_json_fences,
    classify_http_error,
    sanitize_provider_error,
)

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_TEXT_MODEL = "openai/gpt-oss-20b"
DEFAULT_GROQ_VISION_MODEL = "qwen/qwen3.8-27b"


def resolve_groq_settings(
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int | None = None,
    *,
    vision: bool = False,
) -> tuple[str, str, str, int]:
    resolved_key = (Config.GROQ_API_KEY if api_key is None else api_key).strip()
    default_model = (
        (Config.GROQ_VISION_MODEL or DEFAULT_GROQ_VISION_MODEL)
        if vision
        else (Config.GROQ_TEXT_MODEL or DEFAULT_GROQ_TEXT_MODEL)
    )
    resolved_model = (default_model if model is None else model).strip()
    resolved_url = (
        (Config.GROQ_BASE_URL if base_url is None else base_url).strip().rstrip("/")
        or DEFAULT_GROQ_BASE_URL
    )
    resolved_timeout = max(
        1,
        int(Config.LLM_TIMEOUT_SECONDS if timeout is None else timeout),
    )
    return resolved_key, resolved_model, resolved_url, resolved_timeout


def is_groq_configured(
    api_key: str | None = None,
    model: str | None = None,
    *,
    vision: bool = False,
) -> bool:
    """Return True when Groq credentials and target model are configured."""
    resolved_key, resolved_model, _, _ = resolve_groq_settings(
        api_key=api_key,
        model=model,
        vision=vision,
    )
    return bool(resolved_key and resolved_model)


def _post_groq_chat(
    messages: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int | None = None,
    temperature: float | None = 0.0,
    response_format: dict[str, Any] | None = None,
    vision: bool = False,
) -> str:
    resolved_key, resolved_model, resolved_url, resolved_timeout = resolve_groq_settings(
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout=timeout,
        vision=vision,
    )
    if not resolved_key:
        raise ProviderCallError("missing_credentials", "GROQ_API_KEY is not configured.")
    if not resolved_model:
        raise ProviderCallError("missing_configuration", "Groq model is not configured.")

    url = f"{resolved_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {resolved_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": resolved_model,
        "messages": messages,
    }
    if temperature is not None:
        payload["temperature"] = float(temperature)
    if response_format is not None:
        payload["response_format"] = response_format

    try:
        response = requests.post(url, json=payload, headers=headers, timeout=resolved_timeout)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        raise ProviderCallError(
            "timeout", f"Groq provider request timed out after {resolved_timeout}s."
        ) from None
    except requests.exceptions.HTTPError as exc:
        code = exc.response.status_code if exc.response is not None else 0
        cat, msg = classify_http_error(code)
        raise ProviderCallError(cat, msg.replace("LLM provider", "Groq provider")) from None
    except requests.exceptions.RequestException:
        raise ProviderCallError("connection_error", "Groq provider connection failed.") from None
    except Exception as exc:
        raise ProviderCallError("provider_error", sanitize_provider_error(str(exc), resolved_key)) from None

    try:
        data = response.json()
    except ValueError:
        raise ProviderCallError("malformed_response", "Groq response was not valid JSON.") from None

    if not isinstance(data, dict):
        raise ProviderCallError("malformed_response", "Groq response payload had an unexpected structure.")

    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ProviderCallError("malformed_response", "Groq response contained no choices.")

    message = choices[0].get("message") or {}
    content = (message.get("content") or "").strip()
    if not content:
        raise ProviderCallError("malformed_response", "Groq response content was empty.")

    return content


def call_groq_text(
    system_prompt: str,
    user_prompt: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int | None = None,
    temperature: float | None = 0.0,
    response_format: dict[str, Any] | None = None,
) -> str:
    """Execute a text-generation request against Groq's OpenAI-compatible API."""
    return _post_groq_chat(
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
        vision=False,
    )


def _parse_json_object(raw_content: str, required_keys: tuple[str, ...] | list[str] | None = None) -> dict[str, Any]:
    cleaned = _strip_json_fences(raw_content)
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        raise ProviderCallError(
            "malformed_response", "Groq structured response was not valid JSON."
        ) from None

    if not isinstance(parsed, dict):
        raise ProviderCallError(
            "invalid_schema", "Groq structured response must be a JSON object."
        )

    if required_keys:
        missing = [k for k in required_keys if k not in parsed]
        if missing:
            raise ProviderCallError(
                "invalid_schema",
                f"Groq structured response missing required key(s): {', '.join(missing)}.",
            )
    return parsed


def call_groq_json(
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
    """Execute a structured JSON request against Groq and validate the parsed object."""
    raw_content = call_groq_text(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout=timeout,
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    return _parse_json_object(raw_content, required_keys=required_keys)


def call_groq_vision_json(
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
    """Execute a multimodal image+text JSON request against Groq Vision."""
    if not image_b64:
        raise ProviderCallError("invalid_request", "Image payload is empty.")

    raw_content = _post_groq_chat(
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
        vision=True,
    )
    return _parse_json_object(raw_content, required_keys=required_keys)
