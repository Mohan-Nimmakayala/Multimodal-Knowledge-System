from typing import Any, Callable

from config import Config
from src.qa.gemini_client import (
    DEFAULT_GEMINI_MODEL,
    ProviderCallError,
    call_gemini_json,
    call_gemini_text,
    call_gemini_vision_json,
    is_gemini_configured,
    sanitize_provider_error,
)
from src.qa.groq_client import (
    DEFAULT_GROQ_TEXT_MODEL,
    DEFAULT_GROQ_VISION_MODEL,
    call_groq_json,
    call_groq_text,
    call_groq_vision_json,
    is_groq_configured,
)

SUPPORTED_PROVIDERS = ("gemini", "groq")

ELIGIBLE_FAILOVER_CATEGORIES = frozenset(
    {
        "missing_credentials",
        "missing_configuration",
        "auth_error",
        "permission_denied",
        "not_found",
        "rate_limit_or_quota",
        "server_error",
        "timeout",
        "connection_error",
        "provider_error",
        "malformed_response",
        "invalid_schema",
    }
)

NON_FAILOVER_CATEGORIES = frozenset(
    {
        "invalid_request",
        "invalid_image",
        "unsupported_format",
        "oversized_image",
    }
)


def _resolve_routing_order() -> tuple[str, str | None, bool]:
    primary = (Config.LLM_PRIMARY_PROVIDER or "gemini").strip().lower()
    if primary not in SUPPORTED_PROVIDERS:
        primary = "gemini"
    failover_enabled = bool(Config.LLM_FAILOVER_ENABLED)
    fallback = (Config.LLM_FALLBACK_PROVIDER or "groq").strip().lower()
    if not failover_enabled or fallback not in SUPPORTED_PROVIDERS or fallback == primary:
        return primary, None, False
    return primary, fallback, True


def _is_provider_ready(provider: str, *, vision: bool = False) -> bool:
    if provider == "gemini":
        return is_gemini_configured()
    if provider == "groq":
        return is_groq_configured(vision=vision)
    return False


def _provider_model_name(provider: str, *, vision: bool = False) -> str:
    if provider == "gemini":
        return (Config.GEMINI_MODEL or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    if vision:
        return (Config.GROQ_VISION_MODEL or DEFAULT_GROQ_VISION_MODEL).strip() or DEFAULT_GROQ_VISION_MODEL
    return (Config.GROQ_TEXT_MODEL or DEFAULT_GROQ_TEXT_MODEL).strip() or DEFAULT_GROQ_TEXT_MODEL


def get_provider_status() -> dict[str, Any]:
    """Return safe, non-sensitive provider configuration readiness."""
    primary, fallback, failover_enabled = _resolve_routing_order()
    gemini_ok = is_gemini_configured()
    groq_ok = is_groq_configured(vision=False)
    primary_ok = _is_provider_ready(primary, vision=False)
    fallback_ok = bool(fallback and _is_provider_ready(fallback, vision=False))
    return {
        "gemini_configured": bool(gemini_ok),
        "groq_configured": bool(groq_ok),
        "primary_provider": primary,
        "fallback_provider": fallback or (Config.LLM_FALLBACK_PROVIDER or "groq").strip().lower(),
        "failover_enabled": failover_enabled,
        "usable_provider_available": bool(primary_ok or fallback_ok),
    }


def is_any_provider_configured(*, vision: bool = False) -> bool:
    """Return True when the configured primary or enabled fallback provider is ready."""
    primary, fallback, failover_enabled = _resolve_routing_order()
    if _is_provider_ready(primary, vision=vision):
        return True
    if failover_enabled and fallback and _is_provider_ready(fallback, vision=vision):
        return True
    return False


def _is_failover_eligible(category: str) -> bool:
    if category in NON_FAILOVER_CATEGORIES:
        return False
    return category in ELIGIBLE_FAILOVER_CATEGORIES


def _execute_with_failover(
    *,
    vision: bool,
    runner: Callable[[str], Any],
    validator: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """Execute a single primary attempt and at most one eligible fallback attempt."""
    primary, fallback, failover_enabled = _resolve_routing_order()
    primary_model = _provider_model_name(primary, vision=vision)
    primary_err_cat: str | None = None
    primary_err_msg: str | None = None

    if not _is_provider_ready(primary, vision=vision):
        primary_err_cat = "missing_credentials"
        primary_err_msg = f"{primary.title()} credentials or model are not configured."
    else:
        try:
            result = runner(primary)
            if validator is not None:
                validator(result)
            return {
                "result": result,
                "provider": primary,
                "model": primary_model,
                "fallback_triggered": False,
                "primary_provider": primary,
                "primary_error_category": None,
            }
        except ProviderCallError as exc:
            primary_err_cat = exc.category
            primary_err_msg = str(exc)
        except ValueError as exc:
            primary_err_cat = "invalid_schema"
            primary_err_msg = sanitize_provider_error(
                str(exc), Config.GEMINI_API_KEY, Config.GROQ_API_KEY
            )
        except Exception as exc:
            primary_err_cat = "provider_error"
            primary_err_msg = sanitize_provider_error(
                str(exc), Config.GEMINI_API_KEY, Config.GROQ_API_KEY
            )

    if (
        not failover_enabled
        or not fallback
        or not _is_failover_eligible(primary_err_cat or "provider_error")
        or not _is_provider_ready(fallback, vision=vision)
    ):
        raise ProviderCallError(
            primary_err_cat or "provider_error",
            sanitize_provider_error(
                primary_err_msg or f"{primary.title()} provider failed.",
                Config.GEMINI_API_KEY,
                Config.GROQ_API_KEY,
            ),
        )

    fallback_model = _provider_model_name(fallback, vision=vision)
    try:
        fb_result = runner(fallback)
        if validator is not None:
            validator(fb_result)
        return {
            "result": fb_result,
            "provider": fallback,
            "model": fallback_model,
            "fallback_triggered": True,
            "primary_provider": primary,
            "primary_error_category": primary_err_cat,
        }
    except ProviderCallError as exc:
        combined = sanitize_provider_error(
            f"Primary ({primary}: {primary_err_cat}) and fallback ({fallback}: {exc.category}) failed. {exc}",
            Config.GEMINI_API_KEY,
            Config.GROQ_API_KEY,
        )
        raise ProviderCallError(exc.category, combined) from None
    except ValueError as exc:
        combined = sanitize_provider_error(
            f"Primary ({primary}: {primary_err_cat}) and fallback ({fallback}: invalid_schema) failed. {exc}",
            Config.GEMINI_API_KEY,
            Config.GROQ_API_KEY,
        )
        raise ProviderCallError("invalid_schema", combined) from None
    except Exception as exc:
        combined = sanitize_provider_error(
            f"Primary ({primary}: {primary_err_cat}) and fallback ({fallback}: provider_error) failed. {exc}",
            Config.GEMINI_API_KEY,
            Config.GROQ_API_KEY,
        )
        raise ProviderCallError("provider_error", combined) from None


def execute_text_with_failover(
    system_prompt: str,
    user_prompt: str,
    *,
    timeout: int | None = None,
    temperature: float | None = 0.0,
) -> dict[str, Any]:
    """Execute text generation through the configured primary->fallback provider chain."""

    def _run(provider: str) -> str:
        if provider == "gemini":
            return call_gemini_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                timeout=timeout,
                temperature=temperature,
            )
        return call_groq_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout=timeout,
            temperature=temperature,
        )

    out = _execute_with_failover(vision=False, runner=_run)
    return {
        "content": out["result"],
        "provider": out["provider"],
        "model": out["model"],
        "fallback_triggered": out["fallback_triggered"],
        "primary_provider": out["primary_provider"],
        "primary_error_category": out["primary_error_category"],
    }


def execute_json_with_failover(
    system_prompt: str,
    user_prompt: str,
    *,
    timeout: int | None = None,
    temperature: float | None = 0.0,
    required_keys: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Execute structured JSON generation through the configured primary->fallback provider chain."""

    def _run(provider: str) -> dict[str, Any]:
        if provider == "gemini":
            return call_gemini_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                timeout=timeout,
                temperature=temperature,
                required_keys=required_keys,
            )
        return call_groq_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout=timeout,
            temperature=temperature,
            required_keys=required_keys,
        )

    out = _execute_with_failover(vision=False, runner=_run)
    return {
        "data": out["result"],
        "provider": out["provider"],
        "model": out["model"],
        "fallback_triggered": out["fallback_triggered"],
        "primary_provider": out["primary_provider"],
        "primary_error_category": out["primary_error_category"],
    }


def execute_vision_json_with_failover(
    system_prompt: str,
    user_prompt: str,
    image_b64: str,
    mime_type: str = "image/png",
    *,
    timeout: int | None = None,
    temperature: float | None = 0.0,
    required_keys: tuple[str, ...] | list[str] | None = None,
    validator: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute multimodal vision JSON generation through the configured primary->fallback chain."""

    def _run(provider: str) -> dict[str, Any]:
        if provider == "gemini":
            return call_gemini_vision_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                image_b64=image_b64,
                mime_type=mime_type,
                timeout=timeout,
                temperature=temperature,
                required_keys=required_keys,
            )
        return call_groq_vision_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_b64=image_b64,
            mime_type=mime_type,
            timeout=timeout,
            temperature=temperature,
            required_keys=required_keys,
        )

    out = _execute_with_failover(vision=True, runner=_run, validator=validator)
    return {
        "data": out["result"],
        "provider": out["provider"],
        "model": out["model"],
        "fallback_triggered": out["fallback_triggered"],
        "primary_provider": out["primary_provider"],
        "primary_error_category": out["primary_error_category"],
    }
