import base64
import io
import json

import requests
from PIL import Image, UnidentifiedImageError

from config import Config
from src.qa.gemini_client import (
    GeminiCallError,
    ProviderCallError,
    call_gemini_vision_json,
    is_gemini_configured,
    sanitize_gemini_error,
    sanitize_provider_error,
)
from src.qa.provider_router import (
    execute_vision_json_with_failover,
    is_any_provider_configured,
)

VISION_ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "image_summary": {"type": "string"},
        "regions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "summary": {"type": "string"},
                    "labels": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "summary", "labels"],
            },
        },
        "visible_text": {"type": "array", "items": {"type": "string"}},
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string"},
                    "details": {"type": "string"},
                    "region": {"type": "string"},
                    "order": {"type": "string"},
                },
                "required": ["id", "label", "details", "region", "order"],
            },
        },
        "connections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "label": {"type": "string"},
                    "direction": {"type": "string"},
                    "certainty": {
                        "type": "string",
                        "enum": ["explicit", "uncertain"],
                    },
                },
                "required": ["source", "target", "label", "direction", "certainty"],
            },
        },
        "flows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "region": {"type": "string"},
                    "steps": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["region", "steps"],
            },
        },
        "relationships": {"type": "array", "items": {"type": "string"}},
        "uncertainties": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "title",
        "image_summary",
        "regions",
        "visible_text",
        "nodes",
        "connections",
        "flows",
        "relationships",
        "uncertainties",
    ],
}

VISION_SYSTEM_PROMPT = (
    "You are a precise visual diagram analyzer. Inspect the uploaded image "
    "and extract ONLY what is visibly shown.\n"
    "Rules:\n"
    "1. Identify the title, distinct columns/regions, and every distinct box, "
    "component, agent, database, or step across ALL columns as its own entry "
    "in `nodes` with a unique short `id` (e.g., `rag_1`, `agentic_2`, `graph_3`), "
    "its visible `label`, `details`, `region`, and `order`.\n"
    "2. In `connections`, every `source` and `target` MUST be an exact `id` from "
    "`nodes`. Never reference an `id` that is not defined in `nodes`.\n"
    "3. Distinguish explicit arrows from uncertain proximity; mark unclear "
    "connections as certainty='uncertain' and list them in `uncertainties`.\n"
    "4. Trace `flows` strictly by following visible arrow directions (including "
    "branches such as Local search vs Global search), not just top-to-bottom layout.\n"
    "5. Do NOT invent missing steps, connections, or facts from external knowledge.\n"
    "6. Keep `visible_text` to key section headers only and each node `details` under "
    "12 words so the full JSON completes cleanly within the schema."
)


def _prepare_vision_image_bytes(file_bytes: bytes, max_dim: int = 1600) -> bytes:
    """Downscale oversized images in memory so vision token count stays within context."""
    with Image.open(io.BytesIO(file_bytes)) as img:
        if max(img.width, img.height) <= max_dim:
            return file_bytes
        resized = img.copy()
        if resized.mode not in ("RGB", "L"):
            resized = resized.convert("RGB")
        resized.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="PNG")
        return buf.getvalue()


def validate_visual_structure(parsed: dict) -> None:
    """Ensure extracted nodes and connections form a valid, non-dangling graph."""
    nodes = parsed.get("nodes") or []
    connections = parsed.get("connections") or []
    node_ids = {str(n.get("id") or "").strip() for n in nodes if str(n.get("id") or "").strip()}

    if connections and len(node_ids) < 2:
        raise ValueError(
            "Visual analysis produced connections without individual component nodes."
        )

    dangling = [
        (c.get("source"), c.get("target"))
        for c in connections
        if str(c.get("source") or "").strip() not in node_ids
        or str(c.get("target") or "").strip() not in node_ids
    ]
    if dangling:
        raise ValueError(
            f"Visual analysis connections reference undeclared node IDs: {dangling[:5]}"
        )


def visual_analysis_to_text(analysis: dict) -> str:
    """Deterministically convert structured vision JSON into searchable directional prose."""
    sections: list[str] = []

    title = (analysis.get("title") or "").strip()
    summary = (analysis.get("image_summary") or "").strip()
    if title:
        sections.append(f"Diagram Title: {title}")
    if summary:
        sections.append(f"Diagram Purpose: {summary}")

    regions = analysis.get("regions") or []
    if regions:
        reg_lines = ["Visual Regions and Columns:"]
        for reg in regions:
            name = (reg.get("name") or "").strip()
            r_sum = (reg.get("summary") or "").strip()
            labels = [str(x).strip() for x in (reg.get("labels") or []) if str(x).strip()]
            line = f"- {name}: {r_sum}" if name else f"- {r_sum}"
            if labels:
                line += f" (Labels: {', '.join(labels)})"
            reg_lines.append(line)
        sections.append("\n".join(reg_lines))

    nodes = analysis.get("nodes") or []
    node_label_map: dict[str, str] = {}
    if nodes:
        node_lines = ["Components and Nodes:"]
        for n in nodes:
            nid = str(n.get("id") or "").strip()
            label = str(n.get("label") or nid).strip()
            details = str(n.get("details") or "").strip()
            region = str(n.get("region") or "").strip()
            if nid:
                node_label_map[nid] = label
            desc = f"- {label}"
            if region:
                desc += f" [{region}]"
            if details:
                desc += f": {details}"
            node_lines.append(desc)
        sections.append("\n".join(node_lines))

    connections = analysis.get("connections") or []
    if connections:
        conn_lines = ["Directional Connections:"]
        for conn in connections:
            src_id = str(conn.get("source") or "").strip()
            tgt_id = str(conn.get("target") or "").strip()
            src = node_label_map.get(src_id, src_id)
            tgt = node_label_map.get(tgt_id, tgt_id)
            lbl = str(conn.get("label") or "").strip()
            certainty = str(conn.get("certainty") or "explicit").strip()
            if src and tgt:
                phrase = f"- {src} leads to {tgt}"
                if lbl:
                    phrase += f" ({lbl})"
                if certainty == "uncertain":
                    phrase += " [uncertain connection]"
                conn_lines.append(phrase + ".")
        sections.append("\n".join(conn_lines))

    flows = analysis.get("flows") or []
    if flows:
        flow_lines = ["Processing Workflows:"]
        for flow in flows:
            region = str(flow.get("region") or "Workflow").strip()
            steps = [str(s).strip() for s in (flow.get("steps") or []) if str(s).strip()]
            if steps:
                flow_lines.append(f"- {region}: " + " -> ".join(steps))
        sections.append("\n".join(flow_lines))

    relationships = [
        str(r).strip() for r in (analysis.get("relationships") or []) if str(r).strip()
    ]
    if relationships:
        sections.append(
            "Key Relationships:\n" + "\n".join(f"- {r}" for r in relationships)
        )

    uncertainties = [
        str(u).strip() for u in (analysis.get("uncertainties") or []) if str(u).strip()
    ]
    if uncertainties:
        sections.append(
            "Uncertain or Ambiguous Elements:\n"
            + "\n".join(f"- {u}" for u in uncertainties)
        )

    return "\n\n".join(s for s in sections if s).strip()


def _prepare_gemini_vision_payload(
    file_bytes: bytes,
    max_dim: int = 1600,
    max_bytes: int | None = None,
) -> tuple[bytes, str]:
    """Validate image bytes/format/size and downscale oversized images for Gemini Vision."""
    limit = int(max_bytes if max_bytes is not None else Config.MAX_FILE_SIZE_MB * 1024 * 1024)
    if not file_bytes:
        raise ValueError("Image payload is empty.")
    if len(file_bytes) > limit:
        raise ValueError(f"Image exceeds maximum allowed size of {Config.MAX_FILE_SIZE_MB} MB.")

    with Image.open(io.BytesIO(file_bytes)) as img:
        img.load()
        fmt = (img.format or "").upper()
        if fmt not in ("PNG", "JPEG"):
            raise ValueError(f"Unsupported image format '{fmt or 'unknown'}' for Gemini Vision.")
        mime_type = "image/png" if fmt == "PNG" else "image/jpeg"
        if max(img.width, img.height) <= max_dim:
            return file_bytes, mime_type

        resized = img.copy()
        if fmt == "JPEG" and resized.mode not in ("RGB", "L"):
            resized = resized.convert("RGB")
        elif fmt == "PNG" and resized.mode not in ("RGB", "RGBA", "L"):
            resized = resized.convert("RGB")
        resized.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format=fmt)
        return buf.getvalue(), mime_type


def call_gemini_vision(
    file_bytes: bytes,
    model: str | None = None,
    timeout: int | None = None,
) -> dict:
    """Send a validated base64-encoded PNG/JPEG image to Gemini Vision for structured analysis."""
    prepared_bytes, mime_type = _prepare_gemini_vision_payload(file_bytes)
    b64_image = base64.b64encode(prepared_bytes).decode("ascii")
    resolved_model = (Config.GEMINI_MODEL if model is None else model).strip() or "gemini-3.6-flash"
    parsed = call_gemini_vision_json(
        system_prompt=VISION_SYSTEM_PROMPT,
        user_prompt=(
            "Analyze this diagram or image thoroughly. Capture all columns/regions, "
            "nodes, directional connections, and step-by-step workflows visible. "
            "Do not invent text that is not visibly present. "
            "Return strict JSON with these exact top-level keys: "
            "title (string), image_summary (string), regions (array of {name, summary, labels}), "
            "visible_text (array of strings), nodes (array of {id, label, details, region, order}), "
            "connections (array of {source, target, label, direction, certainty}), "
            "flows (array of {region, steps}), relationships (array of strings), "
            "uncertainties (array of strings)."
        ),
        image_b64=b64_image,
        mime_type=mime_type,
        model=resolved_model,
        timeout=timeout,
        temperature=0.0,
        required_keys=VISION_ANALYSIS_SCHEMA["required"],
    )
    validate_visual_structure(parsed)
    return parsed


def analyze_image_visuals_gemini(
    file_name: str,
    file_bytes: bytes,
    model: str | None = None,
    timeout: int | None = None,
) -> dict:
    """Analyze an uploaded PNG/JPG image using Gemini Vision and build searchable text."""
    resolved_model = (Config.GEMINI_MODEL if model is None else model).strip() or "gemini-3.6-flash"

    def _fail(message: str, warnings: list[str] | None = None, error_category: str | None = None) -> dict:
        safe_msg = sanitize_gemini_error(message, Config.GEMINI_API_KEY)
        return {
            "success": False,
            "image_name": file_name,
            "image_summary": "",
            "title": "",
            "regions": [],
            "visible_text": [],
            "nodes": [],
            "connections": [],
            "flows": [],
            "relationships": [],
            "uncertainties": [],
            "searchable_text": "",
            "model": resolved_model,
            "provider": "gemini",
            "error_category": error_category,
            "warnings": warnings or [],
            "error": safe_msg,
        }

    if not file_bytes:
        return _fail(f"Image '{file_name}' is empty.", error_category="invalid_request")

    max_bytes = Config.MAX_FILE_SIZE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        return _fail(
            f"Image '{file_name}' exceeds maximum allowed size of {Config.MAX_FILE_SIZE_MB} MB.",
            error_category="oversized_image",
        )

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.load()
            fmt = (img.format or "").upper()
            if fmt not in ("PNG", "JPEG"):
                return _fail(
                    f"Unsupported image format '{fmt or 'unknown'}' for '{file_name}'.",
                    error_category="unsupported_format",
                )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return _fail(f"Failed to read image '{file_name}': {exc}", error_category="invalid_image")

    if not is_gemini_configured(model=resolved_model):
        msg = "Gemini Vision unavailable: GEMINI_API_KEY is not configured."
        return _fail(msg, warnings=[msg], error_category="missing_credentials")

    try:
        parsed = call_gemini_vision(
            file_bytes=file_bytes,
            model=resolved_model,
            timeout=timeout,
        )
    except GeminiCallError as exc:
        return _fail(
            f"Gemini visual analysis failed for '{file_name}': {exc}",
            warnings=[str(exc)],
            error_category=exc.category,
        )
    except Exception as exc:
        return _fail(
            f"Gemini visual analysis failed for '{file_name}': {exc}",
            error_category="vision_error",
        )

    searchable_text = visual_analysis_to_text(parsed)
    if not searchable_text:
        return _fail(
            f"Visual analysis produced no searchable description for '{file_name}'.",
            error_category="empty_description",
        )

    return {
        "success": True,
        "image_name": file_name,
        "image_summary": parsed.get("image_summary", ""),
        "title": parsed.get("title", ""),
        "regions": parsed.get("regions", []),
        "visible_text": parsed.get("visible_text", []),
        "nodes": parsed.get("nodes", []),
        "connections": parsed.get("connections", []),
        "flows": parsed.get("flows", []),
        "relationships": parsed.get("relationships", []),
        "uncertainties": parsed.get("uncertainties", []),
        "searchable_text": searchable_text,
        "model": resolved_model,
        "provider": "gemini",
        "warnings": [],
        "error": None,
    }


def analyze_image_visuals_routed(
    file_name: str,
    file_bytes: bytes,
    timeout: int | None = None,
) -> dict:
    """Analyze a PNG/JPG image using Gemini Vision primary with automatic Groq Vision failover."""

    def _fail(
        message: str,
        warnings: list[str] | None = None,
        error_category: str | None = None,
        provider: str = "none",
        model: str = "",
        fallback_triggered: bool = False,
    ) -> dict:
        safe_msg = sanitize_provider_error(message, Config.GEMINI_API_KEY, Config.GROQ_API_KEY)
        return {
            "success": False,
            "image_name": file_name,
            "image_summary": "",
            "title": "",
            "regions": [],
            "visible_text": [],
            "nodes": [],
            "connections": [],
            "flows": [],
            "relationships": [],
            "uncertainties": [],
            "searchable_text": "",
            "model": model,
            "provider": provider,
            "fallback_triggered": fallback_triggered,
            "error_category": error_category,
            "warnings": warnings or [],
            "error": safe_msg,
        }

    if not file_bytes:
        return _fail(f"Image '{file_name}' is empty.", error_category="invalid_request")

    max_bytes = Config.MAX_FILE_SIZE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        return _fail(
            f"Image '{file_name}' exceeds maximum allowed size of {Config.MAX_FILE_SIZE_MB} MB.",
            error_category="oversized_image",
        )

    try:
        prepared_bytes, mime_type = _prepare_gemini_vision_payload(file_bytes)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        err_str = str(exc)
        cat = "unsupported_format" if "Unsupported image format" in err_str else "invalid_image"
        return _fail(f"Failed to read image '{file_name}': {err_str}", error_category=cat)

    if not is_any_provider_configured(vision=True):
        msg = "Visual understanding unavailable: no Gemini or Groq vision provider is configured."
        return _fail(msg, warnings=[msg], error_category="missing_credentials")

    b64_image = base64.b64encode(prepared_bytes).decode("ascii")
    try:
        routed = execute_vision_json_with_failover(
            system_prompt=VISION_SYSTEM_PROMPT,
            user_prompt=(
                "Analyze this diagram or image thoroughly. Capture all columns/regions, "
                "nodes, directional connections, and step-by-step workflows visible. "
                "Do not invent text that is not visibly present. "
                "Return strict JSON with these exact top-level keys: "
                "title (string), image_summary (string), regions (array of {name, summary, labels}), "
                "visible_text (array of strings), nodes (array of {id, label, details, region, order}), "
                "connections (array of {source, target, label, direction, certainty}), "
                "flows (array of {region, steps}), relationships (array of strings), "
                "uncertainties (array of strings)."
            ),
            image_b64=b64_image,
            mime_type=mime_type,
            timeout=timeout,
            temperature=0.0,
            required_keys=VISION_ANALYSIS_SCHEMA["required"],
            validator=validate_visual_structure,
        )
    except ProviderCallError as exc:
        return _fail(
            f"Visual analysis failed for '{file_name}': {exc}",
            warnings=[str(exc)],
            error_category=exc.category,
        )
    except Exception as exc:
        return _fail(
            f"Visual analysis failed for '{file_name}': {exc}",
            error_category="vision_error",
        )

    parsed = routed["data"]
    searchable_text = visual_analysis_to_text(parsed)
    if not searchable_text:
        return _fail(
            f"Visual analysis produced no searchable description for '{file_name}'.",
            error_category="empty_description",
            provider=routed["provider"],
            model=routed["model"],
            fallback_triggered=routed["fallback_triggered"],
        )

    return {
        "success": True,
        "image_name": file_name,
        "image_summary": parsed.get("image_summary", ""),
        "title": parsed.get("title", ""),
        "regions": parsed.get("regions", []),
        "visible_text": parsed.get("visible_text", []),
        "nodes": parsed.get("nodes", []),
        "connections": parsed.get("connections", []),
        "flows": parsed.get("flows", []),
        "relationships": parsed.get("relationships", []),
        "uncertainties": parsed.get("uncertainties", []),
        "searchable_text": searchable_text,
        "model": routed["model"],
        "provider": routed["provider"],
        "fallback_triggered": routed["fallback_triggered"],
        "primary_error_category": routed["primary_error_category"],
        "warnings": [],
        "error": None,
    }
