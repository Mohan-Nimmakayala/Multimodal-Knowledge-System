import base64
import io
import json

import requests
from PIL import Image, UnidentifiedImageError

from config import Config
from src.qa.ollama_client import check_ollama_health, is_local_ollama_url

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


def call_ollama_vision(
    file_bytes: bytes,
    model: str = Config.OLLAMA_MODEL,
    base_url: str = Config.OLLAMA_BASE_URL,
    temperature: float = Config.OLLAMA_TEMPERATURE,
    timeout: int = Config.OLLAMA_VISION_TIMEOUT_SECONDS,
    allow_remote: bool = Config.OLLAMA_ALLOW_REMOTE,
) -> dict:
    """Send a base64-encoded image to local Ollama /api/chat for structured diagram analysis."""
    clean_url = (base_url or "").strip().rstrip("/")
    if not is_local_ollama_url(clean_url) and not allow_remote:
        raise ValueError(
            f"Refusing to send image to non-local Ollama URL '{clean_url}'."
        )

    prepared_bytes = _prepare_vision_image_bytes(file_bytes)
    b64_image = base64.b64encode(prepared_bytes).decode("ascii")
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "format": VISION_ANALYSIS_SCHEMA,
        "options": {
            "temperature": float(temperature),
            "num_ctx": 16384,
            "num_predict": 8192,
        },
        "messages": [
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Analyze this diagram or image thoroughly. Capture all columns/regions, "
                    "nodes, directional connections, and step-by-step workflows visible."
                ),
                "images": [b64_image],
            },
        ],
    }

    resp = requests.post(f"{clean_url}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    raw_content = ((data.get("message") or {}).get("content") or "").strip()
    if not raw_content:
        raise ValueError("Ollama vision response content was empty.")

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Ollama vision returned malformed JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Ollama vision output must be a JSON object.")

    for key in VISION_ANALYSIS_SCHEMA["required"]:
        if key not in parsed:
            raise ValueError(f"Ollama vision output missing required field '{key}'.")

    validate_visual_structure(parsed)
    return parsed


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


def analyze_image_visuals(
    file_name: str,
    file_bytes: bytes,
    model: str | None = None,
    base_url: str | None = None,
) -> dict:
    """Analyze an uploaded PNG/JPG diagram using local Ollama vision and build searchable text."""
    resolved_model = (Config.OLLAMA_MODEL if model is None else model).strip()
    resolved_url = (Config.OLLAMA_BASE_URL if base_url is None else base_url).strip()

    def _fail(message: str, warnings: list[str] | None = None) -> dict:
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
            "warnings": warnings or [],
            "error": message,
        }

    if not file_bytes:
        return _fail(f"Image '{file_name}' is empty.")

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return _fail(f"Failed to read image '{file_name}': {exc}")

    health = check_ollama_health(base_url=resolved_url, model_name=resolved_model)
    if health["status"] != "ready":
        return _fail(
            f"Visual understanding unavailable: {health['message']}",
            warnings=[health["message"]],
        )

    try:
        parsed = call_ollama_vision(
            file_bytes=file_bytes,
            model=resolved_model,
            base_url=resolved_url,
        )
    except Exception as exc:
        return _fail(f"Ollama visual analysis failed for '{file_name}': {exc}")

    searchable_text = visual_analysis_to_text(parsed)
    if not searchable_text:
        return _fail(
            f"Visual analysis produced no searchable description for '{file_name}'."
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
        "warnings": [],
        "error": None,
    }
