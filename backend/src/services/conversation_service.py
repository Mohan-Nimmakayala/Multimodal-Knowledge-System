import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import Config

ALLOWED_ANSWER_STYLES = ("balanced", "concise", "detailed", "structured")
_DIR_LOCKS_GUARD = threading.Lock()
_DIR_LOCKS: dict[str, threading.RLock] = {}


@contextmanager
def _conversation_dir_lock(conversations_dir: Path, timeout_seconds: float = 5.0):
    resolved = str(conversations_dir.resolve())
    with _DIR_LOCKS_GUARD:
        tlock = _DIR_LOCKS.setdefault(resolved, threading.RLock())
    conversations_dir.mkdir(parents=True, exist_ok=True)
    lock_file = conversations_dir / ".conversations.lock"
    with tlock:
        deadline = time.monotonic() + timeout_seconds
        acquired = False
        while time.monotonic() < deadline:
            try:
                fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.close(fd)
                acquired = True
                break
            except FileExistsError:
                try:
                    if lock_file.exists() and (time.time() - lock_file.stat().st_mtime) > 15.0:
                        lock_file.unlink(missing_ok=True)
                except OSError:
                    pass
                time.sleep(0.01)
            except OSError:
                break
        try:
            yield
        finally:
            if acquired:
                try:
                    lock_file.unlink(missing_ok=True)
                except OSError:
                    pass


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_conv_path(conversations_dir: Path, conversation_id: str) -> Path:
    resolved_dir = conversations_dir.resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    clean_id = Path(conversation_id).name
    target = (resolved_dir / f"{clean_id}.json").resolve()
    if not target.is_relative_to(resolved_dir):
        raise ValueError("Unsafe conversation path.")
    return target


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _load_index(conversations_dir: Path) -> dict:
    idx_path = conversations_dir / "index.json"
    if not idx_path.is_file():
        return {"conversations": {}}
    try:
        raw = json.loads(idx_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("conversations"), dict):
            return raw
    except Exception:
        pass
    return {"conversations": {}}


def _save_index(conversations_dir: Path, idx_data: dict) -> None:
    _write_json_atomic(conversations_dir / "index.json", idx_data)


def _derive_title(first_question: str, max_len: int = 56) -> str:
    clean = " ".join((first_question or "").split()).strip()
    if not clean:
        return "New Conversation"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


def _snapshot_citations(citations: list[dict] | None) -> list[dict]:
    """Create a self-contained citation snapshot without duplicating large document bodies."""
    snaps: list[dict] = []
    for c in citations or []:
        if not isinstance(c, dict):
            continue
        snap: dict[str, Any] = {
            "citation_id": c.get("citation_id", ""),
            "file_id": c.get("file_id", ""),
            "version_id": c.get("version_id", ""),
            "file_name": c.get("file_name", "Unknown source"),
            "file_type": c.get("file_type", ""),
            "label": c.get("label", ""),
            "chunk_ids": list(c.get("chunk_ids") or []),
            "passages": [
                {
                    "chunk_id": p.get("chunk_id", ""),
                    "content": (p.get("content") or "")[:600],
                    "source_type": p.get("source_type", ""),
                    "extraction_method": p.get("extraction_method", ""),
                }
                for p in (c.get("passages") or [])
            ],
        }
        for opt in (
            "page_number",
            "image_name",
            "section_path",
            "block_index",
            "table_index",
            "row_start",
            "row_end",
            "citation_location",
        ):
            if opt in c and c[opt] is not None:
                snap[opt] = c[opt]
        snaps.append(snap)
    return snaps


def create_conversation(
    workspace_id: str | None = None,
    metadata_filters: dict | None = None,
    answer_style: str = "balanced",
    title: str = "New Conversation",
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> dict:
    """Create and persist a new conversation bound to its canonical scope."""
    conv_id = f"conv_{uuid.uuid4().hex[:12]}"
    now = _now_iso()
    norm_style = answer_style.lower() if answer_style and answer_style.lower() in ALLOWED_ANSWER_STYLES else "balanced"
    ws_id = workspace_id.strip() if isinstance(workspace_id, str) and workspace_id.strip() else None
    scope_type = "workspace" if ws_id else "conversation"
    scope_id = ws_id if ws_id else conv_id
    clean_title = " ".join((title or "").split()).strip() or "New Conversation"

    conv = {
        "conversation_id": conv_id,
        "title": clean_title,
        "created_at": now,
        "updated_at": now,
        "workspace_id": ws_id,
        "scope_type": scope_type,
        "scope_id": scope_id,
        "metadata_filters": dict(metadata_filters) if isinstance(metadata_filters, dict) else {},
        "answer_style": norm_style,
        "messages": [],
    }
    with _conversation_dir_lock(conversations_dir):
        _write_json_atomic(_safe_conv_path(conversations_dir, conv_id), conv)
        idx = _load_index(conversations_dir)
        idx["conversations"][conv_id] = {
            "conversation_id": conv_id,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
            "workspace_id": ws_id,
            "scope_type": scope_type,
            "scope_id": scope_id,
            "answer_style": norm_style,
            "message_count": 0,
        }
        _save_index(conversations_dir, idx)
    return conv


def list_conversations(
    workspace_id: str | None = None,
    scope: str = "all",
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> list[dict]:
    """List lightweight conversation metadata ordered by most recently updated."""
    idx = _load_index(conversations_dir)
    items = []
    for c in idx["conversations"].values():
        c_ws = c.get("workspace_id") or None
        if scope == "standalone":
            if c_ws is None:
                items.append(c)
        elif scope == "workspace":
            if workspace_id and c_ws == workspace_id:
                items.append(c)
        else:
            if workspace_id is None or c_ws == workspace_id:
                items.append(c)
    items.sort(key=lambda c: c.get("updated_at") or "", reverse=True)
    return items


def get_conversation(
    conversation_id: str,
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> dict | None:
    """Load a full conversation from disk; raise RuntimeError on corrupted JSON."""
    if not conversation_id:
        return None
    path = _safe_conv_path(conversations_dir, conversation_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Conversation '{conversation_id}' is corrupted: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        raise RuntimeError(f"Conversation '{conversation_id}' has an invalid schema.")
    return data


def set_conversation_workspace(
    conversation_id: str,
    target_workspace_id: str | None,
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> dict:
    """Move a conversation to a target workspace or detach it into standalone scope."""
    ws_id = (
        target_workspace_id.strip()
        if isinstance(target_workspace_id, str) and target_workspace_id.strip()
        else None
    )
    with _conversation_dir_lock(conversations_dir):
        try:
            conv = get_conversation(conversation_id, conversations_dir)
        except RuntimeError as exc:
            return {"success": False, "error": str(exc)}
        if not conv:
            return {"success": False, "error": f"Conversation '{conversation_id}' not found."}

        now = _now_iso()
        scope_type = "workspace" if ws_id else "conversation"
        scope_id = ws_id if ws_id else conversation_id
        conv["workspace_id"] = ws_id
        conv["scope_type"] = scope_type
        conv["scope_id"] = scope_id
        conv.pop("collection_id", None)
        conv["updated_at"] = now
        _write_json_atomic(_safe_conv_path(conversations_dir, conversation_id), conv)

        idx = _load_index(conversations_dir)
        if conversation_id in idx["conversations"]:
            idx["conversations"][conversation_id]["workspace_id"] = ws_id
            idx["conversations"][conversation_id]["scope_type"] = scope_type
            idx["conversations"][conversation_id]["scope_id"] = scope_id
            idx["conversations"][conversation_id].pop("collection_id", None)
            idx["conversations"][conversation_id]["updated_at"] = now
            _save_index(conversations_dir, idx)
        return {"success": True, "conversation": conv, "error": None}


def rename_conversation(
    conversation_id: str,
    new_title: str,
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> dict:
    """Rename a conversation without altering its ID, scope, or messages."""
    clean_title = " ".join((new_title or "").split()).strip()
    if not clean_title:
        return {"success": False, "error": "Conversation title cannot be empty."}
    with _conversation_dir_lock(conversations_dir):
        try:
            conv = get_conversation(conversation_id, conversations_dir)
        except RuntimeError as exc:
            return {"success": False, "error": str(exc)}
        if not conv:
            return {"success": False, "error": f"Conversation '{conversation_id}' not found."}

        now = _now_iso()
        conv["title"] = clean_title
        conv["updated_at"] = now
        _write_json_atomic(_safe_conv_path(conversations_dir, conversation_id), conv)

        idx = _load_index(conversations_dir)
        if conversation_id in idx["conversations"]:
            idx["conversations"][conversation_id]["title"] = clean_title
            idx["conversations"][conversation_id]["updated_at"] = now
            _save_index(conversations_dir, idx)
        return {"success": True, "conversation": conv, "error": None}


def update_conversation_settings(
    conversation_id: str,
    answer_style: str | None = None,
    metadata_filters: dict | None = None,
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> dict:
    """Update mutable conversation preferences (answer_style, metadata_filters)."""
    try:
        conv = get_conversation(conversation_id, conversations_dir)
    except RuntimeError as exc:
        return {"success": False, "error": str(exc)}
    if not conv:
        return {"success": False, "error": f"Conversation '{conversation_id}' not found."}

    if answer_style is not None and answer_style.lower() in ALLOWED_ANSWER_STYLES:
        conv["answer_style"] = answer_style.lower()
    if metadata_filters is not None:
        conv["metadata_filters"] = dict(metadata_filters)
    conv["updated_at"] = _now_iso()
    _write_json_atomic(_safe_conv_path(conversations_dir, conversation_id), conv)

    idx = _load_index(conversations_dir)
    if conversation_id in idx["conversations"]:
        idx["conversations"][conversation_id]["answer_style"] = conv["answer_style"]
        idx["conversations"][conversation_id]["updated_at"] = conv["updated_at"]
        _save_index(conversations_dir, idx)
    return {"success": True, "conversation": conv, "error": None}


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    message_id: str | None = None,
    original_question: str = "",
    contextualized_query: str = "",
    retrieval_scope: dict | None = None,
    citations: list[dict] | None = None,
    answer_mode: str = "",
    retrieval_status_label: str = "",
    graph_paths: list[dict] | None = None,
    graph_diagnostics: dict | None = None,
    agent_diagnostics: dict | None = None,
    language: str = "",
    status: str = "completed",
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> dict:
    """Append a user or assistant message atomically, deduplicating by message_id."""
    if role not in ("user", "assistant"):
        return {"success": False, "error": f"Invalid message role '{role}'."}
    with _conversation_dir_lock(conversations_dir):
        try:
            conv = get_conversation(conversation_id, conversations_dir)
        except RuntimeError as exc:
            return {"success": False, "error": str(exc)}
        if not conv:
            return {"success": False, "error": f"Conversation '{conversation_id}' not found."}

        mid = message_id or f"msg_{uuid.uuid4().hex[:12]}"
        if any(m.get("message_id") == mid for m in conv["messages"]):
            return {"success": True, "duplicate": True, "message_id": mid, "conversation": conv, "error": None}

        now = _now_iso()
        msg: dict[str, Any] = {
            "message_id": mid,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "created_at": now,
            "status": status,
        }
        if language:
            msg["language"] = language
        if role == "user":
            msg["original_question"] = original_question or content
            if contextualized_query:
                msg["contextualized_query"] = contextualized_query
            if conv["title"] == "New Conversation" and not conv["messages"]:
                conv["title"] = _derive_title(msg["original_question"])
        else:
            msg["citations"] = _snapshot_citations(citations)
            msg["answer_mode"] = answer_mode
            msg["retrieval_status_label"] = retrieval_status_label
            if contextualized_query:
                msg["contextualized_query"] = contextualized_query
            if retrieval_scope:
                msg["retrieval_scope"] = dict(retrieval_scope)
            if graph_paths:
                msg["graph_paths"] = list(graph_paths)
            if graph_diagnostics:
                msg["graph_diagnostics"] = dict(graph_diagnostics)
            if agent_diagnostics:
                msg["agent_diagnostics"] = {
                    "agent_run_id": agent_diagnostics.get("agent_run_id"),
                    "selected_strategy": agent_diagnostics.get("selected_strategy"),
                    "query_type": agent_diagnostics.get("query_type"),
                    "retrieval_rounds": agent_diagnostics.get("retrieval_rounds"),
                    "tool_calls_used": agent_diagnostics.get("tool_calls_used"),
                    "stop_reason": agent_diagnostics.get("stop_reason"),
                    "operations": [
                        {
                            "round": op.get("round"),
                            "tool": op.get("tool"),
                            "success": op.get("success"),
                            "candidates_returned": op.get("candidates_returned"),
                            "new_candidates": op.get("new_candidates"),
                        }
                        for op in (agent_diagnostics.get("operations") or [])
                    ],
                    "trace": list(agent_diagnostics.get("trace") or []),
                    "fallback_used": bool(agent_diagnostics.get("fallback_used")),
                    "total_latency_ms": agent_diagnostics.get("total_latency_ms"),
                }

        conv["messages"].append(msg)
        conv["updated_at"] = now
        _write_json_atomic(_safe_conv_path(conversations_dir, conversation_id), conv)

        idx = _load_index(conversations_dir)
        if conversation_id in idx["conversations"]:
            idx["conversations"][conversation_id]["title"] = conv["title"]
            idx["conversations"][conversation_id]["updated_at"] = now
            idx["conversations"][conversation_id]["message_count"] = len(conv["messages"])
            _save_index(conversations_dir, idx)

    return {"success": True, "duplicate": False, "message": msg, "conversation": conv, "error": None}


def get_conversation_messages(
    conversation_id: str,
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> list[dict]:
    """Return ordered messages for a conversation."""
    conv = get_conversation(conversation_id, conversations_dir)
    return list(conv.get("messages") or []) if conv else []


def clear_conversation_history(
    conversation_id: str,
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> dict:
    """Clear all messages from a conversation while preserving its ID, scope, and settings."""
    try:
        conv = get_conversation(conversation_id, conversations_dir)
    except RuntimeError as exc:
        return {"success": False, "error": str(exc)}
    if not conv:
        return {"success": False, "error": f"Conversation '{conversation_id}' not found."}

    now = _now_iso()
    conv["messages"] = []
    conv["updated_at"] = now
    _write_json_atomic(_safe_conv_path(conversations_dir, conversation_id), conv)

    idx = _load_index(conversations_dir)
    if conversation_id in idx["conversations"]:
        idx["conversations"][conversation_id]["message_count"] = 0
        idx["conversations"][conversation_id]["updated_at"] = now
        _save_index(conversations_dir, idx)
    return {"success": True, "conversation": conv, "error": None}


def delete_conversation(
    conversation_id: str,
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> dict:
    """Delete only the conversation record without touching documents, vectors, or workspaces."""
    if not conversation_id:
        return {"success": False, "error": "Missing conversation_id."}
    with _conversation_dir_lock(conversations_dir):
        path = _safe_conv_path(conversations_dir, conversation_id)
        existed = path.is_file()
        if existed:
            path.unlink()

        idx = _load_index(conversations_dir)
        if conversation_id in idx["conversations"]:
            del idx["conversations"][conversation_id]
            _save_index(conversations_dir, idx)
            existed = True

        if not existed:
            return {"success": False, "error": f"Conversation '{conversation_id}' not found."}
        return {"success": True, "conversation_id": conversation_id, "error": None}


def reconcile_conversation_index(
    conversations_dir: Path = Config.CONVERSATIONS_DIR,
) -> dict:
    with _conversation_dir_lock(conversations_dir):
        idx_path = conversations_dir / "index.json"
        idx_exists = idx_path.is_file()
        idx = _load_index(conversations_dir)
        entries = idx.get("conversations") if isinstance(idx.get("conversations"), dict) else {}

        valid_entries: dict[str, dict] = {}
        malformed_files: list[str] = []

        for p in sorted(conversations_dir.glob("*.json")):
            if p.name == "index.json":
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                malformed_files.append(p.name)
                continue
            if (
                not isinstance(raw, dict)
                or not isinstance(raw.get("conversation_id"), str)
                or not raw.get("conversation_id")
                or not isinstance(raw.get("messages"), list)
            ):
                malformed_files.append(p.name)
                continue

            cid = raw["conversation_id"]
            ws_id = raw.get("workspace_id") or None
            scope_type = "workspace" if ws_id else "conversation"
            scope_id = ws_id if ws_id else cid
            valid_entries[cid] = {
                "conversation_id": cid,
                "title": str(raw.get("title") or "New Conversation"),
                "created_at": str(raw.get("created_at") or ""),
                "updated_at": str(raw.get("updated_at") or ""),
                "workspace_id": ws_id,
                "scope_type": scope_type,
                "scope_id": scope_id,
                "answer_style": str(raw.get("answer_style") or "balanced"),
                "message_count": len(raw["messages"]),
            }

        added = 0
        updated = 0
        removed_stale = 0
        new_map: dict[str, dict] = {}

        for cid, expected in valid_entries.items():
            old = entries.get(cid)
            if old is None:
                added += 1
            elif old != expected:
                updated += 1
            new_map[cid] = expected

        for cid in entries:
            if cid not in valid_entries:
                removed_stale += 1

        changed = (not idx_exists) or added > 0 or updated > 0 or removed_stale > 0
        if changed:
            _save_index(conversations_dir, {"conversations": new_map})

    return {
        "success": True,
        "added": added,
        "updated": updated,
        "removed_stale": removed_stale,
        "malformed_files": malformed_files,
        "total_valid": len(valid_entries),
        "changed": changed,
    }
