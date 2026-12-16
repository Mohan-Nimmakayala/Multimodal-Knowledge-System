import os
import sys
import tempfile
import uuid
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _read_secret_safe(key: str, default: str = "") -> str:
    try:
        val = st.secrets.get(key, "")
        return str(val).strip() if val is not None else default
    except Exception:
        return default


def _configure_runtime_profile_from_secrets() -> str | None:
    profile = (_read_secret_safe("APP_PROFILE") or os.getenv("APP_PROFILE", "local")).strip().lower() or "local"
    os.environ["APP_PROFILE"] = profile
    if profile != "community_cloud":
        return None

    cloud_data_dir = os.path.join(tempfile.gettempdir(), "mkis-community-cloud-data")
    gemini_key = _read_secret_safe("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = _read_secret_safe("GEMINI_MODEL") or os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip() or "gemini-3.6-flash"

    cloud_defaults = {
        "APP_DATA_DIR": cloud_data_dir,
        "LLM_PROVIDER": "openai_compatible",
        "LLM_MODEL": gemini_model,
        "LLM_BASE_URL": "https://generativelanguage.googleapis.com/v1beta/openai",
        "LLM_API_KEY": gemini_key,
        "LLM_TIMEOUT_SECONDS": "90",
        "EMBEDDING_DEVICE": "cpu",
        "EMBEDDING_BATCH_SIZE": "8",
        "RERANKER_ENABLED": "false",
        "QUERY_REFINEMENT_ENABLED": "false",
        "MULTILINGUAL_RETRIEVAL_ENABLED": "false",
        "GRAPH_EXTRACTION_ENABLED": "false",
        "GRAPH_RETRIEVAL_ENABLED": "false",
        "AGENTIC_RAG_ENABLED": "false",
        "ANALYTICS_ENABLED": "false",
        "ENABLE_IMAGE_VISION": "false",
        "CONVERSATION_CONTEXT_ENABLED": "false",
        "CONVERSATION_PERSISTENCE_ENABLED": "false",
    }
    for k, v in cloud_defaults.items():
        os.environ[k] = v

    if not gemini_key:
        return "GEMINI_API_KEY is not configured in Streamlit Secrets; running in retrieval-only mode."
    return None


_CLOUD_CONFIG_WARNING = _configure_runtime_profile_from_secrets()

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import AnswerGenerator
from src.services.collection_service import (
    create_collection,
    delete_collection,
    list_collections,
    rename_collection,
)
from src.services.conversation_service import (
    add_message,
    create_conversation,
    delete_conversation,
    get_conversation,
    list_conversations,
    reconcile_conversation_index,
    rename_conversation,
)
from src.services.document_version_service import migrate_versioning_data
from src.services.library_service import (
    list_library,
    remove_document,
    reset_library,
    upload_and_index_file,
)
from src.services.question_service import answer_question
from src.services.source_preview_service import (
    build_docx_preview,
    build_image_preview,
    build_txt_preview,
    render_pdf_page_preview,
    resolve_source_file,
)
from src.services.workspace_service import (
    DEFAULT_COLLECTION_ID,
    DEFAULT_WORKSPACE_ID,
    create_workspace,
    delete_workspace,
    list_workspaces,
    migrate_legacy_data,
    rename_workspace,
)


@st.cache_resource
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()


def get_runtime_storage_paths(
    session_id: str | None = None,
    base_data_dir: Path | None = None,
) -> dict:
    """Return storage paths isolated per browser session in Community Cloud mode."""
    if Config.APP_PROFILE != "community_cloud":
        return {
            "session_id": "",
            "session_root": Config.DATA_DIR,
            "chroma_persist_dir": Config.CHROMA_PERSIST_DIR,
            "chroma_collection_name": Config.CHROMA_COLLECTION_NAME,
            "upload_dir": Config.UPLOAD_DIR,
            "library_manifest_path": Config.LIBRARY_MANIFEST_PATH,
            "workspace_manifest_path": Config.WORKSPACE_MANIFEST_PATH,
            "lexical_index_dir": Config.LEXICAL_INDEX_DIR,
            "visual_analysis_dir": Config.VISUAL_ANALYSIS_DIR,
            "document_versions_dir": Config.DOCUMENT_VERSIONS_DIR,
        }

    sid = (session_id or st.session_state.get("cloud_session_id") or "").strip()
    if not sid:
        sid = uuid.uuid4().hex
        st.session_state["cloud_session_id"] = sid
    root = (base_data_dir or Config.DATA_DIR) / "sessions" / sid
    return {
        "session_id": sid,
        "session_root": root,
        "chroma_persist_dir": root / "vector_store",
        "chroma_collection_name": f"kb_session_{sid[:16]}",
        "upload_dir": root / "uploads",
        "library_manifest_path": root / "library_manifest.json",
        "workspace_manifest_path": root / "workspace_manifest.json",
        "lexical_index_dir": root / "lexical_index",
        "visual_analysis_dir": root / "visual_analysis",
        "document_versions_dir": root / "document_versions",
    }


def get_vector_store(storage: dict | None = None) -> VectorStore:
    paths = storage or get_runtime_storage_paths()
    return VectorStore(
        persist_dir=paths["chroma_persist_dir"],
        collection_name=paths["chroma_collection_name"],
    )


@st.cache_data(max_entries=32)
def get_cached_pdf_page(
    file_path_str: str,
    version_key: str,
    page_number: int,
    block_index: int | None,
    table_index: int | None,
    dpi: int = 150,
) -> dict:
    return render_pdf_page_preview(
        Path(file_path_str),
        page_number=page_number,
        dpi=dpi,
        block_index=block_index,
        table_index=table_index,
    )


def _format_size(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "—"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


st.set_page_config(page_title="Multimodal Knowledge Assistant", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"],
    [data-testid="stBottomBlockContainer"] {
        width: 100%;
        max-width: 100%;
        margin-left: auto;
        margin-right: auto;
        padding-left: clamp(0.75rem, 2.5vw, 2.5rem);
        padding-right: clamp(0.75rem, 2.5vw, 2.5rem);
        box-sizing: border-box;
    }
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        width: 100%;
        max-width: 100%;
        box-sizing: border-box;
    }
    [data-testid="stChatInput"] {
        width: 100%;
        max-width: 100%;
        box-sizing: border-box;
    }
    [data-testid="stChatInputSubmitButton"] {
        align-self: center;
        flex-shrink: 0;
    }
    @media (min-width: 769px) {
        [data-testid="stSidebar"] { min-width: 270px; max-width: 310px; }
    }
    @media (max-width: 768px) {
        [data-testid="stMainBlockContainer"],
        [data-testid="stBottomBlockContainer"] {
            max-width: 100%;
            padding-left: 0.75rem;
            padding-right: 0.75rem;
        }
    }
    .welcome-box { text-align: center; padding: 3.5rem 1rem 2rem 1rem; }
    .welcome-title { font-size: 2rem; font-weight: 600; margin-bottom: 0.4rem; }
    .welcome-sub { opacity: 0.72; font-size: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

defaults = {
    "ui_view": "chat",
    "active_workspace_id": DEFAULT_WORKSPACE_ID,
    "active_collection_id": DEFAULT_COLLECTION_ID,
    "active_conversation_id": None,
    "answer_style_pref": "balanced",
    "selected_citation": None,
    "preview_page_number": None,
    "pending_delete_doc_id": None,
    "confirm_reset_lib": False,
    "confirm_delete_conv_id": None,
    "renaming_conv_id": None,
    "upload_feedback": [],
    "library_feedback": None,
    "pending_action": None,
    "session_messages": [],
    "cloud_session_id": uuid.uuid4().hex,
    "cloud_sample_file_ids": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

IS_COMMUNITY_CLOUD = Config.APP_PROFILE == "community_cloud"
STORAGE = get_runtime_storage_paths()


def _seed_community_cloud_sample_corpus(store: VectorStore, storage: dict) -> list[str]:
    if store.count() > 0:
        return list(st.session_state.get("cloud_sample_file_ids") or [])
    sample_dir = PROJECT_ROOT / "sample_data"
    if not sample_dir.is_dir():
        return []
    sample_names = (
        "sample_policy.pdf",
        "sample_guide.docx",
        "sample_notes.txt",
        "sample_notice.png",
        "sample_notice.jpg",
    )
    embedder = get_embedding_service()
    seeded_ids: list[str] = []
    for fname in sample_names:
        fpath = sample_dir / fname
        if fpath.is_file():
            res = upload_and_index_file(
                fname,
                fpath.read_bytes(),
                embedding_service=embedder,
                vector_store=store,
                upload_dir=storage["upload_dir"],
                manifest_path=storage["library_manifest_path"],
                visual_analysis_dir=storage["visual_analysis_dir"],
                lexical_index_dir=storage["lexical_index_dir"],
                workspace_id=DEFAULT_WORKSPACE_ID,
                collection_id=DEFAULT_COLLECTION_ID,
                workspace_manifest_path=storage["workspace_manifest_path"],
            )
            if res.get("success") and res.get("file_id"):
                seeded_ids.append(res["file_id"])
    st.session_state["cloud_sample_file_ids"] = seeded_ids
    return seeded_ids


if "startup_initialized" not in st.session_state:
    try:
        from runtime_health import run_startup_checks

        run_startup_checks(check_inference=False)
    except Exception:
        pass
    try:
        s_mig = get_vector_store(STORAGE)
        migrate_legacy_data(
            vector_store=s_mig,
            library_manifest_path=STORAGE["library_manifest_path"],
            workspace_manifest_path=STORAGE["workspace_manifest_path"],
        )
        migrate_versioning_data(
            vector_store=s_mig,
            manifest_path=STORAGE["library_manifest_path"],
        )
        if IS_COMMUNITY_CLOUD:
            _seed_community_cloud_sample_corpus(s_mig, STORAGE)
    except Exception:
        pass
    if Config.CONVERSATION_PERSISTENCE_ENABLED:
        try:
            reconcile_conversation_index(Config.CONVERSATIONS_DIR)
        except Exception:
            pass
    st.session_state["startup_initialized"] = True

pending = st.session_state.pop("pending_action", None)
if isinstance(pending, dict):
    act = pending.get("type")
    if act == "new_chat":
        st.session_state["active_conversation_id"] = None
        st.session_state["session_messages"] = []
        st.session_state["selected_citation"] = None
        st.session_state["preview_page_number"] = None
        st.session_state["confirm_delete_conv_id"] = None
        st.session_state["renaming_conv_id"] = None
        st.session_state["ui_view"] = "chat"
    elif act == "open_conv":
        cid = pending.get("conversation_id")
        try:
            loaded_c = get_conversation(cid, Config.CONVERSATIONS_DIR) if cid else None
            if loaded_c:
                ws_val = loaded_c.get("workspace_id") or DEFAULT_WORKSPACE_ID
                col_val = loaded_c.get("collection_id") or "__ALL__"
                st.session_state["active_conversation_id"] = cid
                st.session_state["active_workspace_id"] = ws_val
                st.session_state["active_collection_id"] = col_val
                st.session_state["ws_selector"] = ws_val
                st.session_state["col_selector"] = col_val
                st.session_state["answer_style_pref"] = loaded_c.get("answer_style", "balanced")
                st.session_state["selected_citation"] = None
                st.session_state["preview_page_number"] = None
                st.session_state["confirm_delete_conv_id"] = None
                st.session_state["renaming_conv_id"] = None
                st.session_state["ui_view"] = "chat"
        except RuntimeError as exc:
            st.session_state["library_feedback"] = ("error", str(exc))
    elif act == "delete_conv":
        cid = pending.get("conversation_id")
        if cid:
            delete_conversation(cid, Config.CONVERSATIONS_DIR)
            if st.session_state.get("active_conversation_id") == cid:
                st.session_state["active_conversation_id"] = None
                st.session_state["selected_citation"] = None
                st.session_state["preview_page_number"] = None
            st.session_state["confirm_delete_conv_id"] = None
            st.session_state["renaming_conv_id"] = None
    elif act == "set_view":
        st.session_state["ui_view"] = pending.get("view", "chat")

try:
    workspaces = list_workspaces(STORAGE["workspace_manifest_path"])
except Exception as exc:
    workspaces = []
    st.sidebar.error(f"Workspace error: {exc}")

ws_map = {w["workspace_id"]: w for w in workspaces}
ws_ids = [w["workspace_id"] for w in workspaces]
if ws_ids and st.session_state["active_workspace_id"] not in ws_map:
    st.session_state["active_workspace_id"] = ws_ids[0]
    st.session_state["ws_selector"] = ws_ids[0]

active_ws_id = st.session_state["active_workspace_id"]
active_ws_name = ws_map.get(active_ws_id, {}).get("name", "Default Workspace")
ws_cols = list_collections(active_ws_id, STORAGE["workspace_manifest_path"]) if ws_ids else []
col_map = {c["collection_id"]: c for c in ws_cols}
col_options = ["__ALL__"] + [c["collection_id"] for c in ws_cols]

if (
    st.session_state["active_collection_id"] != "__ALL__"
    and st.session_state["active_collection_id"] not in col_map
):
    fallback_col = ws_cols[0]["collection_id"] if ws_cols else "__ALL__"
    st.session_state["active_collection_id"] = fallback_col
    st.session_state["col_selector"] = fallback_col

active_col_sel = st.session_state["active_collection_id"]
active_col_id = None if active_col_sel == "__ALL__" else active_col_sel
active_col_name = "All Collections" if active_col_id is None else col_map.get(active_col_id, {}).get("name", "")

with st.sidebar:
    st.markdown("### Multimodal Knowledge Assistant")

    if st.button("+ New Chat", use_container_width=True, type="primary", key="new_chat_btn"):
        st.session_state["pending_action"] = {"type": "new_chat"}
        st.rerun()

    if st.session_state["ui_view"] == "chat":
        if st.button("Knowledge Library", use_container_width=True, key="nav_library_btn"):
            st.session_state["pending_action"] = {"type": "set_view", "view": "library"}
            st.rerun()
    else:
        if st.button("Back to Chat", use_container_width=True, key="nav_chat_btn"):
            st.session_state["pending_action"] = {"type": "set_view", "view": "chat"}
            st.rerun()

    if Config.CONVERSATION_PERSISTENCE_ENABLED:
        st.divider()
        st.caption("Recent Chats")
        saved_convs = list_conversations(conversations_dir=Config.CONVERSATIONS_DIR)
        active_cid = st.session_state.get("active_conversation_id")

        if not saved_convs:
            st.caption("No saved chats yet.")
        else:
            for conv_item in saved_convs[:20]:
                cid = conv_item["conversation_id"]
                is_active = cid == active_cid
                title = conv_item.get("title") or "New Conversation"
                prefix = "▸ " if is_active else ""
                row_col, act_col = st.columns([5, 1])
                if row_col.button(
                    f"{prefix}{title}",
                    key=f"open_conv_{cid}",
                    use_container_width=True,
                    type="secondary",
                ):
                    st.session_state["pending_action"] = {"type": "open_conv", "conversation_id": cid}
                    st.rerun()

                if is_active:
                    with act_col.popover("⋯", use_container_width=True):
                        if st.button("Rename", key=f"start_ren_{cid}", use_container_width=True):
                            st.session_state["renaming_conv_id"] = cid
                            st.session_state["confirm_delete_conv_id"] = None
                        if st.button("Delete", key=f"start_del_{cid}", use_container_width=True):
                            st.session_state["confirm_delete_conv_id"] = cid
                            st.session_state["renaming_conv_id"] = None

            if st.session_state.get("renaming_conv_id") == active_cid and active_cid:
                cur_title = next((c["title"] for c in saved_convs if c["conversation_id"] == active_cid), "")
                new_title = st.text_input("Rename chat", value=cur_title, key="ren_conv_input")
                rc1, rc2 = st.columns(2)
                if rc1.button("Save", key="save_ren_conv_btn", use_container_width=True):
                    r_res = rename_conversation(active_cid, new_title, Config.CONVERSATIONS_DIR)
                    if r_res["success"]:
                        st.session_state["renaming_conv_id"] = None
                        st.rerun()
                    else:
                        st.error(r_res["error"])
                if rc2.button("Cancel", key="cancel_ren_conv_btn", use_container_width=True):
                    st.session_state["renaming_conv_id"] = None
                    st.rerun()

            if st.session_state.get("confirm_delete_conv_id") == active_cid and active_cid:
                st.warning("Delete this conversation?")
                dc1, dc2 = st.columns(2)
                if dc1.button("Confirm", type="primary", key="confirm_del_conv_btn", use_container_width=True):
                    st.session_state["pending_action"] = {"type": "delete_conv", "conversation_id": active_cid}
                    st.rerun()
                if dc2.button("Cancel", key="cancel_del_conv_btn", use_container_width=True):
                    st.session_state["confirm_delete_conv_id"] = None
                    st.rerun()

    st.divider()
    st.caption("Knowledge Scope")
    if ws_ids:
        chosen_ws = st.selectbox(
            "Workspace",
            options=ws_ids,
            index=ws_ids.index(active_ws_id),
            format_func=lambda wid: ws_map[wid]["name"],
            key="ws_selector",
        )
        if chosen_ws != active_ws_id:
            st.session_state["active_workspace_id"] = chosen_ws
            st.session_state["active_collection_id"] = "__ALL__"
            st.session_state["col_selector"] = "__ALL__"
            st.session_state["active_conversation_id"] = None
            st.session_state["selected_citation"] = None
            st.session_state["preview_page_number"] = None
            st.rerun()

    if col_options:
        chosen_col = st.selectbox(
            "Collection",
            options=col_options,
            index=col_options.index(active_col_sel),
            format_func=lambda cid: "All Collections" if cid == "__ALL__" else col_map[cid]["name"],
            key="col_selector",
        )
        if chosen_col != active_col_sel:
            st.session_state["active_collection_id"] = chosen_col
            st.session_state["active_conversation_id"] = None
            st.session_state["selected_citation"] = None
            st.session_state["preview_page_number"] = None
            st.rerun()

    if not IS_COMMUNITY_CLOUD:
        with st.expander("Manage Scope", expanded=False):
            new_ws_name = st.text_input("New workspace", key="new_ws_name")
            if st.button("Create Workspace", key="create_ws_btn"):
                res_ws = create_workspace(new_ws_name, Config.WORKSPACE_MANIFEST_PATH)
                if res_ws["success"]:
                    new_wid = res_ws["workspace"]["workspace_id"]
                    st.session_state["active_workspace_id"] = new_wid
                    st.session_state["ws_selector"] = new_wid
                    st.session_state["active_collection_id"] = "__ALL__"
                    st.session_state["col_selector"] = "__ALL__"
                    st.rerun()
                else:
                    st.error(res_ws["error"])

            new_col_name = st.text_input("New collection", key="new_col_name")
            if st.button("Create Collection", key="create_col_btn"):
                res_c = create_collection(active_ws_id, new_col_name, Config.WORKSPACE_MANIFEST_PATH)
                if res_c["success"]:
                    new_cid = res_c["collection"]["collection_id"]
                    st.session_state["active_collection_id"] = new_cid
                    st.session_state["col_selector"] = new_cid
                    st.rerun()
                else:
                    st.error(res_c["error"])
    else:
        st.caption("Hosted demo: chat history is temporary for this browser session and sample documents are read-only.")


def _render_source_preview_panel(selected_cite: dict) -> None:
    with st.container(border=True):
        hdr1, hdr2 = st.columns([5, 1])
        hdr1.markdown(f"**Source Preview:** [{selected_cite.get('citation_id', '')}] {selected_cite.get('label', '')}")
        if hdr2.button("Close", key="close_preview_btn", use_container_width=True):
            st.session_state["selected_citation"] = None
            st.session_state["preview_page_number"] = None
            st.rerun()

        resolved = resolve_source_file(
            selected_cite,
            upload_dir=STORAGE["upload_dir"],
            manifest_path=STORAGE["library_manifest_path"],
            visual_analysis_dir=STORAGE["visual_analysis_dir"],
            versions_dir=STORAGE["document_versions_dir"],
        )
        if not resolved["success"]:
            st.warning(resolved["error"])
            return

        fpath = resolved["file_path"]
        ftype = resolved["file_type"]
        ver_key = resolved.get("version_id") or "legacy"

        if ftype == "pdf":
            if st.session_state.get("preview_page_number") is None:
                st.session_state["preview_page_number"] = selected_cite.get("page_number") or 1
            cur_page = int(st.session_state["preview_page_number"])
            p_view = get_cached_pdf_page(
                str(fpath),
                ver_key,
                cur_page,
                selected_cite.get("block_index") if cur_page == selected_cite.get("page_number") else None,
                selected_cite.get("table_index") if cur_page == selected_cite.get("page_number") else None,
            )
            if not p_view["success"]:
                st.error(p_view["error"])
            else:
                total_p = p_view["page_count"]
                nc1, nc2, nc3 = st.columns([1, 2, 1])
                if nc1.button("Previous", disabled=(cur_page <= 1), key="prev_pdf_btn"):
                    st.session_state["preview_page_number"] = cur_page - 1
                    st.rerun()
                nc2.caption(f"Page {p_view['page_number']} of {total_p}")
                if nc3.button("Next", disabled=(cur_page >= total_p), key="next_pdf_btn"):
                    st.session_state["preview_page_number"] = cur_page + 1
                    st.rerun()
                st.image(p_view["image_bytes"], use_container_width=True)
        elif ftype == "docx":
            d_view = build_docx_preview(
                fpath,
                section_path=selected_cite.get("section_path"),
                block_index=selected_cite.get("block_index"),
                table_index=selected_cite.get("table_index"),
                row_start=selected_cite.get("row_start"),
                row_end=selected_cite.get("row_end"),
            )
            if not d_view["success"]:
                st.error(d_view["error"])
            else:
                for blk in (d_view.get("blocks") or [])[:25]:
                    st.write(blk.get("text", ""))
        elif ftype == "txt":
            t_view = build_txt_preview(
                fpath,
                section_path=selected_cite.get("section_path"),
                block_index=selected_cite.get("block_index"),
            )
            if not t_view["success"]:
                st.error(t_view["error"])
            else:
                st.code(t_view["full_text"], language="markdown")
        elif ftype in ("png", "jpg"):
            i_view = build_image_preview(
                fpath,
                citation=selected_cite,
                visual_analysis_path=resolved.get("visual_analysis_path"),
            )
            if not i_view["success"]:
                st.error(i_view["error"])
            else:
                st.image(i_view["image_bytes"], use_container_width=True)


def _process_uploaded_files(files: list, target_col_id: str | None) -> list[dict]:
    if not files:
        return []
    if not target_col_id:
        return [{"success": False, "file_name": "", "error": "Select or create a collection before uploading."}]
    try:
        embedder = get_embedding_service()
        store = get_vector_store(STORAGE)
    except Exception as exc:
        return [{"success": False, "file_name": "", "error": f"Failed to initialize document processor: {exc}"}]

    results = []
    for uf in files:
        raw_bytes = uf.getvalue() if hasattr(uf, "getvalue") else uf.read()
        res = upload_and_index_file(
            uf.name,
            raw_bytes,
            embedding_service=embedder,
            vector_store=store,
            upload_dir=STORAGE["upload_dir"],
            manifest_path=STORAGE["library_manifest_path"],
            visual_analysis_dir=STORAGE["visual_analysis_dir"],
            lexical_index_dir=STORAGE["lexical_index_dir"],
            workspace_id=active_ws_id,
            collection_id=target_col_id,
            workspace_manifest_path=STORAGE["workspace_manifest_path"],
        )
        results.append(res)
    return results


if st.session_state["ui_view"] == "library":
    lib_hdr1, lib_hdr2 = st.columns([4, 1])
    lib_hdr1.subheader("Knowledge Library")
    if lib_hdr2.button("Back to Chat", key="lib_back_btn", use_container_width=True):
        st.session_state["pending_action"] = {"type": "set_view", "view": "chat"}
        st.rerun()

    upload_target_col_id = active_col_id or (ws_cols[0]["collection_id"] if ws_cols else None)
    upload_target_col_name = col_map.get(upload_target_col_id, {}).get("name", "") if upload_target_col_id else "None"
    st.caption(f"Scope: **{active_ws_name} → {active_col_name}** | Supported: PDF, DOCX, TXT, PNG, JPG, JPEG | Max file size: {Config.MAX_FILE_SIZE_MB} MB per file")

    if IS_COMMUNITY_CLOUD:
        st.info(
            "Hosted Community Cloud demo: bundled sample documents are read-only. "
            "Documents you attach in the chat composer are temporary and isolated to your current browser session."
        )
    else:
        uploaded_files = st.file_uploader(
            "Upload documents or images",
            type=[ext.lstrip(".") for ext in Config.SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            key="lib_file_uploader",
        )
        if uploaded_files and st.button("Upload & Index", type="primary", key="lib_upload_btn", disabled=(upload_target_col_id is None)):
            with st.spinner("Processing and indexing files..."):
                up_results = _process_uploaded_files(uploaded_files, upload_target_col_id)
            st.session_state["upload_feedback"] = up_results
            st.rerun()

    for ures in st.session_state.get("upload_feedback") or []:
        if ures.get("duplicate"):
            st.info(f"`{ures.get('file_name')}` is already in this collection.")
        elif ures.get("success"):
            st.success(f"Indexed `{ures.get('file_name')}` ({ures.get('chunks_created', 0)} sections).")
        else:
            st.error(f"Failed `{ures.get('file_name', '')}`: {ures.get('error')}")
    if st.session_state.get("upload_feedback"):
        st.session_state["upload_feedback"] = []

    if st.session_state.get("library_feedback"):
        lvl, msg_txt = st.session_state["library_feedback"]
        getattr(st, lvl, st.info)(msg_txt)
        st.session_state["library_feedback"] = None

    try:
        lib_store = get_vector_store(STORAGE)
        lib_data = list_library(
            vector_store=lib_store,
            manifest_path=STORAGE["library_manifest_path"],
            workspace_id=active_ws_id,
            collection_id=active_col_id,
        )
    except Exception as exc:
        lib_store = None
        lib_data = {"success": False, "documents": [], "total_documents": 0, "error": str(exc)}

    if not lib_data["success"]:
        st.error(lib_data["error"])
    elif not lib_data["documents"]:
        st.info("No documents in this workspace/collection yet. Upload a file above to get started.")
    else:
        st.caption(f"Documents in scope: **{lib_data['total_documents']}**")
        sample_ids = set(st.session_state.get("cloud_sample_file_ids") or [])
        for doc in lib_data["documents"]:
            fid = doc["file_id"]
            with st.container(border=True):
                dc1, dc2 = st.columns([4, 1])
                status_txt = doc.get("index_status") or "indexed"
                dc1.markdown(f"**{doc['file_name']}**")
                origin_tag = ""
                if IS_COMMUNITY_CLOUD:
                    origin_tag = " | `Bundled sample (read-only)`" if fid in sample_ids else " | `Session upload (temporary)`"
                dc1.caption(
                    f"Type: `{doc['file_type'].upper()}` | Size: {_format_size(doc.get('file_size_bytes'))} | "
                    f"Status: `{status_txt}`{origin_tag}"
                )
                if not IS_COMMUNITY_CLOUD and dc2.button("Remove", key=f"rm_doc_{fid}", use_container_width=True):
                    st.session_state["pending_delete_doc_id"] = fid

                if not IS_COMMUNITY_CLOUD and st.session_state.get("pending_delete_doc_id") == fid:
                    st.warning(f"Remove `{doc['file_name']}` from the library?")
                    c_yes, c_no = st.columns(2)
                    if c_yes.button("Confirm Remove", type="primary", key=f"yes_rm_{fid}"):
                        rm_res = remove_document(fid, vector_store=lib_store)
                        st.session_state["pending_delete_doc_id"] = None
                        st.session_state["library_feedback"] = (
                            ("success", f"Removed `{doc['file_name']}`.")
                            if rm_res["success"]
                            else ("error", rm_res["error"])
                        )
                        st.rerun()
                    if c_no.button("Cancel", key=f"no_rm_{fid}"):
                        st.session_state["pending_delete_doc_id"] = None
                        st.rerun()

        if not IS_COMMUNITY_CLOUD:
            st.divider()
            if st.button("Clear Entire Library", key="req_reset_lib_btn"):
                st.session_state["confirm_reset_lib"] = True
            if st.session_state.get("confirm_reset_lib"):
                st.warning("This will remove all indexed documents and files across your library.")
                ry, rn = st.columns(2)
                if ry.button("Confirm Clear", type="primary", key="confirm_reset_lib_btn"):
                    rst_res = reset_library(vector_store=lib_store)
                    st.session_state["confirm_reset_lib"] = False
                    st.session_state["library_feedback"] = (
                        ("success", "Knowledge library cleared.")
                        if rst_res["success"]
                        else ("error", rst_res["error"])
                    )
                    st.rerun()
                if rn.button("Cancel", key="cancel_reset_lib_btn"):
                    st.session_state["confirm_reset_lib"] = False
                    st.rerun()
else:
    if _CLOUD_CONFIG_WARNING:
        st.warning(_CLOUD_CONFIG_WARNING)

    active_conv_id = st.session_state.get("active_conversation_id")
    active_conv_obj = None
    if active_conv_id and Config.CONVERSATION_PERSISTENCE_ENABLED:
        try:
            active_conv_obj = get_conversation(active_conv_id, Config.CONVERSATIONS_DIR)
        except RuntimeError as exc:
            st.error(str(exc))

    for ures in st.session_state.get("upload_feedback") or []:
        if ures.get("duplicate"):
            st.info(f"`{ures.get('file_name')}` is already in this collection.")
        elif ures.get("success"):
            st.success(f"Added `{ures.get('file_name')}` to Knowledge Library.")
        else:
            st.error(f"Could not index `{ures.get('file_name', '')}`: {ures.get('error')}")
    if st.session_state.get("upload_feedback"):
        st.session_state["upload_feedback"] = []

    if st.session_state.get("library_feedback"):
        lvl, msg_txt = st.session_state["library_feedback"]
        getattr(st, lvl, st.info)(msg_txt)
        st.session_state["library_feedback"] = None

    messages = (
        list(st.session_state.get("session_messages") or [])
        if IS_COMMUNITY_CLOUD
        else (list(active_conv_obj.get("messages") or []) if active_conv_obj else [])
    )
    if not messages:
        st.markdown(
            """
            <div class="welcome-box">
                <div class="welcome-title">How can I help you?</div>
                <div class="welcome-sub">Ask questions about your documents and knowledge base.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for msg in messages:
            mid = msg.get("message_id", "")
            role = msg.get("role", "assistant")
            with st.chat_message("user" if role == "user" else "assistant"):
                if role == "user":
                    st.markdown(msg.get("original_question") or msg.get("content", ""))
                else:
                    st.markdown(msg.get("content", ""))
                    msg_cites = msg.get("citations") or []
                    if msg_cites:
                        with st.expander(f"Sources ({len(msg_cites)})", expanded=False):
                            for c_idx, mc in enumerate(msg_cites):
                                sc1, sc2 = st.columns([5, 1])
                                sc1.caption(f"[{mc.get('citation_id', '')}] {mc.get('label', mc.get('file_name', ''))}")
                                if sc2.button("Open", key=f"src_open_{mid}_{mc.get('citation_id')}_{c_idx}", use_container_width=True):
                                    st.session_state["selected_citation"] = mc
                                    st.session_state["preview_page_number"] = mc.get("page_number", 1)
                                    st.rerun()

    if st.session_state.get("selected_citation"):
        _render_source_preview_panel(st.session_state["selected_citation"])

    if IS_COMMUNITY_CLOUD:
        st.caption(
            f"Scope: **{active_ws_name} → {active_col_name}** | "
            f"Attach PDF, DOCX, TXT, PNG, JPG, JPEG (max {Config.MAX_FILE_SIZE_MB} MB) — "
            "temporary & isolated to this browser session"
        )
    else:
        st.caption(
            f"Scope: **{active_ws_name} → {active_col_name}** | "
            f"Attach PDF, DOCX, TXT, PNG, JPG, JPEG (max {Config.MAX_FILE_SIZE_MB} MB)"
        )

    composer_val = st.chat_input(
        "Ask a question or attach documents...",
        accept_file="multiple",
        file_type=[ext.lstrip(".") for ext in Config.SUPPORTED_EXTENSIONS],
        max_upload_size=Config.MAX_FILE_SIZE_MB,
        key="chat_composer",
    )

    if composer_val is not None:
        if hasattr(composer_val, "text"):
            user_text = (composer_val.text or "").strip()
            attached_files = list(composer_val.files or [])
        else:
            user_text = str(composer_val).strip()
            attached_files = []

        if attached_files:
            target_col = active_col_id or (ws_cols[0]["collection_id"] if ws_cols else DEFAULT_COLLECTION_ID)
            with st.spinner("Uploading and indexing attachments..."):
                st.session_state["upload_feedback"] = _process_uploaded_files(attached_files, target_col)

        if user_text:
            try:
                qa_store = get_vector_store(STORAGE)
            except Exception as exc:
                st.error(f"Knowledge store unavailable: {exc}")
                qa_store = None

            if qa_store is not None:
                conv_id = st.session_state.get("active_conversation_id")
                prior_msgs = []
                if IS_COMMUNITY_CLOUD:
                    prior_msgs = list(st.session_state.get("session_messages") or [])
                    st.session_state["session_messages"].append({
                        "message_id": f"s_u_{len(prior_msgs)}",
                        "role": "user",
                        "content": user_text,
                        "original_question": user_text,
                    })
                elif Config.CONVERSATION_PERSISTENCE_ENABLED:
                    if not conv_id:
                        created_c = create_conversation(
                            workspace_id=active_ws_id,
                            collection_id=active_col_id,
                            answer_style=st.session_state.get("answer_style_pref", "balanced"),
                            conversations_dir=Config.CONVERSATIONS_DIR,
                        )
                        conv_id = created_c["conversation_id"]
                        st.session_state["active_conversation_id"] = conv_id
                    else:
                        loaded_c = get_conversation(conv_id, Config.CONVERSATIONS_DIR)
                        prior_msgs = list(loaded_c.get("messages") or []) if loaded_c else []

                    add_message(
                        conv_id,
                        role="user",
                        content=user_text,
                        original_question=user_text,
                        conversations_dir=Config.CONVERSATIONS_DIR,
                    )

                generator = AnswerGenerator()
                with st.spinner("Thinking..."):
                    embedder = get_embedding_service()
                    qa_res = answer_question(
                        question=user_text,
                        embedding_service=embedder,
                        vector_store=qa_store,
                        answer_generator=generator,
                        retrieval_mode=Config.RETRIEVAL_MODE,
                        lexical_index_dir=STORAGE["lexical_index_dir"],
                        workspace_id=active_ws_id,
                        collection_id=active_col_id,
                        conversation_messages=prior_msgs,
                        answer_style_preference=st.session_state.get("answer_style_pref", "balanced"),
                        conversation_id=conv_id,
                    )

                if IS_COMMUNITY_CLOUD:
                    st.session_state["session_messages"].append({
                        "message_id": f"s_a_{len(st.session_state['session_messages'])}",
                        "role": "assistant",
                        "content": qa_res.get("answer") or qa_res.get("error") or "",
                        "citations": qa_res.get("citations") or [],
                    })
                elif Config.CONVERSATION_PERSISTENCE_ENABLED and conv_id:
                    add_message(
                        conv_id,
                        role="assistant",
                        content=qa_res.get("answer") or qa_res.get("error") or "",
                        contextualized_query=qa_res.get("contextualized_query", ""),
                        retrieval_scope=qa_res.get("retrieval_scope"),
                        citations=qa_res.get("citations"),
                        answer_mode=qa_res.get("answer_mode", ""),
                        retrieval_status_label=qa_res.get("retrieval_status_label", ""),
                        graph_paths=qa_res.get("graph_paths"),
                        graph_diagnostics=qa_res.get("graph_diagnostics"),
                        agent_diagnostics=qa_res.get("agent_diagnostics"),
                        language=qa_res.get("query_language", ""),
                        status="completed" if qa_res.get("success") else "failed",
                        conversations_dir=Config.CONVERSATIONS_DIR,
                    )
                st.session_state["selected_citation"] = None
                st.session_state["preview_page_number"] = None
                st.rerun()
        elif attached_files:
            st.rerun()
