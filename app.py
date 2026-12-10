import streamlit as st

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.qa.answer_generator import AnswerGenerator
from src.retrieval.retriever import format_source_label
from src.services.library_service import (
    list_library,
    remove_document,
    reset_library,
    upload_and_index_file,
)
from src.services.question_service import answer_question


@st.cache_resource
def get_embedding_service() -> EmbeddingService:
    """Load and cache the Sentence-Transformers embedding model across reruns."""
    return EmbeddingService()


def get_vector_store() -> VectorStore:
    """Create a VectorStore client using current Config paths."""
    return VectorStore(
        persist_dir=Config.CHROMA_PERSIST_DIR,
        collection_name=Config.CHROMA_COLLECTION_NAME,
    )


def _format_size(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "—"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


st.set_page_config(page_title=Config.APP_TITLE, layout="wide")
st.title(Config.APP_TITLE)
st.write(
    "Upload PDF, DOCX, TXT, and image files, manage your local knowledge library, "
    "and ask natural-language questions grounded in retrieved source evidence."
)

if "upload_results" not in st.session_state:
    st.session_state["upload_results"] = []
if "library_feedback" not in st.session_state:
    st.session_state["library_feedback"] = None
if "pending_delete_id" not in st.session_state:
    st.session_state["pending_delete_id"] = None
if "confirm_reset" not in st.session_state:
    st.session_state["confirm_reset"] = False
if "last_qa_result" not in st.session_state:
    st.session_state["last_qa_result"] = None

tab_upload, tab_library, tab_qa = st.tabs(
    ["Document Upload", "Knowledge Library", "Ask Questions"]
)

with tab_upload:
    st.subheader("Document Upload")
    supported_labels = ", ".join(
        ext.upper().lstrip(".") for ext in Config.SUPPORTED_EXTENSIONS
    )
    st.caption(
        f"Supported formats: {supported_labels} | Max file size: {Config.MAX_FILE_SIZE_MB} MB per file"
    )

    uploaded_files = st.file_uploader(
        "Select documents or printed-text images to index",
        type=[ext.lstrip(".") for ext in Config.SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
        key="file_uploader",
    )

    if uploaded_files:
        st.write(f"Selected {len(uploaded_files)} file(s):")
        for uf in uploaded_files:
            st.write(f"- `{uf.name}` ({_format_size(uf.size)})")

        if st.button("Process & Index Files", type="primary", key="process_uploads_btn"):
            batch_results = []
            try:
                embedder = get_embedding_service()
                store = get_vector_store()
            except Exception as exc:
                st.error(f"Failed to initialize indexing backend: {exc}")
                embedder = None
                store = None

            if embedder is not None and store is not None:
                with st.spinner("Validating, extracting, and indexing files..."):
                    for uf in uploaded_files:
                        file_bytes = uf.getvalue()
                        res = upload_and_index_file(
                            file_name=uf.name,
                            file_bytes=file_bytes,
                            embedding_service=embedder,
                            vector_store=store,
                            upload_dir=Config.UPLOAD_DIR,
                            manifest_path=Config.LIBRARY_MANIFEST_PATH,
                        )
                        batch_results.append(res)
                st.session_state["upload_results"] = batch_results
    else:
        st.info("Select one or more supported files above, then click Process & Index Files.")

    if st.session_state["upload_results"]:
        st.divider()
        st.subheader("Latest Indexing Results")
        for res in st.session_state["upload_results"]:
            status = res.get("status", "failed")
            fname = res.get("file_name", "Unknown")
            if status == "indexed":
                st.success(
                    f"**Successfully indexed** `{fname}` — "
                    f"{res['chunks_created']} chunk(s), {res['vectors_stored']} vector(s) stored "
                    f"(ID: `{res['file_id']}`)."
                )
            elif status == "already_exists":
                st.info(
                    f"**Already exists:** `{fname}` matches an existing indexed document "
                    f"(ID: `{res['file_id']}`). No duplicate vectors created."
                )
            else:
                st.error(f"**Failed** `{fname}`: {res.get('error') or 'Unknown error'}")

            for warn in res.get("warnings") or []:
                st.warning(warn)

with tab_library:
    st.subheader("Knowledge Library")

    if st.session_state["library_feedback"]:
        fb_type, fb_msg = st.session_state["library_feedback"]
        if fb_type == "success":
            st.success(fb_msg)
        else:
            st.error(fb_msg)
        st.session_state["library_feedback"] = None

    try:
        store = get_vector_store()
        library = list_library(
            vector_store=store,
            manifest_path=Config.LIBRARY_MANIFEST_PATH,
        )
    except Exception as exc:
        library = {"success": False, "documents": [], "total_documents": 0, "total_chunks": 0, "error": str(exc)}

    if not library["success"]:
        st.error(f"Could not load knowledge library: {library['error']}")
    elif library["total_documents"] == 0:
        st.info("The knowledge library is empty. Upload and index documents in the Document Upload tab.")
    else:
        col_a, col_b = st.columns(2)
        col_a.metric("Indexed Documents", library["total_documents"])
        col_b.metric("Total Indexed Chunks", library["total_chunks"])

        st.divider()
        for doc in library["documents"]:
            fid = doc["file_id"]
            origin = "Uploaded" if doc["managed"] else "Pre-existing Sample"
            timestamp = doc["uploaded_at"][:19].replace("T", " ") + " UTC" if doc["uploaded_at"] else "—"
            c1, c2 = st.columns([4, 1])
            with c1:
                st.markdown(
                    f"**{doc['file_name']}** (`{doc['file_type'].upper()}`) — "
                    f"{doc['chunk_count']} chunk(s) | Status: `{doc['index_status']}` | "
                    f"Origin: {origin} | Uploaded: {timestamp} | ID: `{fid}`"
                )
            with c2:
                if st.button("Remove", key=f"req_del_{fid}"):
                    st.session_state["pending_delete_id"] = fid
                    st.session_state["confirm_reset"] = False

            if st.session_state["pending_delete_id"] == fid:
                st.warning(f"Confirm removal of `{doc['file_name']}` (ID: `{fid}`)?")
                d_col1, d_col2 = st.columns(2)
                if d_col1.button("Confirm Delete", type="primary", key=f"confirm_del_{fid}"):
                    del_res = remove_document(
                        file_id=fid,
                        vector_store=store,
                        upload_dir=Config.UPLOAD_DIR,
                        manifest_path=Config.LIBRARY_MANIFEST_PATH,
                    )
                    st.session_state["pending_delete_id"] = None
                    if del_res["success"]:
                        st.session_state["last_qa_result"] = None
                        st.session_state["library_feedback"] = (
                            "success",
                            f"Removed '{doc['file_name']}' ({del_res['vectors_removed']} vector(s) deleted).",
                        )
                    else:
                        st.session_state["library_feedback"] = ("error", del_res["error"])
                    st.rerun()
                if d_col2.button("Cancel", key=f"cancel_del_{fid}"):
                    st.session_state["pending_delete_id"] = None
                    st.rerun()

        st.divider()
        if st.button("Reset Knowledge Collection", key="req_reset_btn"):
            st.session_state["confirm_reset"] = True
            st.session_state["pending_delete_id"] = None

        if st.session_state["confirm_reset"]:
            st.warning(
                "This will remove all indexed vectors and application-managed uploaded files. "
                "Files in sample_data/ will not be affected."
            )
            r_col1, r_col2 = st.columns(2)
            if r_col1.button("Confirm Reset", type="primary", key="confirm_reset_btn"):
                reset_res = reset_library(
                    vector_store=store,
                    upload_dir=Config.UPLOAD_DIR,
                    manifest_path=Config.LIBRARY_MANIFEST_PATH,
                )
                st.session_state["confirm_reset"] = False
                st.session_state["upload_results"] = []
                st.session_state["last_qa_result"] = None
                if reset_res["success"]:
                    st.session_state["library_feedback"] = (
                        "success",
                        f"Knowledge collection reset: {reset_res['vectors_removed']} vector(s) "
                        f"and {reset_res['files_removed']} uploaded file(s) removed.",
                    )
                else:
                    st.session_state["library_feedback"] = ("error", reset_res["error"])
                st.rerun()
            if r_col2.button("Cancel Reset", key="cancel_reset_btn"):
                st.session_state["confirm_reset"] = False
                st.rerun()

with tab_qa:
    st.subheader("Ask Questions")

    generator = AnswerGenerator()
    if generator.is_llm_ready():
        st.caption(f"Answer mode: Configured LLM Provider (`{generator.provider}`)")
    else:
        st.info(
            "Retrieval-only mode: No LLM credentials are configured. "
            "Questions will return relevant retrieved passages with source citations."
        )

    try:
        qa_store = get_vector_store()
        collection_count = qa_store.count()
    except Exception as exc:
        qa_store = None
        collection_count = 0
        st.error(f"Vector store unavailable: {exc}")

    if qa_store is not None and collection_count == 0:
        st.warning("No documents are currently indexed. Upload documents before asking questions.")

    question = st.text_input(
        "Enter your question",
        placeholder="e.g., What documents are required for the internship application?",
        key="question_input",
    )

    if st.button("Ask", type="primary", key="ask_btn"):
        if not question or not question.strip():
            st.warning("Please enter a non-empty question.")
        elif qa_store is None:
            st.error("Cannot run question answering while the vector store is unavailable.")
        else:
            with st.spinner("Searching knowledge base..."):
                embedder = get_embedding_service()
                qa_res = answer_question(
                    question=question,
                    embedding_service=embedder,
                    vector_store=qa_store,
                    answer_generator=generator,
                )
            st.session_state["last_qa_result"] = qa_res

    qa_result = st.session_state.get("last_qa_result")
    if qa_result:
        st.divider()
        mode = qa_result.get("answer_mode")

        if not qa_result.get("success") and qa_result.get("error"):
            st.error(f"Error: {qa_result['error']}")

        if mode == "llm_generated":
            st.markdown("### Answer")
            st.write(qa_result["answer"])
        elif mode == "retrieval_fallback":
            st.info(
                "**Retrieval-Only Result** — No AI-generated answer was produced. "
                "Inspect the retrieved passages and source references below."
            )
            if not qa_result.get("success") and qa_result.get("answer"):
                st.warning(qa_result["answer"])
        elif mode == "insufficient_evidence":
            st.warning(qa_result.get("answer") or "Insufficient evidence found.")

        for warn in qa_result.get("warnings") or []:
            st.caption(f"Note: {warn}")

        citations = qa_result.get("citations") or []
        if citations:
            st.markdown("#### Source References")
            for cite in citations:
                st.write(f"- **[{cite['citation_id']}]** {cite['label']}")

        chunks = qa_result.get("retrieved_chunks") or []
        if chunks:
            st.markdown("#### Retrieved Passages")
            for idx, chunk in enumerate(chunks, start=1):
                cid = chunk.get("citation_id", f"C{idx}")
                label = format_source_label(chunk)
                score = chunk.get("relevance_score", 0.0)
                with st.expander(f"[{cid}] {label} (relevance: {score:.2f})"):
                    st.write(chunk.get("content", ""))
