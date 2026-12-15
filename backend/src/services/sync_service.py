import json
import time
from pathlib import Path

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.processing.chunker import compute_content_sha256
from src.retrieval.lexical_retriever import LexicalIndex, compute_corpus_fingerprint
from src.services.document_version_service import create_document_version
from src.services.library_service import reprocess_document


def _load_manifest(manifest_path: Path) -> dict:
    if not manifest_path.is_file():
        return {"documents": {}}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("documents"), dict):
        return raw
    return {"documents": {}}


def inspect_library_sync(
    vector_store: VectorStore | None = None,
    upload_dir: Path = Config.UPLOAD_DIR,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
) -> dict:
    """Dry-run inspection comparing manifest, stored files, ChromaDB, and BM25S."""
    t0 = time.perf_counter()
    try:
        manifest = _load_manifest(manifest_path)
    except Exception as exc:
        return {
            "success": False,
            "dry_run": True,
            "error": f"Failed to read library manifest: {exc}",
        }

    store = vector_store or VectorStore()
    docs = manifest.get("documents") or {}
    items: list[dict] = []
    counts = {
        "total_examined": len(docs),
        "unchanged": 0,
        "modified": 0,
        "missing_source": 0,
        "index_out_of_sync": 0,
        "invalid_manifest_record": 0,
        "unmanaged_files": 0,
    }

    referenced_paths: set[Path] = set()

    for fid, entry in docs.items():
        fname = entry.get("file_name") or fid
        raw_path = entry.get("stored_path") or ""
        cur_vid = entry.get("current_version_id") or "v1_initial"
        expected_sha = entry.get("content_sha256") or ""

        if not raw_path or not expected_sha:
            counts["invalid_manifest_record"] += 1
            items.append(
                {
                    "file_id": fid,
                    "file_name": fname,
                    "state": "invalid_manifest_record",
                    "action": "manual_check",
                    "detail": "Missing stored_path or content_sha256.",
                }
            )
            continue

        fpath = Path(raw_path)
        try:
            referenced_paths.add(fpath.resolve())
        except Exception:
            pass

        if not fpath.is_file():
            counts["missing_source"] += 1
            items.append(
                {
                    "file_id": fid,
                    "file_name": fname,
                    "state": "missing_source",
                    "action": "preserve_vectors_warn",
                    "detail": "Original source file is missing on disk; vectors preserved.",
                }
            )
            continue

        actual_bytes = fpath.read_bytes()
        actual_sha = compute_content_sha256(actual_bytes)
        if actual_sha != expected_sha:
            counts["modified"] += 1
            items.append(
                {
                    "file_id": fid,
                    "file_name": fname,
                    "state": "modified",
                    "action": "create_new_version",
                    "detail": "Source content hash changed on disk.",
                }
            )
            continue

        # Check ChromaDB active chunks for this document
        existing = store.get_by_file_id(fid)
        active_ids = [
            cid
            for cid, meta in zip(existing.get("ids") or [], existing.get("metadatas") or [])
            if (meta or {}).get("is_current_version") is not False
            and ((meta or {}).get("version_id") in (None, cur_vid))
        ]
        if not active_ids or len(active_ids) != int(entry.get("chunks_created") or len(active_ids)):
            counts["index_out_of_sync"] += 1
            items.append(
                {
                    "file_id": fid,
                    "file_name": fname,
                    "state": "index_out_of_sync",
                    "action": "repair_chroma_index",
                    "detail": "Active ChromaDB chunks do not match manifest version.",
                }
            )
            continue

        counts["unchanged"] += 1
        items.append(
            {
                "file_id": fid,
                "file_name": fname,
                "state": "unchanged",
                "action": "skip",
                "detail": "Source and ChromaDB index are up to date.",
            }
        )

    # Check BM25S lexical index synchronization against authoritative ChromaDB
    lexical_out_of_sync = False
    if store.count() > 0:
        lex = LexicalIndex(index_dir=lexical_index_dir)
        records = lex._fetch_sorted_chroma_records(store)
        fp = compute_corpus_fingerprint(records)
        if not lex._try_load_persisted(fp, len(records)):
            lexical_out_of_sync = True

    # Detect unmanaged files in upload_dir
    unmanaged_list: list[str] = []
    if upload_dir.is_dir():
        for p in upload_dir.iterdir():
            if p.name == ".gitkeep" or not p.is_file():
                continue
            if p.resolve() not in referenced_paths:
                unmanaged_list.append(p.name)
    counts["unmanaged_files"] = len(unmanaged_list)

    return {
        "success": True,
        "dry_run": True,
        "counts": counts,
        "lexical_index_out_of_sync": lexical_out_of_sync,
        "unmanaged_files": unmanaged_list,
        "items": items,
        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        "error": None,
    }


def apply_library_sync(
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    upload_dir: Path = Config.UPLOAD_DIR,
    manifest_path: Path = Config.LIBRARY_MANIFEST_PATH,
    versions_dir: Path = Config.DOCUMENT_VERSIONS_DIR,
    lexical_index_dir: Path = Config.LEXICAL_INDEX_DIR,
) -> dict:
    """Apply incremental sync only to modified/out-of-sync documents without rebuilding unchanged ones."""
    t0 = time.perf_counter()
    store = vector_store or VectorStore()
    report = inspect_library_sync(
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
        lexical_index_dir=lexical_index_dir,
    )
    if not report["success"]:
        return report

    manifest = _load_manifest(manifest_path)
    docs = manifest.get("documents") or {}
    embedder = None

    summary = {
        "examined": report["counts"]["total_examined"],
        "skipped_unchanged": report["counts"]["unchanged"],
        "modified_updated": 0,
        "repaired_chroma": 0,
        "rebuilt_lexical": False,
        "missing_source": report["counts"]["missing_source"],
        "failed": 0,
        "embeddings_regenerated": 0,
    }
    outcomes: list[dict] = []

    for item in report["items"]:
        fid = item["file_id"]
        state = item["state"]
        if state == "unchanged":
            outcomes.append({"file_id": fid, "file_name": item["file_name"], "result": "skipped"})
            continue
        if state in ("missing_source", "invalid_manifest_record"):
            outcomes.append({"file_id": fid, "file_name": item["file_name"], "result": state})
            continue

        entry = docs.get(fid)
        if not entry:
            continue
        fpath = Path(entry.get("stored_path") or "")

        try:
            if embedder is None:
                embedder = embedding_service or EmbeddingService()

            if state == "modified":
                file_bytes = fpath.read_bytes()
                res = create_document_version(
                    file_id=fid,
                    file_name=entry.get("file_name") or fpath.name,
                    file_bytes=file_bytes,
                    change_description="Detected modified source during incremental sync",
                    embedding_service=embedder,
                    vector_store=store,
                    versions_dir=versions_dir,
                    manifest_path=manifest_path,
                    lexical_index_dir=lexical_index_dir,
                )
                if res["success"]:
                    summary["modified_updated"] += 1
                    summary["embeddings_regenerated"] += int(res.get("vectors_stored") or 0)
                    outcomes.append({"file_id": fid, "file_name": item["file_name"], "result": "version_created"})
                else:
                    summary["failed"] += 1
                    outcomes.append({"file_id": fid, "file_name": item["file_name"], "result": "failed", "error": res.get("error")})

            elif state == "index_out_of_sync":
                res = reprocess_document(
                    file_id=fid,
                    embedding_service=embedder,
                    vector_store=store,
                    manifest_path=manifest_path,
                    lexical_index_dir=lexical_index_dir,
                )
                if res["success"]:
                    summary["repaired_chroma"] += 1
                    summary["embeddings_regenerated"] += int(res.get("vectors_stored") or 0)
                    outcomes.append({"file_id": fid, "file_name": item["file_name"], "result": "repaired_chroma"})
                else:
                    summary["failed"] += 1
                    outcomes.append({"file_id": fid, "file_name": item["file_name"], "result": "failed", "error": res.get("error")})
        except Exception as exc:
            summary["failed"] += 1
            outcomes.append({"file_id": fid, "file_name": item["file_name"], "result": "failed", "error": str(exc)})

    if (
        report["lexical_index_out_of_sync"]
        or summary["modified_updated"] > 0
        or summary["repaired_chroma"] > 0
    ) and store.count() > 0:
        lex = LexicalIndex(index_dir=lexical_index_dir)
        summary["rebuilt_lexical"] = lex.sync_with_store(store)

    return {
        "success": summary["failed"] == 0,
        "dry_run": False,
        "summary": summary,
        "outcomes": outcomes,
        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        "error": None if summary["failed"] == 0 else f"{summary['failed']} document(s) failed during sync.",
    }
