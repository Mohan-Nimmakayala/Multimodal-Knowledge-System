import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import bm25s
import numpy as np

from config import Config
from src.indexing.vector_store import VectorStore

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_RAW_TOKEN_RE = re.compile(
    r"[A-Za-z0-9\u0900-\u097F\u0C00-\u0C7F\u0B80-\u0BFF]+(?:[._/-][A-Za-z0-9\u0900-\u097F\u0C00-\u0C7F\u0B80-\u0BFF]+)*"
)
# Minimal grammatical stop words only; preserves technical keywords, Java words, and numbers
_MINIMAL_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
        "from", "how", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "this", "to", "was", "were", "what", "when", "where",
        "which", "who", "why", "will", "with",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text and queries consistently while preserving technical identifiers."""
    if not text or not isinstance(text, str):
        return []

    tokens: list[str] = []
    for raw in _RAW_TOKEN_RE.findall(text):
        full_lower = raw.lower()
        if full_lower in _MINIMAL_STOP_WORDS:
            continue
        tokens.append(full_lower)

        # Split dotted/slashed/hyphenated/underscored identifiers into sub-tokens
        parts = re.split(r"[._/-]+", raw)
        if len(parts) > 1:
            for part in parts:
                if not part:
                    continue
                part_lower = part.lower()
                if part_lower != full_lower:
                    tokens.append(part_lower)
                for sub in _CAMEL_BOUNDARY_RE.split(part):
                    sub_lower = sub.lower()
                    if sub_lower and sub_lower not in (full_lower, part_lower):
                        tokens.append(sub_lower)
        else:
            camel_parts = _CAMEL_BOUNDARY_RE.split(raw)
            if len(camel_parts) > 1:
                for sub in camel_parts:
                    sub_lower = sub.lower()
                    if sub_lower and sub_lower != full_lower:
                        tokens.append(sub_lower)

    return tokens


def compute_corpus_fingerprint(records: list[dict]) -> str:
    """Compute a deterministic SHA-256 fingerprint over sorted chunk IDs, ownership, version, and text."""
    hasher = hashlib.sha256()
    for rec in records:
        meta = rec.get("metadata") or {}
        hasher.update(rec["chunk_id"].encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(meta.get("workspace_id") or "").encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(meta.get("collection_id") or "").encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(meta.get("version_id") or "").encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(meta.get("is_current_version", True)).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(meta.get("document_type") or "").encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(meta.get("topics_text") or "").encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(meta.get("tags_text") or "").encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(rec["content"].encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def invalidate_lexical_index(index_dir: Path = Config.LEXICAL_INDEX_DIR) -> None:
    """Remove persisted lexical index files while preserving directory and .gitkeep."""
    meta_file = index_dir / "corpus_records.json"
    model_dir = index_dir / "bm25_model"
    if meta_file.is_file():
        meta_file.unlink(missing_ok=True)
    if model_dir.is_dir():
        shutil.rmtree(model_dir, ignore_errors=True)


class LexicalIndex:
    """Persistent local BM25S index synchronized with ChromaDB chunk records."""

    def __init__(self, index_dir: str | Path = Config.LEXICAL_INDEX_DIR) -> None:
        self.index_dir = Path(index_dir)
        self.model_dir = self.index_dir / "bm25_model"
        self.records_path = self.index_dir / "corpus_records.json"
        self.retriever: bm25s.BM25 | None = None
        self.records: list[dict] = []
        self.fingerprint: str = ""

    def _fetch_sorted_chroma_records(self, store: VectorStore) -> list[dict]:
        if store.count() == 0:
            return []
        raw = store.collection.get(include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        records = [
            {
                "chunk_id": str((meta or {}).get("chunk_id") or cid),
                "content": str(doc or ""),
                "metadata": dict(meta or {}),
            }
            for cid, doc, meta in zip(ids, docs, metas)
            if str(doc or "").strip()
        ]
        records.sort(key=lambda r: r["chunk_id"])
        return records

    def _try_load_persisted(self, expected_fingerprint: str, expected_count: int) -> bool:
        if not self.records_path.is_file() or not self.model_dir.is_dir():
            return False
        try:
            payload = json.loads(self.records_path.read_text(encoding="utf-8"))
            if payload.get("fingerprint") != expected_fingerprint:
                return False
            records = payload.get("records") or []
            if len(records) != expected_count:
                return False

            loaded = bm25s.BM25.load(str(self.model_dir), load_corpus=False)
            if int(loaded.scores.get("num_docs", -1)) != expected_count:
                return False

            self.retriever = loaded
            self.records = records
            self.fingerprint = expected_fingerprint
            return True
        except Exception:
            return False

    def _build_and_persist(self, records: list[dict], fingerprint: str) -> None:
        tokenized_corpus = [tokenize_for_bm25(r["content"]) for r in records]
        model = bm25s.BM25()
        model.index(tokenized_corpus, show_progress=False)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        staging_model_dir = self.index_dir / "bm25_model.staging"
        if staging_model_dir.exists():
            shutil.rmtree(staging_model_dir, ignore_errors=True)
        model.save(str(staging_model_dir), corpus=None)

        staging_records = self.index_dir / "corpus_records.json.tmp"
        staging_records.write_text(
            json.dumps(
                {"fingerprint": fingerprint, "records": records},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # Swap staging files into place only after both model and mapping succeed
        if self.model_dir.exists():
            shutil.rmtree(self.model_dir, ignore_errors=True)
        os.replace(staging_model_dir, self.model_dir)
        os.replace(staging_records, self.records_path)

        self.retriever = model
        self.records = records
        self.fingerprint = fingerprint

    def sync_with_store(self, store: VectorStore) -> bool:
        """Ensure the BM25 index matches ChromaDB; return True if a rebuild occurred."""
        records = self._fetch_sorted_chroma_records(store)
        if not records:
            self.retriever = None
            self.records = []
            self.fingerprint = ""
            return False

        fingerprint = compute_corpus_fingerprint(records)
        if self._try_load_persisted(fingerprint, len(records)):
            return False

        self._build_and_persist(records, fingerprint)
        return True

    def _record_matches_scope(
        self,
        rec: dict,
        workspace_id: str | None = None,
        collection_id: str | None = None,
        metadata_filters: dict | None = None,
        scope_type: str | None = None,
        scope_id: str | None = None,
    ) -> bool:
        meta = rec.get("metadata") or {}
        if meta.get("is_current_version") is False:
            return False
        if scope_type and scope_id:
            if str(meta.get("scope_type") or "") != str(scope_type):
                return False
            if str(meta.get("scope_id") or "") != str(scope_id):
                return False
        else:
            if workspace_id and str(meta.get("workspace_id") or "") != str(workspace_id):
                return False
            if collection_id and str(meta.get("collection_id") or "") != str(collection_id):
                return False
        if isinstance(metadata_filters, dict):
            for key in ("file_type", "content_type", "file_id", "document_type"):
                val = metadata_filters.get(key)
                if val and str(meta.get(key) or "") != str(val):
                    return False
            req_topic = str(metadata_filters.get("topic") or "").strip().lower()
            if req_topic:
                topics = [t.strip().lower() for t in str(meta.get("topics_text") or "").split("|") if t.strip()]
                if req_topic not in topics:
                    return False
            req_tag = metadata_filters.get("tag")
            if req_tag:
                req_tags = (
                    [str(t).strip().lower() for t in req_tag if str(t).strip()]
                    if isinstance(req_tag, (list, tuple, set))
                    else [str(req_tag).strip().lower()]
                )
                doc_tags = {t.strip().lower() for t in str(meta.get("tags_text") or "").split("|") if t.strip()}
                if not any(t in doc_tags for t in req_tags):
                    return False
        return True

    def search(
        self,
        query: str,
        top_k: int = Config.BM25_CANDIDATE_K,
        workspace_id: str | None = None,
        collection_id: str | None = None,
        metadata_filters: dict | None = None,
        scope_type: str | None = None,
        scope_id: str | None = None,
    ) -> list[dict]:
        """Search the synchronized BM25 index within the eligible current-version scope before top-k selection."""
        if self.retriever is None or not self.records:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        has_historical = any((r.get("metadata") or {}).get("is_current_version") is False for r in self.records)
        has_scope = bool(
            has_historical
            or (scope_type and scope_id)
            or workspace_id
            or collection_id
            or (
                isinstance(metadata_filters, dict)
                and any(
                    metadata_filters.get(k)
                    for k in ("file_type", "content_type", "file_id", "document_type", "topic", "tag")
                )
            )
        )
        weight_mask = None
        eligible_count = len(self.records)
        if has_scope:
            mask_list = [
                1.0
                if self._record_matches_scope(
                    rec,
                    workspace_id=workspace_id,
                    collection_id=collection_id,
                    metadata_filters=metadata_filters,
                    scope_type=scope_type,
                    scope_id=scope_id,
                )
                else 0.0
                for rec in self.records
            ]
            eligible_count = int(sum(mask_list))
            if eligible_count == 0:
                return []
            weight_mask = np.array(mask_list, dtype=np.float32)

        k = max(1, min(int(top_k), eligible_count))
        doc_indices, scores = self.retriever.retrieve(
            [query_tokens], k=k, weight_mask=weight_mask, show_progress=False
        )

        results: list[dict] = []
        for idx, score in zip(doc_indices[0], scores[0]):
            score_val = float(score)
            if score_val <= 0.0:
                continue

            rec = self.records[int(idx)]
            meta = rec.get("metadata") or {}
            file_type = str(meta.get("file_type") or "unknown")
            item: dict = {
                "chunk_id": rec["chunk_id"],
                "file_id": str(meta.get("file_id") or ""),
                "file_name": str(meta.get("file_name") or "Unknown source"),
                "file_type": file_type,
                "source_type": str(meta.get("source_type") or ""),
                "chunk_index": int(meta.get("chunk_index") or 0),
                "unit_index": int(meta.get("unit_index") or 0),
                "content": rec["content"],
                "bm25_score": round(score_val, 6),
            }
            if meta.get("modality"):
                item["modality"] = str(meta["modality"])
            if meta.get("extraction_method"):
                item["extraction_method"] = str(meta["extraction_method"])
            if file_type == "pdf" and meta.get("page_number") is not None:
                item["page_number"] = int(meta["page_number"])
            if file_type in ("png", "jpg") and meta.get("image_name"):
                item["image_name"] = str(meta["image_name"])
            for str_key in (
                "content_type",
                "section_path",
                "citation_location",
                "structure_version",
                "workspace_id",
                "collection_id",
                "scope_type",
                "scope_id",
                "conversation_id",
                "version_id",
                "document_type",
            ):
                if meta.get(str_key):
                    item[str_key] = str(meta[str_key])
            for int_key in ("block_index", "table_index", "row_start", "row_end"):
                if meta.get(int_key) is not None:
                    item[int_key] = int(meta[int_key])

            results.append(item)

        return results


def retrieve_bm25_chunks(
    question: str,
    vector_store: VectorStore | None = None,
    index_dir: str | Path = Config.LEXICAL_INDEX_DIR,
    top_k: int | None = None,
    workspace_id: str | None = None,
    collection_id: str | None = None,
    metadata_filters: dict | None = None,
    scope_type: str | None = None,
    scope_id: str | None = None,
) -> dict:
    """Retrieve keyword-matched chunks from the synchronized local BM25S index."""
    clean_question = question.strip() if isinstance(question, str) else ""
    if not clean_question:
        return {
            "success": False,
            "question": "",
            "results": [],
            "index_rebuilt": False,
            "warnings": [],
            "error": "Question cannot be empty.",
        }

    k = top_k if top_k is not None else Config.BM25_CANDIDATE_K
    try:
        store = vector_store or VectorStore()
        if store.count() == 0:
            return {
                "success": True,
                "question": clean_question,
                "results": [],
                "index_rebuilt": False,
                "warnings": [
                    "The knowledge library is currently empty. Index documents before asking questions."
                ],
                "error": None,
            }

        lexical = LexicalIndex(index_dir=index_dir)
        rebuilt = lexical.sync_with_store(store)
        results = lexical.search(
            clean_question,
            top_k=k,
            workspace_id=workspace_id,
            collection_id=collection_id,
            metadata_filters=metadata_filters,
            scope_type=scope_type,
            scope_id=scope_id,
        )
        return {
            "success": True,
            "question": clean_question,
            "results": results,
            "index_rebuilt": rebuilt,
            "warnings": [],
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "question": clean_question,
            "results": [],
            "index_rebuilt": False,
            "warnings": [],
            "error": f"Lexical BM25 retrieval failed: {exc}",
        }
