from pathlib import Path

import chromadb

from config import Config


class VectorStore:
    """Persistent local ChromaDB vector store for document chunks."""

    def __init__(
        self,
        persist_dir: str | Path = Config.CHROMA_PERSIST_DIR,
        collection_name: str = Config.CHROMA_COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        try:
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize ChromaDB collection '{self.collection_name}': {exc}"
            ) from exc

    def get_embedding_metadata(self) -> dict:
        """Return persisted embedding metadata from ChromaDB collection metadata."""
        raw = self.collection.metadata or {}
        if "embedding_provider" not in raw:
            return {}
        return {
            "embedding_provider": str(raw.get("embedding_provider", "")),
            "embedding_model": str(raw.get("embedding_model", "")),
            "embedding_dimensions": int(raw.get("embedding_dimensions", 0)),
            "embedding_config_version": str(raw.get("embedding_config_version", "")),
        }

    def ensure_embedding_compatible(self, expected_spec: dict | None = None) -> dict:
        """Verify stored collection vectors match the active embedding provider/model/dimensions."""
        spec = expected_spec or Config.get_embedding_spec()
        exp_provider = str(spec["embedding_provider"])
        exp_model = str(spec["embedding_model"])
        exp_dims = int(spec["embedding_dimensions"])
        exp_version = str(spec["embedding_config_version"])

        stored = self.get_embedding_metadata()
        total = self.count()

        if stored:
            if (
                stored["embedding_provider"] != exp_provider
                or stored["embedding_model"] != exp_model
                or stored["embedding_dimensions"] != exp_dims
                or stored["embedding_config_version"] != exp_version
            ):
                raise ValueError(
                    f"Embedding index incompatibility for collection '{self.collection_name}': "
                    f"index uses {stored['embedding_provider']}/{stored['embedding_model']} "
                    f"({stored['embedding_dimensions']}d, {stored['embedding_config_version']}), "
                    f"but runtime is configured for {exp_provider}/{exp_model} "
                    f"({exp_dims}d, {exp_version}). Use a fresh collection/data directory or re-index."
                )
            return stored

        if total > 0:
            # Legacy non-empty collection without explicit embedding metadata (pre-Phase 2 local MiniLM).
            if exp_provider != "local":
                raise ValueError(
                    f"Embedding index incompatibility for collection '{self.collection_name}': "
                    f"existing non-empty legacy index has no embedding metadata (assumed local), "
                    f"cannot mix with '{exp_provider}/{exp_model}' ({exp_dims}d). "
                    f"Use a fresh collection/data directory or re-index."
                )
            return {}

        new_meta = {
            "embedding_provider": exp_provider,
            "embedding_model": exp_model,
            "embedding_dimensions": exp_dims,
            "embedding_config_version": exp_version,
        }
        try:
            self.collection.modify(metadata=new_meta)
        except Exception:
            # Collection is empty, so recreate with immutable hnsw:space + embedding metadata
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine", **new_meta},
            )
        return dict(new_meta)

    def upsert_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
        file_id: str | None = None,
        version_id: str | None = None,
    ) -> int:
        """Store or replace chunk documents, embeddings, and metadata in ChromaDB."""
        if not chunks and not embeddings:
            return 0

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        ids = [chunk["id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate chunk IDs detected in upsert batch.")

        try:
            existing_ids: set[str] = set()
            if file_id and version_id:
                existing = self.collection.get(
                    where={"$and": [{"file_id": file_id}, {"version_id": version_id}]},
                    include=[],
                )
                existing_ids = set(existing.get("ids") or [])
            elif file_id:
                existing = self.collection.get(where={"file_id": file_id}, include=[])
                existing_ids = set(existing.get("ids") or [])

            # Upsert new/updated chunks first so a write failure preserves the prior index
            self.collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            stale_ids = list(existing_ids - set(ids))
            if stale_ids:
                self.collection.delete(ids=stale_ids)
        except Exception as exc:
            raise RuntimeError(f"Failed to store chunks in ChromaDB: {exc}") from exc

        return len(ids)

    def query_similar(
        self,
        query_embedding: list[float],
        top_k: int = Config.RETRIEVAL_TOP_K,
        where: dict | None = None,
    ) -> dict:
        """Query the collection for the top-k most similar chunks, optionally filtered by metadata."""
        total = self.count()
        if total == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        if where:
            eligible = self.collection.get(where=where, include=[])
            eligible_count = len(eligible.get("ids") or [])
            if eligible_count == 0:
                return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
            n_results = max(1, min(int(top_k), eligible_count))
            return self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where,
                include=["documents", "metadatas", "distances"],
            )

        n_results = max(1, min(int(top_k), total))
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

    def get_by_ids(self, ids: list[str]) -> dict:
        """Retrieve stored records by their chunk IDs for verification."""
        if not ids:
            return {"ids": [], "documents": [], "metadatas": [], "embeddings": []}
        return self.collection.get(
            ids=ids,
            include=["documents", "metadatas", "embeddings"],
        )

    def get_by_file_id(self, file_id: str) -> dict:
        """Retrieve all stored records associated with a specific file_id."""
        return self.collection.get(
            where={"file_id": file_id},
            include=["documents", "metadatas"],
        )

    def count(self) -> int:
        """Return total number of stored chunk vectors in the collection."""
        return int(self.collection.count())

    def list_all_records(self) -> dict:
        """Return all stored record IDs and metadata without loading embedding vectors."""
        if self.count() == 0:
            return {"ids": [], "metadatas": []}
        return self.collection.get(include=["metadatas"])

    def delete_by_file_id(self, file_id: str) -> int:
        """Delete all vector records belonging to a specific file_id."""
        if not file_id:
            return 0
        existing = self.collection.get(where={"file_id": file_id}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0
        self.collection.delete(ids=ids)
        return len(ids)

    def reset_collection(self) -> int:
        """Remove all records from the collection by recreating it cleanly."""
        removed = self.count()
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return removed
