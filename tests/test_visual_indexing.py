from pathlib import Path
from unittest.mock import patch

import pytest

from config import Config
from src.indexing.embedding_service import EmbeddingService
from src.indexing.vector_store import VectorStore
from src.services.library_service import (
    remove_document,
    reset_library,
    upload_and_index_file,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.fixture(scope="module")
def shared_embedder():
    return EmbeddingService()


def test_multimodal_image_indexing_stores_ocr_and_vision_under_same_file_id(
    tmp_path, monkeypatch, shared_embedder
):
    monkeypatch.setattr(Config, "ENABLE_IMAGE_VISION", True)
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="vis_idx")
    upload_dir = tmp_path / "uploads"
    manifest_path = tmp_path / "manifest.json"
    va_dir = tmp_path / "visual_analysis"
    va_dir.mkdir(parents=True, exist_ok=True)
    (va_dir / ".gitkeep").write_text("", encoding="utf-8")

    vision_mock = {
        "success": True,
        "image_name": "sample_notice.png",
        "image_summary": "Notice board showing library hours.",
        "title": "LIBRARY HOURS",
        "regions": [],
        "visible_text": ["LIBRARY HOURS"],
        "nodes": [],
        "connections": [],
        "flows": [],
        "relationships": [],
        "uncertainties": [],
        "searchable_text": (
            "Diagram Title: LIBRARY HOURS\n\n"
            "Diagram Purpose: Notice board showing library hours and badge access rules."
        ),
        "model": "qwen3.5:4b",
        "warnings": [],
        "error": None,
    }

    png_bytes = (SAMPLE_DIR / "sample_notice.png").read_bytes()
    with patch(
        "src.ingestion.ingestion_pipeline.analyze_image_visuals_routed",
        return_value=vision_mock,
    ):
        res = upload_and_index_file(
            "sample_notice.png",
            png_bytes,
            embedding_service=shared_embedder,
            vector_store=store,
            upload_dir=upload_dir,
            manifest_path=manifest_path,
            visual_analysis_dir=va_dir,
        )

    assert res["success"] is True
    assert res["chunks_created"] == 2
    assert store.count() == 2

    records = store.get_by_file_id(res["file_id"])
    metas = records["metadatas"]
    source_types = {m["source_type"] for m in metas}
    assert source_types == {"image_ocr", "image_visual_analysis"}
    assert all(m["image_name"] == "sample_notice.png" for m in metas)
    assert all("page_number" not in m for m in metas)

    # Re-uploading identical content does not create duplicates
    with patch(
        "src.ingestion.ingestion_pipeline.analyze_image_visuals_routed",
        return_value=vision_mock,
    ):
        dup = upload_and_index_file(
            "sample_notice.png",
            png_bytes,
            embedding_service=shared_embedder,
            vector_store=store,
            upload_dir=upload_dir,
            manifest_path=manifest_path,
            visual_analysis_dir=va_dir,
        )
    assert dup["status"] == "already_exists"
    assert store.count() == 2

    # Sidecar JSON exists and is cleaned up on removal
    sidecar_path = va_dir / f"{res['file_id']}.json"
    assert sidecar_path.is_file()
    del_res = remove_document(
        res["file_id"],
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
    )
    assert del_res["success"] is True
    assert not sidecar_path.exists()
    assert (va_dir / ".gitkeep").is_file()

    # Reset preserves .gitkeep and cleans any remaining sidecars
    reset_res = reset_library(
        vector_store=store,
        upload_dir=upload_dir,
        manifest_path=manifest_path,
        visual_analysis_dir=va_dir,
    )
    assert reset_res["success"] is True
    assert (va_dir / ".gitkeep").is_file()
