from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.main import create_app
from config import Config

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (64, 32), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_jpg_bytes() -> bytes:
    img = Image.new("RGB", (64, 32), color=(240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def mock_embedder(monkeypatch):
    class _FakeEmbedder:
        tokenizer = None
        max_seq_length = 256

        def embed_texts(self, texts, batch_size=32):
            return [[0.05] * 384 for _ in texts]

    fake = _FakeEmbedder()
    monkeypatch.setattr(
        "backend.api.dependencies.runtime.EmbeddingService",
        lambda: fake,
    )
    return fake


def _setup_local(monkeypatch, tmp_path: Path) -> Path:
    data_dir = tmp_path / "local_data"
    monkeypatch.setattr(Config, "APP_PROFILE", "local")
    monkeypatch.setattr(Config, "DATA_DIR", data_dir)
    monkeypatch.setattr(Config, "UPLOAD_DIR", data_dir / "uploads")
    monkeypatch.setattr(Config, "DOCUMENT_VERSIONS_DIR", data_dir / "document_versions")
    monkeypatch.setattr(Config, "VISUAL_ANALYSIS_DIR", data_dir / "visual_analysis")
    monkeypatch.setattr(Config, "CHROMA_PERSIST_DIR", data_dir / "vector_store")
    monkeypatch.setattr(Config, "LEXICAL_INDEX_DIR", data_dir / "lexical_index")
    monkeypatch.setattr(Config, "CONVERSATIONS_DIR", data_dir / "conversations")
    monkeypatch.setattr(Config, "WORKSPACE_MANIFEST_PATH", data_dir / "workspace_manifest.json")
    monkeypatch.setattr(Config, "LIBRARY_MANIFEST_PATH", data_dir / "library_manifest.json")
    return data_dir


class TestDocumentUploadAndLibraryAPI:
    def test_empty_library_and_multiformat_upload_without_question(
        self, monkeypatch, tmp_path, mock_embedder
    ):
        _setup_local(monkeypatch, tmp_path)
        # Mock OCR so image upload tests do not depend on external Tesseract binary or Ollama
        monkeypatch.setattr(
            "src.ingestion.ingestion_pipeline.extract_image_text",
            lambda name, b, file_type="png": {
                "success": True,
                "file_name": name,
                "file_type": file_type,
                "extracted_text": f"OCR text from {name}",
                "content_units": [{"text": f"OCR text from {name}", "metadata": {"file_name": name}}],
                "warnings": [],
                "error": None,
            },
        )
        monkeypatch.setattr(Config, "ENABLE_IMAGE_VISION", False)
        monkeypatch.setattr(
            "src.ingestion.ingestion_pipeline.analyze_image_visuals_routed",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Vision must not be called when disabled")),
        )

        app = create_app()
        with TestClient(app) as client:
            ws_id = client.post("/api/workspaces", json={"name": "Default"}).json()["workspace"]["workspace_id"]
            r_empty = client.get(f"/api/documents?workspace_id={ws_id}")
            assert r_empty.status_code == 200
            assert r_empty.json()["documents"] == []
            assert r_empty.json()["total_documents"] == 0
            # Missing both workspace_id and conversation_id -> 400
            assert client.get("/api/documents").status_code == 400

            files = [
                ("files", ("sample_policy.pdf", (SAMPLE_DIR / "sample_policy.pdf").read_bytes(), "application/pdf")),
                ("files", ("sample_guide.docx", (SAMPLE_DIR / "sample_guide.docx").read_bytes(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
                ("files", ("sample_notes.txt", (SAMPLE_DIR / "sample_notes.txt").read_bytes(), "text/plain")),
                ("files", ("notice.png", _make_png_bytes(), "image/png")),
                ("files", ("notice.jpg", _make_jpg_bytes(), "image/jpeg")),
            ]
            r_up = client.post(
                "/api/documents/upload",
                files=files,
                data={"workspace_id": ws_id},
            )
            assert r_up.status_code == 200
            up_body = r_up.json()
            assert up_body["total_files"] == 5
            assert up_body["succeeded"] == 5
            assert up_body["failed"] == 0

            r_list = client.get(f"/api/documents?workspace_id={ws_id}")
            assert r_list.status_code == 200
            assert r_list.json()["total_documents"] == 5
            assert "stored_path" not in r_list.text
            assert str(tmp_path) not in r_list.text

            first_id = up_body["results"][0]["file_id"]
            r_del = client.delete(f"/api/documents/{first_id}?workspace_id={ws_id}")
            assert r_del.status_code == 200
            assert r_del.json()["success"] is True
            assert client.delete(f"/api/documents/{first_id}?workspace_id={ws_id}").status_code == 404
            assert client.delete(f"/api/documents/bad!id?workspace_id={ws_id}").status_code == 400

            r_rst = client.post(f"/api/documents/reset?workspace_id={ws_id}")
            assert r_rst.status_code == 200
            assert r_rst.json()["success"] is True
            assert client.get(f"/api/documents?workspace_id={ws_id}").json()["total_documents"] == 0

    def test_upload_validation_partial_success_and_error_classification(
        self, monkeypatch, tmp_path, mock_embedder
    ):
        _setup_local(monkeypatch, tmp_path)
        monkeypatch.setattr(Config, "MAX_FILE_SIZE_MB", 1)

        app = create_app()
        with TestClient(app) as client:
            ws_id = client.post("/api/workspaces", json={"name": "Partial"}).json()["workspace"]["workspace_id"]
            oversized = b"x" * (1024 * 1024 + 64)
            files = [
                ("files", ("good.txt", b"Valid document text for indexing.", "text/plain")),
                ("files", ("empty.txt", b"", "text/plain")),
                ("files", ("malware.exe", b"MZ...", "application/octet-stream")),
                ("files", ("too_big.txt", oversized, "text/plain")),
                ("files", ("broken.pdf", b"%PDF-1.4\nnot-valid-pdf", "application/pdf")),
            ]
            r_up = client.post(
                "/api/documents/upload",
                files=files,
                data={"workspace_id": ws_id},
            )
            assert r_up.status_code == 200
            body = r_up.json()
            assert body["succeeded"] == 1
            assert body["failed"] == 4
            by_name = {r["file_name"]: r for r in body["results"]}
            assert by_name["good.txt"]["status"] == "indexed"
            assert by_name["empty.txt"]["status"] == "validation_failed"
            assert by_name["malware.exe"]["status"] == "validation_failed"
            assert by_name["too_big.txt"]["status"] == "validation_failed"
            assert by_name["broken.pdf"]["success"] is False

    def test_ocr_and_indexing_failures_reported_clearly(self, monkeypatch, tmp_path, mock_embedder):
        _setup_local(monkeypatch, tmp_path)
        monkeypatch.setattr(
            "src.ingestion.ingestion_pipeline.extract_image_text",
            lambda name, b, file_type="png": {
                "success": False,
                "file_name": name,
                "file_type": file_type,
                "extracted_text": "",
                "content_units": [],
                "warnings": [],
                "error": "OCR failed: blank image",
            },
        )
        app = create_app()
        with TestClient(app) as client:
            ws_id = client.post("/api/workspaces", json={"name": "Validation"}).json()["workspace"]["workspace_id"]
            r_ocr = client.post(
                "/api/documents/upload",
                files=[("files", ("blank.png", _make_png_bytes(), "image/png"))],
                data={"workspace_id": ws_id},
            )
            assert r_ocr.status_code == 200
            assert r_ocr.json()["results"][0]["success"] is False
            assert r_ocr.json()["results"][0]["status"] == "extraction_failed"

        monkeypatch.setattr(
            mock_embedder,
            "embed_texts",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("embedding failure")),
        )
        with TestClient(app) as client:
            ws_id2 = client.post("/api/workspaces", json={"name": "IdxFail"}).json()["workspace"]["workspace_id"]
            r_idx = client.post(
                "/api/documents/upload",
                files=[("files", ("valid.txt", b"Some indexable text.", "text/plain"))],
                data={"workspace_id": ws_id2},
            )
            assert r_idx.status_code == 200
            assert r_idx.json()["results"][0]["success"] is False
            assert r_idx.json()["results"][0]["status"] == "indexing_failed"


class TestSourcePreviewAPI:
    def test_pdf_docx_txt_and_image_previews_and_errors(
        self, monkeypatch, tmp_path, mock_embedder
    ):
        _setup_local(monkeypatch, tmp_path)
        monkeypatch.setattr(
            "src.ingestion.ingestion_pipeline.extract_image_text",
            lambda name, b, file_type="png": {
                "success": True,
                "file_name": name,
                "file_type": file_type,
                "extracted_text": "Image notice text",
                "content_units": [{"text": "Image notice text", "metadata": {"file_name": name}}],
                "warnings": [],
                "error": None,
            },
        )
        app = create_app()
        with TestClient(app) as client:
            ws_id = client.post("/api/workspaces", json={"name": "PreviewWS"}).json()["workspace"]["workspace_id"]
            up = client.post(
                "/api/documents/upload",
                files=[
                    ("files", ("sample_policy.pdf", (SAMPLE_DIR / "sample_policy.pdf").read_bytes(), "application/pdf")),
                    ("files", ("sample_guide.docx", (SAMPLE_DIR / "sample_guide.docx").read_bytes(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
                    ("files", ("sample_notes.txt", (SAMPLE_DIR / "sample_notes.txt").read_bytes(), "text/plain")),
                    ("files", ("notice.png", _make_png_bytes(), "image/png")),
                ],
                data={"workspace_id": ws_id},
            ).json()
            ids = {r["file_name"]: r["file_id"] for r in up["results"]}

            # PDF metadata preview & PNG page render
            r_pdf = client.get(f"/api/sources/preview?file_id={ids['sample_policy.pdf']}&page_number=1&workspace_id={ws_id}")
            assert r_pdf.status_code == 200
            assert r_pdf.json()["file_type"] == "pdf"
            assert r_pdf.json()["page_count"] >= 1
            r_pdf_img = client.get(f"/api/sources/image?file_id={ids['sample_policy.pdf']}&page_number=1&workspace_id={ws_id}")
            assert r_pdf_img.status_code == 200
            assert r_pdf_img.headers["content-type"].startswith("image/png")
            assert len(r_pdf_img.content) > 100

            # Invalid page number -> 400
            assert client.get(f"/api/sources/preview?file_id={ids['sample_policy.pdf']}&page_number=999&workspace_id={ws_id}").status_code == 400
            assert client.get(f"/api/sources/image?file_id={ids['sample_policy.pdf']}&page_number=999&workspace_id={ws_id}").status_code == 400

            # DOCX preview & TXT preview
            r_docx = client.get(f"/api/sources/preview?file_id={ids['sample_guide.docx']}&workspace_id={ws_id}")
            assert r_docx.status_code == 200 and r_docx.json()["file_type"] == "docx"
            r_txt = client.get(f"/api/sources/preview?file_id={ids['sample_notes.txt']}&workspace_id={ws_id}")
            assert r_txt.status_code == 200 and r_txt.json()["file_type"] == "txt"
            assert client.get(f"/api/sources/image?file_id={ids['sample_notes.txt']}&workspace_id={ws_id}").status_code == 400

            # Image metadata preview (no raw bytes) & binary image render
            r_img_meta = client.get(f"/api/sources/preview?file_id={ids['notice.png']}&workspace_id={ws_id}")
            assert r_img_meta.status_code == 200
            assert "image_bytes" not in r_img_meta.json()
            r_img_bin = client.get(f"/api/sources/image?file_id={ids['notice.png']}&workspace_id={ws_id}")
            assert r_img_bin.status_code == 200
            assert r_img_bin.headers["content-type"].startswith("image/png")

            # Missing doc, invalid version, malformed file_id
            assert client.get(f"/api/sources/preview?file_id=missing_id&workspace_id={ws_id}").status_code == 404
            assert client.get(f"/api/sources/preview?file_id={ids['sample_notes.txt']}&version_id=v999&workspace_id={ws_id}").status_code == 404
            assert client.get(f"/api/sources/preview?file_id=../../etc/passwd&workspace_id={ws_id}").status_code == 400


class TestDocumentSessionAndScopeIsolationAPI:
    def test_cross_session_document_list_preview_and_delete_blocked(
        self, monkeypatch, tmp_path, mock_embedder
    ):
        monkeypatch.setattr(Config, "APP_PROFILE", "community_cloud")
        monkeypatch.setattr(Config, "DATA_DIR", tmp_path)
        monkeypatch.setenv("APP_DATA_DIR", str(tmp_path))

        app = create_app()
        with TestClient(app) as c1, TestClient(app) as c2:
            ws1 = c1.post("/api/workspaces", json={"name": "S1"}).json()["workspace"]["workspace_id"]
            ws2 = c2.post("/api/workspaces", json={"name": "S2"}).json()["workspace"]["workspace_id"]
            up1 = c1.post(
                "/api/documents/upload",
                files=[("files", ("secret_note.txt", b"Session 1 private note.", "text/plain"))],
                data={"workspace_id": ws1},
            )
            assert up1.status_code == 200
            fid = up1.json()["results"][0]["file_id"]

            assert c2.get(f"/api/documents?workspace_id={ws2}").json()["documents"] == []
            assert c2.get(f"/api/sources/preview?file_id={fid}&workspace_id={ws2}").status_code == 404
            assert c2.get(f"/api/sources/image?file_id={fid}&workspace_id={ws2}").status_code == 404
            assert c2.delete(f"/api/documents/{fid}?workspace_id={ws2}").status_code == 404

            assert c1.get(f"/api/sources/preview?file_id={fid}&workspace_id={ws1}").status_code == 200

    def test_standalone_conversation_and_workspace_source_access_isolation(
        self, monkeypatch, tmp_path, mock_embedder
    ):
        _setup_local(monkeypatch, tmp_path)
        app = create_app()
        with TestClient(app) as client:
            conv_a = client.post("/api/conversations", json={"title": "Solo A"}).json()["conversation"]["conversation_id"]
            conv_b = client.post("/api/conversations", json={"title": "Solo B"}).json()["conversation"]["conversation_id"]
            ws_1 = client.post("/api/workspaces", json={"name": "WS1"}).json()["workspace"]["workspace_id"]

            up_a = client.post(
                "/api/documents/upload",
                files=[("files", ("a.txt", b"Private to A", "text/plain"))],
                data={"conversation_id": conv_a},
            )
            fid_a = up_a.json()["results"][0]["file_id"]

            up_ws = client.post(
                "/api/documents/upload",
                files=[("files", ("ws.txt", b"Shared in WS1", "text/plain"))],
                data={"workspace_id": ws_1},
            )
            fid_ws = up_ws.json()["results"][0]["file_id"]

            # Solo A sees only a.txt; Solo B sees 0; WS1 sees only ws.txt
            assert [d["file_id"] for d in client.get(f"/api/documents?conversation_id={conv_a}").json()["documents"]] == [fid_a]
            assert client.get(f"/api/documents?conversation_id={conv_b}").json()["documents"] == []
            assert [d["file_id"] for d in client.get(f"/api/documents?workspace_id={ws_1}").json()["documents"]] == [fid_ws]

            # Cross-scope source preview and delete return 403 Forbidden
            assert client.get(f"/api/sources/preview?file_id={fid_a}&conversation_id={conv_b}").status_code == 403
            assert client.get(f"/api/sources/preview?file_id={fid_ws}&conversation_id={conv_a}").status_code == 403
            assert client.delete(f"/api/documents/{fid_a}?conversation_id={conv_b}").status_code == 403
