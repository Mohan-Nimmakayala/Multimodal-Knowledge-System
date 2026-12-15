from pathlib import Path

from src.services.library_service import _save_manifest
from src.services.source_preview_service import resolve_source_file


def test_resolve_source_file_distinguishes_duplicate_filenames_by_file_id(tmp_path):
    up_dir = tmp_path / "uploads"
    up_dir.mkdir()
    manifest_path = tmp_path / "manifest.json"

    f1 = up_dir / "id1_report.txt"
    f2 = up_dir / "id2_report.txt"
    f1.write_text("First report", encoding="utf-8")
    f2.write_text("Second report", encoding="utf-8")

    _save_manifest(
        manifest_path,
        {
            "documents": {
                "id1": {
                    "file_id": "id1",
                    "file_name": "report.txt",
                    "file_type": "txt",
                    "content_sha256": "aaa",
                    "stored_path": str(f1),
                },
                "id2": {
                    "file_id": "id2",
                    "file_name": "report.txt",
                    "file_type": "txt",
                    "content_sha256": "bbb",
                    "stored_path": str(f2),
                },
            }
        },
    )

    r1 = resolve_source_file({"file_id": "id1", "file_name": "report.txt"}, upload_dir=up_dir, manifest_path=manifest_path)
    r2 = resolve_source_file({"file_id": "id2", "file_name": "report.txt"}, upload_dir=up_dir, manifest_path=manifest_path)

    assert r1["success"] is True and r1["file_path"] == f1.resolve()
    assert r2["success"] is True and r2["file_path"] == f2.resolve()


def test_resolve_source_file_blocks_traversal_and_handles_missing_and_legacy(tmp_path):
    up_dir = tmp_path / "uploads"
    up_dir.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"

    _save_manifest(
        manifest_path,
        {
            "documents": {
                "evil": {
                    "file_id": "evil",
                    "file_name": "secret.txt",
                    "stored_path": str(outside),
                },
                "missing": {
                    "file_id": "missing",
                    "file_name": "gone.pdf",
                    "stored_path": str(up_dir / "missing_gone.pdf"),
                },
                "badext": {
                    "file_id": "badext",
                    "file_name": "script.exe",
                    "stored_path": str(up_dir / "bad.exe"),
                },
            }
        },
    )
    (up_dir / "bad.exe").write_bytes(b"MZ")

    assert resolve_source_file({"file_id": "evil", "file_name": "secret.txt"}, upload_dir=up_dir, manifest_path=manifest_path)["status"] == "unsafe_path"
    assert resolve_source_file({"file_id": "missing", "file_name": "gone.pdf"}, upload_dir=up_dir, manifest_path=manifest_path)["status"] == "missing_file"
    assert resolve_source_file({"file_id": "badext", "file_name": "script.exe"}, upload_dir=up_dir, manifest_path=manifest_path)["status"] == "unsupported_format"
    assert resolve_source_file({"file_id": "deleted", "file_name": "old.pdf"}, upload_dir=up_dir, manifest_path=manifest_path)["status"] == "not_found"
    assert resolve_source_file({"file_name": "legacy.pdf"}, upload_dir=up_dir, manifest_path=manifest_path)["status"] == "legacy_no_file_id"
