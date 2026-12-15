from src.ingestion.txt_extractor import extract_txt_text

STRUCTURED_TXT = """# Service Ports & Utilities

Plain introductory paragraph about internal services.

## Service Registry

| Service | Port | Protocol |
|---|---|---|
| Ingestion Worker | 8085 | gRPC |
| Query Gateway | 8080 | HTTP |

- Preserve ConcurrentModificationException identifiers
- Preserve java.util.Map references

## Retry Helper

```python
def compute_backoff_seconds(attempt: int, max_delay: int = 30) -> int:
    return min(max_delay, 2 ** attempt)
```
"""


def test_txt_extracts_headings_tables_lists_code_and_identifiers():
    res = extract_txt_text("structured_notes.txt", STRUCTURED_TXT.encode("utf-8"))
    assert res["success"] is True
    assert res["metadata"]["heading_count"] == 3
    assert res["metadata"]["table_count"] == 1
    assert res["metadata"]["code_count"] == 1

    blocks = res["content_units"][0]["metadata"]["structured_blocks"]
    types = [b["content_type"] for b in blocks]
    assert types == ["heading", "paragraph", "heading", "table", "list_item", "heading", "code"]

    table_blk = blocks[3]
    assert table_blk["section_path"] == "Service Ports & Utilities > Service Registry"
    assert "Port: 8085" in table_blk["text"]

    code_blk = blocks[6]
    assert "    return min(max_delay, 2 ** attempt)" in code_blk["text"]
    assert "ConcurrentModificationException" in blocks[4]["text"]
