from src.processing.text_cleaner import clean_text


def test_clean_text_normalizes_whitespace_and_newlines():
    raw = "Line   one\t\twith   spaces.\r\n\r\n\r\nLine\t two\rLine three.   "
    cleaned = clean_text(raw)
    assert cleaned == "Line one with spaces.\n\nLine two\nLine three."


def test_clean_text_preserves_paragraphs_case_punctuation_and_numbers():
    raw = (
        "Section 1: Policy & Compliance (2026-12-09)\n\n"
        "The reimbursement cap is $1,250.50 (15% max) for end-to-end testing."
    )
    cleaned = clean_text(raw)
    assert "Section 1: Policy & Compliance (2026-12-09)" in cleaned
    assert "$1,250.50 (15% max)" in cleaned
    assert "end-to-end" in cleaned
    assert "\n\n" in cleaned


def test_clean_text_handles_empty_and_whitespace_only():
    assert clean_text("") == ""
    assert clean_text("   \n\t\r\n  ") == ""
    assert clean_text(None) == ""
