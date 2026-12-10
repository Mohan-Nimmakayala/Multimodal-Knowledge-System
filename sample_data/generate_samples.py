from pathlib import Path

import docx
import pymupdf
from PIL import Image, ImageDraw, ImageFont

SAMPLE_DIR = Path(__file__).resolve().parent


def _get_ocr_font(size: int = 34) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a clean, high-legibility font for synthetic OCR test images."""
    for candidate in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default(size=size)


def create_sample_pdf() -> Path:
    path = SAMPLE_DIR / "sample_policy.pdf"
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "NxtWise Demo Policy Document\n\n"
        "Section 1: Application Requirements\n"
        "All internship applicants must submit a valid government ID, "
        "an updated academic transcript, and a signed onboarding form.",
        fontsize=12,
    )

    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "Section 2: Submission Deadlines\n"
        "Completed onboarding packets are due within five business days "
        "of receiving the official offer letter.",
        fontsize=12,
    )

    doc.save(path)
    doc.close()
    return path


def create_sample_docx() -> Path:
    path = SAMPLE_DIR / "sample_guide.docx"
    document = docx.Document()
    document.add_paragraph("Internship Equipment Setup Guide")
    document.add_paragraph(
        "New team members should install Python 3.12 and verify Git access "
        "before cloning the project repository."
    )
    document.add_paragraph(
        "All credentials must remain in a local .env file and must never "
        "be committed to version control."
    )
    document.save(path)
    return path


def create_sample_txt() -> Path:
    path = SAMPLE_DIR / "sample_notes.txt"
    content = (
        "Project 5 Knowledge Notes\n\n"
        "The Multimodal Knowledge Intelligence System supports PDF, DOCX, TXT, "
        "PNG, and JPG files in its MVP release.\n\n"
        "Retrieval-only fallback mode activates automatically whenever no LLM "
        "API credentials are configured."
    )
    path.write_text(content, encoding="utf-8")
    return path


def create_sample_image(filename: str, lines: list[str], image_format: str) -> Path:
    path = SAMPLE_DIR / filename
    img = Image.new("RGB", (1100, 320), color="white")
    draw = ImageDraw.Draw(img)
    font = _get_ocr_font(34)

    y = 45
    for line in lines:
        draw.text((45, y), line, fill="black", font=font)
        y += 65

    img.save(path, format=image_format)
    return path


def main() -> None:
    create_sample_pdf()
    create_sample_docx()
    create_sample_txt()
    create_sample_image(
        "sample_notice.png",
        [
            "OFFICE NOTICE: LIBRARY HOURS",
            "Monday to Friday: 09:00 AM - 06:00 PM",
            "Badge access is required after 05:00 PM.",
        ],
        "PNG",
    )
    create_sample_image(
        "sample_notice.jpg",
        [
            "SECURITY CHECKLIST",
            "1. Store API keys in local environment files.",
            "2. Never upload confidential client documents.",
        ],
        "JPEG",
    )
    print("Generated all synthetic Stage 02 sample files in", SAMPLE_DIR)


if __name__ == "__main__":
    main()
