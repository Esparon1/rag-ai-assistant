from pathlib import Path

from pypdf import PdfReader


def extract_text_from_pdf(file_path: Path) -> str:
    """Extract text from every readable page of a PDF."""

    reader = PdfReader(file_path)
    extracted_pages: list[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()

        if page_text:
            extracted_pages.append(page_text.strip())

    return "\n\n".join(extracted_pages)