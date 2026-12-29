"""Extract clean text from a PDF, one page at a time."""

import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pymupdf

MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MB, to protect memory

# Stop the PDF engine printing its own warnings; we raise clear errors instead
pymupdf.TOOLS.mupdf_display_errors(False)


class PDFLoadError(ValueError):
    """The file cannot be used. The message is safe to show to a user."""


@dataclass(frozen=True)
class Page:
    text: str
    filename: str
    page_number: int  # position in the PDF, starting at 1


def clean_text(text: str) -> str:
    """Tidy extracted text while keeping line breaks for the splitter."""
    text = unicodedata.normalize("NFKC", text)  # e.g. the "fi" ligature -> fi
    text = text.replace("\x00", "")
    # Rejoin words split across lines: "retrie-\nval" -> "retrieval"
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def load_pdf(data: bytes, filename: str) -> list[Page]:
    """Return the pages that contain text. Raise PDFLoadError otherwise."""
    if not data:
        raise PDFLoadError(f"{filename}: the file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise PDFLoadError(f"{filename}: the file is larger than 50 MB.")
    if b"%PDF-" not in data[:1024]:
        raise PDFLoadError(f"{filename}: this is not a PDF file.")

    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass:
                raise PDFLoadError(f"{filename}: the PDF needs a password.")
            if document.page_count == 0:
                raise PDFLoadError(f"{filename}: no readable pages were found.")

            pages = []
            # start=1 keeps real page positions, even when a page is skipped
            for number, pdf_page in enumerate(document, start=1):
                text = clean_text(pdf_page.get_text())
                if text:
                    pages.append(Page(text, filename, number))
    except PDFLoadError:
        raise
    except Exception as error:
        raise PDFLoadError(
            f"{filename}: the PDF is damaged and cannot be read.") from error

    if not pages:
        raise PDFLoadError(
            f"{filename}: no selectable text. It may be a scanned PDF, "
            "and OCR is not supported.")
    return pages


if __name__ == "__main__":
    # Usage: python -m document_processing.pdf_loader "C:\path\to\folder"
    for path in sorted(Path(sys.argv[1]).glob("*.pdf")):
        try:
            pages = load_pdf(path.read_bytes(), path.name)
        except PDFLoadError as error:
            print(f"FAILED  {error}")
            continue
        characters = sum(len(page.text) for page in pages)
        print(f"OK  {len(pages):>3} pages  {characters:>7} chars  {path.name}")