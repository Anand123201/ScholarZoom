import pymupdf
import pytest

from document_processing.pdf_loader import PDFLoadError, clean_text, load_pdf


def make_pdf(page_texts, **save_options):
    """Build a small PDF in memory. An empty string makes a blank page."""
    with pymupdf.open() as document:
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        return document.tobytes(**save_options)


def test_extracts_text_with_filename_and_page_numbers():
    pages = load_pdf(make_pdf(["first page", "", "third page"]), "a.pdf")

    assert [page.page_number for page in pages] == [1, 3]
    assert pages[0].text == "first page"
    assert pages[1].filename == "a.pdf"


@pytest.mark.parametrize("data, message", [
    (b"", "empty"),
    (b"hello", "not a PDF"),
    (b"%PDF-1.7 broken", "damaged|no readable pages"),
])
def test_rejects_bad_files(data, message):
    with pytest.raises(PDFLoadError, match=message):
        load_pdf(data, "bad.pdf")


def test_rejects_pdf_without_text():
    with pytest.raises(PDFLoadError, match="scanned"):
        load_pdf(make_pdf(["", ""]), "blank.pdf")


def test_rejects_password_protected_pdf():
    data = make_pdf(["secret"], encryption=pymupdf.PDF_ENCRYPT_AES_256,
                    owner_pw="owner", user_pw="user")
    with pytest.raises(PDFLoadError, match="password"):
        load_pdf(data, "locked.pdf")


def test_clean_text_rejoins_words_and_spaces():
    assert clean_text("retrie-\nval   works\n\n\n\nwell") == (
        "retrieval works\n\nwell")