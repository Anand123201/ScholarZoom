from unittest.mock import MagicMock

import pymupdf
import pytest

from document_processing.pdf_loader import PDFLoadError
from document_processing.text_splitter import Chunk
from retrieval.library import Library


def make_pdf(text):
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), text)
        return document.tobytes()


def one_chunk_per_page(pages):
    return [Chunk(p.text, p.filename, p.page_number, i)
            for i, p in enumerate(pages)]


def make_library():
    return Library(store=MagicMock(), split=one_chunk_per_page)


def test_new_paper_is_indexed_and_counted():
    library = make_library()

    paper, is_new = library.add(make_pdf("hello"), "a.pdf")

    assert is_new
    assert (paper.filename, paper.pages, paper.chunks) == ("a.pdf", 1, 1)
    library.store.add.assert_called_once()


def test_renamed_duplicate_is_not_indexed_again():
    library = make_library()
    data = make_pdf("hello")
    library.add(data, "a.pdf")

    paper, is_new = library.add(data, "copy.pdf")

    assert not is_new
    assert paper.filename == "a.pdf"
    library.store.add.assert_called_once()


def test_bad_file_is_not_stored():
    library = make_library()

    with pytest.raises(PDFLoadError):
        library.add(b"not a pdf", "bad.pdf")

    assert library.papers == {}
    library.store.add.assert_not_called()