from document_processing.pdf_loader import Page
from document_processing.text_splitter import split_pages

# 300 unique words, so any repeated word must come from overlap
LONG_TEXT = " ".join(f"word{number}" for number in range(300))


def split_by_characters(pages, *sizes):
    """Measure with len, so these tests never load the real model."""
    return split_pages(pages, *sizes, length_function=len)


def test_chunks_respect_the_size_limit_and_keep_all_words():
    chunks = split_by_characters([Page(LONG_TEXT, "a.pdf", 1)], 200, 40)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    found = {word for chunk in chunks for word in chunk.text.split()}
    assert found == set(LONG_TEXT.split())


def test_neighbouring_chunks_overlap():
    chunks = split_by_characters([Page(LONG_TEXT, "a.pdf", 1)], 200, 40)

    for first, second in zip(chunks, chunks[1:]):
        assert set(first.text.split()) & set(second.text.split())


def test_metadata_is_kept_and_chunks_do_not_cross_pages():
    pages = [Page("alpha text", "a.pdf", 1), Page("beta text", "a.pdf", 3)]

    chunks = split_by_characters(pages)

    assert [(c.text, c.page_number, c.chunk_index) for c in chunks] == [
        ("alpha text", 1, 0), ("beta text", 3, 1)]
    assert all(chunk.filename == "a.pdf" for chunk in chunks)


def test_no_pages_gives_no_chunks():
    assert split_by_characters([]) == []


def test_size_is_measured_by_the_length_function():
    def count_words(text):
        return len(text.split())

    chunks = split_pages([Page(LONG_TEXT, "a.pdf", 1)], 5, 1,
                         length_function=count_words)

    assert all(count_words(chunk.text) <= 5 for chunk in chunks)