"""The set of uploaded papers: load, chunk, index and skip duplicates."""

import hashlib
from dataclasses import dataclass

from document_processing.pdf_loader import load_pdf
from document_processing.text_splitter import split_pages
from retrieval.vector_store import VectorStore


@dataclass(frozen=True)
class Paper:
    filename: str
    pages: int  # pages that contain text
    chunks: int


class Library:
    def __init__(self, store=None, split=split_pages):
        self.store = VectorStore() if store is None else store
        self.split = split  # tests pass in a fake
        self.papers: dict[str, Paper] = {}  # file hash -> paper

    def add(self, data: bytes, filename: str) -> tuple[Paper, bool]:
        """Return (paper, is_new). Raises PDFLoadError for unusable files."""
        # Same bytes give the same hash, even if the file was renamed
        digest = hashlib.sha256(data).hexdigest()
        if digest in self.papers:
            return self.papers[digest], False

        pages = load_pdf(data, filename)
        chunks = self.split(pages)
        self.store.add(chunks)
        paper = Paper(filename, len(pages), len(chunks))
        self.papers[digest] = paper
        return paper, True