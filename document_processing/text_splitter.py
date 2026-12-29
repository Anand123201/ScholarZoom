"""Split pages into overlapping chunks that keep their source."""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_processing.pdf_loader import Page, load_pdf
from retrieval.embeddings import count_tokens

CHUNK_SIZE = 220    # maximum tokens in a chunk
CHUNK_OVERLAP = 30  # tokens that neighbouring chunks may share


@dataclass(frozen=True)
class Chunk:
    text: str
    filename: str
    page_number: int
    chunk_index: int  # position within its document, starting at 0


def split_pages(pages: list[Page], chunk_size: int = CHUNK_SIZE,
                chunk_overlap: int = CHUNK_OVERLAP,
                length_function: Callable[[str], int] = count_tokens
                ) -> list[Chunk]:
    """Split the pages of one document. A chunk never crosses a page."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=length_function,  # how size and overlap are measured
        # Tried in order: paragraph, line, sentence, word, character
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",  # a full stop stays with its sentence
    )
    chunks: list[Chunk] = []
    for page in pages:
        for text in splitter.split_text(page.text):
            chunks.append(
                Chunk(text, page.filename, page.page_number, len(chunks)))
    return chunks


if __name__ == "__main__":
    # Usage: python -m document_processing.text_splitter "C:\path\paper.pdf"
    path = Path(sys.argv[1])
    chunks = split_pages(load_pdf(path.read_bytes(), path.name))
    sizes = [count_tokens(chunk.text) for chunk in chunks]
    print(f"{len(chunks)} chunks | tokens: shortest {min(sizes)} | "
          f"longest {max(sizes)} | average {sum(sizes) // len(sizes)}")
    for chunk in chunks[:2]:
        print(f"\n--- chunk {chunk.chunk_index}, page {chunk.page_number} ---")
        print(chunk.text)