"""Keep chunk vectors in FAISS and find the chunks closest to a question."""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from document_processing.pdf_loader import load_pdf
from document_processing.text_splitter import Chunk, split_pages
from retrieval.embeddings import embed_texts


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity: higher means closer


class VectorStore:
    """An in-memory store. Its contents are lost when the program ends."""

    def __init__(self, embed: Callable[[list[str]], np.ndarray] = embed_texts):
        self.embed = embed  # tests pass in a fake
        self.chunks: list[Chunk] = []
        self.index = None  # created once we know the vector size

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self.embed([chunk.text for chunk in chunks])
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks.extend(chunks)  # same order as the vectors

    def search(self, question: str, top_k: int = 5) -> list[SearchResult]:
        """Return up to top_k results, best first."""
        if not question.strip():
            raise ValueError("The question is empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.index is None:
            return []
        scores, positions = self.index.search(
            self.embed([question]), min(top_k, len(self.chunks)))
        return [SearchResult(self.chunks[position], float(score))
                for score, position in zip(scores[0], positions[0])]


if __name__ == "__main__":
    # Usage: python -m retrieval.vector_store "C:\folder" "your question"
    store = VectorStore()
    for path in sorted(Path(sys.argv[1]).glob("*.pdf")):
        store.add(split_pages(load_pdf(path.read_bytes(), path.name)))
    print(f"Stored {len(store.chunks)} chunks")

    for result in store.search(sys.argv[2]):
        chunk = result.chunk
        preview = " ".join(chunk.text.split())[:200]
        print(f"\n{result.score:.2f} | {chunk.filename} | "
              f"page {chunk.page_number}\n{preview}")