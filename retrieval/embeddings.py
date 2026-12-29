"""Turn text into embeddings with a free model that runs on your computer."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_model():
    """Load the model once and reuse it. The first run downloads it."""
    # Imported here because it is slow, and the tests don't need it
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, device="cpu")


def embed_texts(texts: list[str], model=None) -> np.ndarray:
    """Return one vector of length 1 per text, as a 2D array."""
    if not texts:
        raise ValueError("No texts to embed")
    if model is None:  # tests pass in a fake model
        model = get_model()
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vectors, dtype="float32")

def count_tokens(text: str, model=None) -> int:
    """Count a text's tokens, without the 2 special tokens the model adds."""
    if model is None:
        model = get_model()
    # verbose=False: we often measure long text on purpose, so don't warn
    return len(model.tokenizer(text, add_special_tokens=False,
                               verbose=False)["input_ids"])
def count_truncated(texts: list[str], model=None) -> int:
    """Count texts too long for the model, whose endings it would ignore."""
    if model is None:
        model = get_model()
    return sum(len(model.tokenizer(text)["input_ids"]) > model.max_seq_length
               for text in texts)


if __name__ == "__main__":
    # Usage: python -m retrieval.embeddings "C:\path\paper.pdf"
    from document_processing.pdf_loader import load_pdf
    from document_processing.text_splitter import split_pages

    path = Path(sys.argv[1])
    chunks = split_pages(load_pdf(path.read_bytes(), path.name))
    texts = [chunk.text for chunk in chunks]
    vectors = embed_texts(texts)
    print(f"shape: {vectors.shape}")
    print(f"chunks cut off by the model: {count_truncated(texts)}")

    question = "How is BERT pre-trained?"
    scores = vectors @ embed_texts([question])[0]  # cosine similarity
    best = int(scores.argmax())
    print(f"\nBest match: page {chunks[best].page_number}, "
          f"score {scores[best]:.2f}\n{texts[best][:300]}")