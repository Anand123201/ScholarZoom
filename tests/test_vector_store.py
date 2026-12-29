import numpy as np
import pytest

from document_processing.text_splitter import Chunk
from retrieval.vector_store import VectorStore

# Hand-picked vectors of length 1, so we know which should be closest
VECTORS = {"cats": [1.0, 0.0], "dogs": [0.0, 1.0], "kittens": [0.8, 0.6]}


def fake_embed(texts):
    return np.array([VECTORS[text] for text in texts], dtype="float32")


def make_store():
    store = VectorStore(embed=fake_embed)
    store.add([Chunk("dogs", "d.pdf", 2, 0), Chunk("cats", "c.pdf", 7, 0)])
    return store


def test_closest_chunk_comes_first_with_its_source():
    best = make_store().search("kittens", top_k=1)[0]

    assert (best.chunk.filename, best.chunk.page_number) == ("c.pdf", 7)
    assert best.score == pytest.approx(0.8)


def test_top_k_larger_than_store_returns_everything():
    assert len(make_store().search("cats", top_k=10)) == 2


def test_empty_store_returns_nothing():
    assert VectorStore(embed=fake_embed).search("cats") == []


def test_blank_question_is_rejected():
    with pytest.raises(ValueError):
        make_store().search("   ")