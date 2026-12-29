import numpy as np
import pytest

from retrieval.embeddings import count_truncated, embed_texts


class FakeModel:
    """Stands in for the real model, so tests need no download."""

    max_seq_length = 5

    def encode(self, texts, **options):
        self.options = options
        return np.ones((len(texts), 3))

    def tokenizer(self, text):
        return {"input_ids": text.split()}


def test_returns_one_float32_vector_per_text():
    model = FakeModel()

    vectors = embed_texts(["a", "b"], model=model)

    assert vectors.shape == (2, 3)
    assert vectors.dtype == np.float32
    assert model.options["normalize_embeddings"] is True


def test_empty_input_raises():
    with pytest.raises(ValueError):
        embed_texts([], model=FakeModel())


def test_counts_texts_longer_than_the_limit():
    texts = ["one two", "1 2 3 4 5 6"]

    assert count_truncated(texts, model=FakeModel()) == 1