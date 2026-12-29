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
    
def test_count_tokens_leaves_out_special_tokens():
    from unittest.mock import MagicMock

    from retrieval.embeddings import count_tokens

    model = MagicMock()
    model.tokenizer.return_value = {"input_ids": [1, 2, 3]}

    assert count_tokens("x", model=model) == 3
    model.tokenizer.assert_called_once_with(
        "x", add_special_tokens=False, verbose=False)