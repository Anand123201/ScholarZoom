from unittest.mock import MagicMock

from document_processing.text_splitter import Chunk
from llm.provider_manager import GenerationResult
from retrieval.qa import NOT_FOUND, answer_question, build_prompt
from retrieval.vector_store import SearchResult

RESULTS = [
    SearchResult(Chunk("Water is 14 per cent.", "a.pdf", 13, 0), 0.8),
    SearchResult(Chunk("Electricity is 37 per cent.", "b.pdf", 2, 1), 0.7),
]


def run(reply, results=RESULTS):
    """Answer a question with a fake store and a fake LLM."""
    store, manager = MagicMock(), MagicMock()
    store.search.return_value = results
    manager.generate.return_value = GenerationResult(reply, "gemini")
    return answer_question("What emits most?", store, manager), manager


def test_prompt_contains_numbered_sources_and_question():
    prompt = build_prompt("What emits most?", RESULTS)

    assert "[S1] a.pdf, page 13\nWater is 14 per cent." in prompt
    assert "[S2] b.pdf, page 2" in prompt
    assert prompt.endswith("QUESTION: What emits most?")


def test_only_cited_sources_are_returned():
    # [1] is a paper's own reference number, not one of our labels
    answer, _ = run("As noted [1], electricity leads [S2].")

    assert list(answer.sources) == [2]
    assert answer.sources[2].chunk.filename == "b.pdf"


def test_invented_citation_is_flagged():
    answer, _ = run("Electricity leads [S2, S9].")

    assert list(answer.sources) == [2]
    assert answer.unknown_citations == (9,)


def test_no_results_means_no_llm_call():
    answer, manager = run("unused", results=[])

    assert answer.text == NOT_FOUND
    manager.generate.assert_not_called()