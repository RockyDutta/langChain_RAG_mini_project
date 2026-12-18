import pytest
from src.config import config
from src.rag.chain import build_rag_chain, RagService
from src.rag.models import RagResult
from src.rag.ingest import run_ingest
from src.llm_factory import get_llm

@pytest.fixture(scope="module")
def rag_service():
    return build_rag_chain(settings=config)

def test_rag_service_result_type(rag_service):
    res = rag_service.ask("What is machine learning?")
    assert isinstance(res, RagResult)
    assert "[MOCK LLM]" in res.answer
    assert isinstance(res.sources, list)
    assert len(res.sources) > 0
    assert res.latency_ms > 0
    assert res.standalone_question != ""

    top_source = res.sources[0]
    assert "title" in top_source
    assert "url" in top_source
    assert "chunk_id" in top_source
    assert "snippet" in top_source

def test_source_deduplication(rag_service):
    res = rag_service.ask("What is overfitting in machine learning?")
    # Verify titles in sources are unique
    titles = [s["title"] for s in res.sources]
    assert len(titles) == len(set(titles)), "Sources should be deduplicated per document"

def test_conversational_follow_up(rag_service):
    rag_service.clear_history()
    # Turn 1
    res1 = rag_service.ask("Explain what a vector database is.")
    assert len(rag_service.internal_history) == 2

    # Turn 2
    res2 = rag_service.ask("How does it store embeddings?")
    assert len(rag_service.internal_history) == 4
    assert "vector database" in res2.standalone_question.lower() or "referring to" in res2.standalone_question.lower()

def test_out_of_domain_query(rag_service):
    res = rag_service.ask("How do you bake a delicious strawberry cheesecake?")
    assert "I don't know based on the provided documents" in res.answer

def test_empty_query_validation(rag_service):
    res = rag_service.ask("   ")
    assert "cannot be empty" in res.answer.lower()

def test_ingest_skip_when_exists():
    # Calling ingest without rebuild when index exists should return False (skipped)
    skipped = run_ingest(rebuild=False)
    assert skipped is False

def test_missing_openai_key():
    with pytest.raises(ValueError) as exc:
        get_llm(provider="openai", api_key="")
    assert "OpenAI API key missing" in str(exc.value)

def test_special_characters_in_query(rag_service):
    res = rag_service.ask("What is machine learning?!?! @#$%^&*()_+~`[]{}\\|:;\"'<>,.?/")
    assert isinstance(res, RagResult)
    assert "[MOCK LLM]" in res.answer
    assert len(res.sources) > 0

def test_long_query_handling(rag_service):
    long_q = "What is deep learning? " + ("Explain neural networks in detail. " * 15)
    res = rag_service.ask(long_q)
    assert isinstance(res, RagResult)
    assert "[MOCK LLM]" in res.answer

def test_fifa_out_of_domain(rag_service):
    res = rag_service.ask("Who won the 2018 FIFA World Cup?")
    assert "I don't know based on the provided documents" in res.answer
    assert len(res.sources) == 0
