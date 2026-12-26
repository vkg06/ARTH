import json

import pytest
from fastapi.testclient import TestClient

from app import llm, main, pipeline
from app.ingest import build_chunks, clean_line, signature
from app.retriever import Retriever


@pytest.fixture(scope="module")
def retriever():
    return Retriever(backend="none")


def test_rupee_and_markdown_are_cleaned():
    assert clean_line("(cid:127) minimum **n1,000** only") == "- minimum ₹1,000 only"


def test_dedupe_keeps_different_values():
    assert signature("Clause PL-REG-001 fee is 3%") != signature("Clause PL-REG-002 fee is 2%")
    assert signature("x [Reference: PL-REG-001]") == signature("x [Reference: PL-REG-002]")


def test_all_documents_and_tables_are_loaded():
    chunks = build_chunks()
    assert len({c.source for c in chunks}) == 6
    assert any("Senior Citizen Rate (60+ yrs): 8.00% p.a." in c.text for c in chunks)


def test_retrieval_finds_the_right_document(retriever):
    hits = retriever.search("personal loan foreclosure charge")
    assert hits[0].chunk.source == "sample_5.pdf"


def test_off_topic_question_never_reaches_the_llm(retriever, monkeypatch):
    monkeypatch.setattr(llm, "answer", lambda *a: pytest.fail("LLM must not be called"))
    result = pipeline.ask(retriever, "Who painted the Mona Lisa?")
    assert result["sources"] == [] and result["answer"] == pipeline.NOT_FOUND


def test_citations_come_from_retrieved_chunks(retriever, monkeypatch):
    reply = {"answerable": True, "answer": "3% plus 18% GST", "used": [1, 99]}
    monkeypatch.setattr(llm, "_generate", lambda *a, **k: json.dumps(reply))
    result = pipeline.ask(retriever, "What is the personal loan foreclosure charge?")
    assert len(result["sources"]) == 1 and result["sources"][0]["document"] == "sample_5.pdf"


def test_invented_numbers_are_flagged():
    assert llm.unsupported_numbers("The fee is 4%", "The fee is 3%") == [4.0]


def test_api_validation_and_missing_key(monkeypatch):
    monkeypatch.setattr(main.config, "EMBEDDING_BACKEND", "none")
    monkeypatch.setattr(llm.config, "GEMINI_API_KEY", "")
    with TestClient(main.app) as client:
        assert client.get("/api/health").json()["chunks"] > 0
        assert client.post("/api/chat", json={"question": "   "}).status_code == 422
        response = client.post("/api/chat", json={"question": "What is the UPI daily limit?"})
        assert response.status_code == 503
