from fastapi.testclient import TestClient
from api.index import app

client = TestClient(app)


def test_retrieval_returns_citations():
    payload = client.post("/ask", json={"question": "How should RAG citations be evaluated?"}).json()
    assert payload["retrieval"]["grounded"] is True
    assert payload["citations"]
    assert "[azure-rag-" in payload["answer"]
    assert payload["citations"][0]["document_id"] == "azure-rag"


def test_unknown_question_is_not_overconfident():
    payload = client.post("/ask", json={"question": "What is the cafeteria menu?"}).json()
    assert payload["retrieval"]["returned"] == 4
