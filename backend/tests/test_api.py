from fastapi.testclient import TestClient
from api import index
from api.index import app

client = TestClient(app)


def test_retrieval_returns_citations(monkeypatch):
    monkeypatch.setattr(index, "synthesize", lambda _question, evidence: f"Citations should be verified [{evidence[0]['id']}].")
    payload = client.post("/ask", json={"question": "How should RAG citations be evaluated?"}).json()
    assert payload["retrieval"]["grounded"] is True
    assert payload["citations"]
    assert "[azure-rag-" in payload["answer"]
    assert payload["citations"][0]["document_id"] == "azure-rag"


def test_unknown_question_is_not_overconfident():
    payload = client.post("/ask", json={"question": "What is the cafeteria menu?"}).json()
    assert payload["retrieval"]["returned"] == 4
    assert payload["answer"] == index.INSUFFICIENT_EVIDENCE


def test_grounded_question_requires_mistral_configuration(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    response = client.post("/ask", json={"question": "How should RAG citations be evaluated?"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "MISTRAL_NOT_CONFIGURED"
