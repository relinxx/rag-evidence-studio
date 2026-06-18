import math
import re
from collections import Counter
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="RAG Evidence Studio API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DOCUMENTS = [
    {
        "id": "azure-rag",
        "title": "Designing Reliable Enterprise RAG",
        "category": "Architecture",
        "year": 2026,
        "summary": "Retrieval architecture, hybrid search, reranking, citations, and evaluation for enterprise knowledge systems.",
        "sections": [
            ("Retrieval foundations", "Enterprise retrieval should combine lexical and vector search when documents contain both exact identifiers and semantic language. Hybrid retrieval improves recall, while reranking concentrates the final context on the passages most likely to answer the question."),
            ("Grounding and citations", "A production answer should cite the exact source passage used for each factual claim. Citation coverage can be measured as the percentage of answer claims supported by retrieved evidence. Unsupported claims should be omitted or marked as uncertain."),
            ("Evaluation", "Useful RAG evaluation separates retrieval quality from answer quality. Retrieval metrics include hit rate, reciprocal rank, and context precision. Answer metrics include faithfulness, answer relevance, citation correctness, latency, and cost."),
        ],
    },
    {
        "id": "chunking",
        "title": "Chunking Strategies for Technical Documents",
        "category": "Ingestion",
        "year": 2025,
        "summary": "A practical comparison of fixed, semantic, and hierarchical document chunking.",
        "sections": [
            ("Fixed windows", "Fixed-size chunks are simple and fast but can split a table, procedure, or argument across boundaries. Overlap reduces boundary loss but increases index size and can create redundant retrieval results."),
            ("Semantic chunks", "Semantic chunking follows headings, paragraphs, and topic shifts. It usually produces more coherent evidence for policies and technical documentation, though chunk sizes become less uniform."),
            ("Hierarchical retrieval", "Hierarchical retrieval stores detailed chunks alongside summaries of sections or clusters. Broad questions can retrieve a summary first and then descend into supporting passages, improving coverage for complex documents."),
        ],
    },
    {
        "id": "ocr",
        "title": "OCR Ingestion and Document Quality",
        "category": "Ingestion",
        "year": 2026,
        "summary": "Quality controls for scanned PDFs, OCR confidence, layout recovery, and metadata.",
        "sections": [
            ("OCR confidence", "OCR pipelines should preserve page numbers and record confidence at page or block level. Low-confidence passages can be excluded, flagged for review, or given lower retrieval weight."),
            ("Layout recovery", "Tables, columns, headers, and footnotes require layout-aware extraction. Flattening a multi-column page into one text stream can join unrelated sentences and damage retrieval quality."),
            ("Metadata", "Document title, revision, department, page, and access-control metadata should travel with every chunk. Metadata filters prevent irrelevant or unauthorized evidence from reaching generation."),
        ],
    },
    {
        "id": "agent-safety",
        "title": "Safety Patterns for Tool-Using Agents",
        "category": "Agents",
        "year": 2026,
        "summary": "Approval gates, read-only tools, bounded execution, and traceable agent behavior.",
        "sections": [
            ("Least privilege", "Agents should begin with read-only tools and narrowly scoped data access. Mutating tools should be separated from investigation tools and protected by explicit authorization."),
            ("Approval gates", "High-impact actions should produce a proposed action, evidence, confidence, and rollback plan before requesting human approval. Approval should be recorded separately from execution."),
            ("Observability", "Tool calls, retrieved evidence, latency, errors, and model decisions should be captured in an audit trace. Private chain-of-thought is not required; concise decision summaries and tool evidence are sufficient."),
        ],
    },
    {
        "id": "nl2sql",
        "title": "Guardrails for Natural Language SQL",
        "category": "Data systems",
        "year": 2025,
        "summary": "Schema routing, read-only validation, bounded queries, and explainable execution.",
        "sections": [
            ("Schema routing", "The system should choose a database and a small schema subset before generation. Reducing schema context improves accuracy and prevents the model from inventing tables from unrelated domains."),
            ("Validation", "Generated SQL should be parsed or strongly validated before execution. Production policies commonly allow one bounded SELECT statement and reject mutation keywords, comments, system schemas, unknown tables, and unknown columns."),
            ("Execution", "Database credentials should enforce read-only access independently of application validation. Query timeouts, row limits, parameterization, and audit logs provide additional containment."),
        ],
    },
]

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN_RE.findall(text.lower()) if len(token) > 2]


CHUNKS = [
    {
        "id": f"{document['id']}-{index + 1}",
        "document_id": document["id"],
        "document_title": document["title"],
        "category": document["category"],
        "section": section,
        "text": text,
    }
    for document in DOCUMENTS
    for index, (section, text) in enumerate(document["sections"])
]

DOC_FREQ = Counter()
for chunk in CHUNKS:
    DOC_FREQ.update(set(tokenize(chunk["text"] + " " + chunk["section"])))


def vector(tokens: list[str]) -> dict[str, float]:
    counts = Counter(tokens)
    total = len(tokens) or 1
    return {
        token: (count / total) * (math.log((len(CHUNKS) + 1) / (DOC_FREQ[token] + 1)) + 1)
        for token, count in counts.items()
    }


def similarity(left: dict[str, float], right: dict[str, float]) -> float:
    common = set(left) & set(right)
    dot = sum(left[token] * right[token] for token in common)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0


def retrieve(query: str, limit: int = 4) -> list[dict[str, Any]]:
    query_vector = vector(tokenize(query))
    results = []
    for chunk in CHUNKS:
        lexical = similarity(query_vector, vector(tokenize(chunk["section"] + " " + chunk["text"])))
        exact = sum(0.035 for token in set(tokenize(query)) if token in chunk["text"].lower())
        score = min(0.99, lexical + exact)
        results.append({**chunk, "score": round(score, 3)})
    return sorted(results, key=lambda item: item["score"], reverse=True)[:limit]


def synthesize(question: str, evidence: list[dict[str, Any]]) -> str:
    sentences = []
    seen = set()
    for item in evidence:
        sentence = item["text"].split(". ")[0].strip()
        if sentence and sentence not in seen:
            seen.add(sentence)
            sentences.append(f"{sentence} [{item['id']}]")
    if not sentences or evidence[0]["score"] < 0.08:
        return "The document pack does not contain enough grounded evidence to answer this question confidently."
    return " ".join(sentences[:3]) + "."


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    limit: int = Field(default=4, ge=1, le=8)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "documents": len(DOCUMENTS), "chunks": len(CHUNKS)}


@app.get("/documents")
def documents() -> list[dict[str, Any]]:
    return [{key: value for key, value in document.items() if key != "sections"} for document in DOCUMENTS]


@app.post("/ask")
def ask(request: AskRequest) -> dict[str, Any]:
    evidence = retrieve(request.question, request.limit)
    return {
        "question": request.question,
        "answer": synthesize(request.question, evidence),
        "citations": evidence,
        "retrieval": {
            "method": "TF-IDF retrieval + exact-term boost",
            "chunks_considered": len(CHUNKS),
            "returned": len(evidence),
            "grounded": bool(evidence and evidence[0]["score"] >= 0.08),
        },
    }
