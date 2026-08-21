<!-- markdownlint-disable MD001 MD013 MD033 MD041 -->
<div align="center">

# RAG Evidence Studio

### A transparent retrieval workspace where evidence is part of the interface

[Live product](https://rag-evidence-studio.vercel.app) ·
[API](https://rag-evidence-api.vercel.app/health) ·
[Portfolio](https://relinxx.vercel.app/projects/rag-evidence-studio)

![Next.js](https://img.shields.io/badge/Next.js-16-111111?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-0F766E?style=flat-square)
![Mistral](https://img.shields.io/badge/Mistral-grounded%20generation-F97316?style=flat-square)
![Retrieval](https://img.shields.io/badge/retrieval-TF--IDF%20%2B%20boost-B91C1C?style=flat-square)
![Status](https://img.shields.io/badge/status-live-15803D?style=flat-square)

</div>

RAG Evidence Studio is a public research product for inspecting retrieval quality before trusting a generated answer. It ranks passages from a curated technical corpus, attaches source IDs to factual statements, and lets users open every cited passage with its relevance score and metadata.

It is deliberately not another chat box. The evidence, ranking method, corpus size, grounding status, and source text remain visible throughout the workflow.

## What it demonstrates

- Section-aware technical document passages with category and source metadata
- TF-IDF retrieval with an exact-term relevance boost
- Ranked evidence with normalized scores
- Mistral-powered grounded synthesis with source-ID validation
- A low-confidence fallback for unsupported questions
- Independent FastAPI and Next.js deployments

Try questions about RAG evaluation, chunking, OCR quality, agent safety, or NL2SQL guardrails in the [live studio](https://rag-evidence-studio.vercel.app).

## Architecture

![RAG Evidence Studio architecture](docs/architecture.svg)

1. Public technical documents are represented as coherent, metadata-rich passages.
2. Query and passage terms are weighted using TF-IDF.
3. Exact terminology adds a small boost for identifiers and domain-specific language.
4. The API returns the highest-ranked passages and their scores.
5. Mistral synthesizes from only the retrieved evidence and embeds passage IDs in the answer.
6. The reader keeps the answer and original evidence side by side.

## Why this design

Typical RAG demos hide the most important question: *did the system retrieve the right evidence?* This project makes retrieval inspectable and keeps answer confidence tied to visible source material.

| Concern | Product response |
| --- | --- |
| Retrieval relevance | Ranked passages and scores are always visible |
| Hallucination risk | Synthesis is limited to retrieved passage content |
| Citation correctness | Answer statements include source passage IDs |
| Unsupported questions | Low-score retrieval produces an insufficient-evidence response |
| Reproducibility | The public corpus and deterministic retriever are included |

## Corpus

The included document pack covers five applied AI topics:

- Reliable enterprise RAG
- Technical document chunking
- OCR ingestion and document quality
- Safety patterns for tool-using agents
- Guardrails for natural-language SQL

The corpus is intentionally compact so reviewers can understand and verify the complete retrieval path.

## API contract

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Corpus and service status |
| `GET` | `/documents` | Public document metadata |
| `POST` | `/ask` | Retrieve evidence and synthesize a grounded answer |

Example:

```json
{
  "question": "How should RAG citations be evaluated?",
  "limit": 4
}
```

The response contains the answer, ranked citations, retrieval method, number of chunks considered, and grounding status.

## Repository structure

```text
.
|-- backend/
|   |-- api/index.py          # Corpus, retrieval, scoring, synthesis, API
|   `-- tests/test_api.py     # Citation and unknown-question behavior
|-- frontend/
|   `-- app/                  # Editorial evidence-reader interface
|-- docs/architecture.svg
`-- README.md
```

## Run locally

### Backend

```powershell
cd backend
python -m pip install -r requirements.txt -r requirements-dev.txt
$env:MISTRAL_API_KEY="your-key"
$env:MISTRAL_MODEL="mistral-small-latest"
python -m uvicorn api.index:app --reload
```

### Frontend

```powershell
cd frontend
npm install
$env:NEXT_PUBLIC_API_URL="http://127.0.0.1:8000"
npm run dev
```

## Verify

```powershell
cd backend
python -m pytest

cd ..\frontend
npm run lint
npm run typecheck
npm run build
```

## Scope and next steps

The public edition prioritizes transparency and deterministic evaluation. A production expansion would replace the compact retriever with hybrid lexical/vector retrieval, add reranking, preserve page-level OCR metadata, and evaluate retrieval and answer quality separately.

## Author

Built by [Syed Muhammad Rehan](https://www.linkedin.com/in/relinxx), an AI-focused software engineer working on enterprise RAG, AI agents, Azure deployments, and reliable backend systems.
