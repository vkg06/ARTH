# FinBase Customer Support Assistant (RAG)

Answers customer questions from six FinBase policy PDFs, shows the sources used, and says so when the answer is not in the documents.

**Live URL:** https://arth-ccw9.onrender.com/

## Architecture
```mermaid
flowchart LR
  subgraph Ingestion
    A[6 PDFs] --> B[pdfplumber: text + tables] --> C[Clean] --> D[Section-aware chunks + de-dup] --> E[(ChromaDB + BM25)]
  end
  Q[Question + history] --> R[Standalone query] --> E --> G{Relevant?}
  G -- no --> N[Not found]
  G -- yes --> L[Gemini, context only] --> V[Number check] --> S[Answer + citations]
```

## Stack
| Part | Choice | Why |
|---|---|---|
| Backend | FastAPI | Validation and `/docs` for free |
| PDF | pdfplumber | Keeps table rows with column names |
| Embeddings | BAAI/bge-small-en-v1.5 via fastembed (ONNX) | Small, no PyTorch, no paid API |
| Vector DB | ChromaDB, persisted | Enough for a few hundred chunks |
| Keyword search | BM25 | Exact codes, amounts and product names |
| LLM | Gemini (`gemini-3.5-flash-lite`, configurable) | Low cost, JSON output |
| UI | React + Vite, served by FastAPI | One deployment, one URL |

## Data preprocessing
- The rupee sign is extracted as the letter `n` (`n1,000`); it is restored.
- Table rows are rewritten as `Column: value` pairs, so values keep their meaning.
- Table of contents, `**` and markdown links are removed.
- Chunks follow sections, sub-sections and FAQ entries (900 characters, 150 overlap).
- The documents repeat FAQs and boilerplate with only IDs changed. These are de-duplicated (846 to 182 chunks). Amounts, rates and time limits are part of the duplicate key, so different values are never merged. Rotating FAQ footer bullets (tier codes, escalation level) are dropped from the index.

## Retrieval
Vector search and BM25 (top 20 each) are merged with Reciprocal Rank Fusion; the best 5 go to the LLM. Follow-ups and Hinglish questions are first rewritten into a standalone English query. History is used only for that rewrite, never as a source of facts.

## Hallucination safeguards
1. Relevance gate: if nothing matches, the LLM is not called.
2. Grounded prompt at temperature 0 with an explicit `answerable` flag.
3. Citations are built from chunk metadata, not from model text. FAQ text in the PDFs quotes wrong section numbers (foreclosure is "4.2" in FAQs but section 6.2), so the model is told not to quote them.
4. Figures in the answer that are not in the retrieved text trigger a warning.

## Run locally
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add GEMINI_API_KEY
cd frontend && npm install && npm run build && cd ..
uvicorn app.main:app --app-dir backend                # http://localhost:8000
pytest
```
UI development: run `npm run dev` in `frontend/` (proxies `/api` to port 8000).

## Environment variables
See `.env.example`: `GEMINI_API_KEY`, `LLM_MODEL`, `EMBEDDING_BACKEND` (`fastembed` or `none`), `EMBEDDING_MODEL`, `TOP_K`, `MIN_DENSE_SIMILARITY`, `MIN_KEYWORD_COVERAGE`, `RATE_LIMIT_PER_MINUTE`, `ALLOWED_ORIGINS`.

## API
Interactive docs at `/docs`.
- `GET /api/health`: chunk count, search mode (`hybrid` or `keyword-only`), model.
- `POST /api/chat`: `{"question": "...", "history": [{"role": "user", "content": "..."}]}` returns `answer`, `grounded`, `sources[] {document, category, page, section, snippet}`, `warning`, `search_query`. Errors: 422 invalid input, 429 rate limit, 503 LLM unavailable.

## Evaluation
30 questions (26 answerable, 4 unanswerable) in `backend/app/evaluation/test_questions.json`.
```bash
cd backend
python -m app.evaluation.evaluate            # retrieval: Hit@k, MRR, Precision@k, Recall@k
python -m app.evaluation.evaluate --answers  # correctness, citations, abstention, figure check
```
Keyword-only retrieval, k=5:

| Configuration | Hit@5 | MRR | Precision@5 | Recall@5 |
|---|---|---|---|---|
| chunk 500 | 0.96 | 0.85 | 0.44 | 0.71 |
| **chunk 900** | **0.96** | **0.88** | 0.42 | 0.74 |
| chunk 1400 | 0.96 | 0.86 | 0.42 | 0.75 |
| chunk 900, no de-dup | 0.85 | 0.83 | 0.72 | 0.29 |

De-duplication raises Hit@5 and Recall. Precision looks higher without it only because copies of one passage fill the results.

**Pending:** dense and hybrid results, and answer-level metrics. Run both commands with the model downloaded and an API key, then paste the results here.

## Deployment (Docker)
The `Dockerfile` builds the UI, downloads the embedding model and builds the index, so nothing is lost on restart. Deploy to any Docker host and set `GEMINI_API_KEY` as a secret. Check the build log prints `hybrid`. On a very small instance, if memory runs out, set `EMBEDDING_BACKEND=none`.

## Limitations and next steps
- The evaluation set is small, written from the same documents, and matched by keywords; review answers by hand.
- The relevance thresholds are not calibrated on real traffic.
- The number check catches invented figures, not figures attached to the wrong product.
- Next: a reranker, an LLM or human groundedness review, streaming, and caching.
