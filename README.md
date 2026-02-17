# Scalable RAG Application (LangChain + Pinecone + OpenAI + Streamlit)

This project is a production-style, modular RAG (Retrieval-Augmented Generation) application in Python.

It lets users:
- Upload documents (`.pdf`, `.txt`, `.md`, `.docx`)
- Ask questions against those uploaded documents
- Automatically fallback to internet search when the answer is not found in uploaded content

## Tech Stack

- Language: Python
- Orchestration: LangChain
- Vector Database: Pinecone
- Embeddings: OpenAI Embedding model
- LLM: OpenAI Chat model
- Frontend: Streamlit

## Features

- Document upload and parsing
- Automatic text chunking for retrieval
- Pinecone namespace-based indexing (session isolation)
- Similarity retrieval with configurable threshold
- LLM-based context sufficiency gate
- Internet fallback using web search tool
- Source-aware responses (`documents` or `internet`)
- Well-documented methods and modular service structure

## Architecture

The project follows a layered architecture so it is easy to scale and maintain.

1. `app.py` (Presentation layer)
- Streamlit UI
- Handles file uploads, chat interactions, and session state

2. `src/pipeline/rag_pipeline.py` (Application layer)
- Wires all services together
- Exposes two high-level operations: ingest and ask

3. `src/services/*` (Domain/service layer)
- `document_service.py`: file loading + chunking
- `vector_store_service.py`: Pinecone index and retrieval operations
- `rag_service.py`: decisioning logic (doc answer vs internet fallback)
- `internet_service.py`: web search + final synthesis

4. `src/core/*` (Core/shared layer)
- `settings.py`: env-driven configuration
- `models.py`: shared dataclasses
- `prompts.py`: centralized prompt templates

## Project Structure

```text
.
├── app.py
├── README.md
├── requirements.txt
├── .env.example
└── src
    ├── __init__.py
    ├── core
    │   ├── models.py
    │   ├── prompts.py
    │   └── settings.py
    ├── pipeline
    │   └── rag_pipeline.py
    └── services
        ├── document_service.py
        ├── internet_service.py
        ├── rag_service.py
        └── vector_store_service.py
```

## Setup Tutorial

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Then update `.env` with your real credentials:

- `OPENAI_API_KEY`
- `PINECONE_API_KEY`
- `PINECONE_INDEX_NAME`

You can keep default values for:
- `OPENAI_EMBEDDING_MODEL`
- `OPENAI_CHAT_MODEL`
- `CHUNK_SIZE`
- `CHUNK_OVERLAP`
- `RETRIEVAL_K`
- `MIN_SIMILARITY_SCORE`

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

Open the local URL shown in terminal (typically `http://localhost:8501`).

## How to Use

1. Upload one or more files from the sidebar.
2. Click **Index Uploaded Files**.
3. Ask your question in the chat input.
4. The app will:
- Try to answer from your uploaded documents first.
- Fallback to internet search when document context is insufficient.

Each answer shows:
- `Source: documents` or `Source: internet`
- References/citations when available.

## Decision Logic (Document vs Internet)

`RAGService` uses this sequence:

1. Retrieve top-k chunks from Pinecone
2. If no chunks or low similarity score -> internet fallback
3. LLM context sufficiency check (`SUFFICIENT` vs `INSUFFICIENT`)
4. Document-only answer generation
5. If document answer says not found -> internet fallback

This gives better reliability than only a single threshold check.

## Scalability Notes

- **Namespace isolation:** each Streamlit session uses a unique Pinecone namespace.
- **Service boundaries:** retrieval, search, and orchestration are separated for future extension.
- **Config-driven behavior:** chunking/retrieval thresholds are env controlled.
- **Easy upgrades:** you can replace internet search provider or model without changing UI code.

## Production Improvements (Recommended)

1. Add async/background indexing for large file uploads.
2. Add persistent user identity and namespace mapping (DB-backed).
3. Add observability (structured logs, tracing, request metrics).
4. Add auth + rate limiting for multi-user deployments.
5. Add automated tests (unit + integration).

## Troubleshooting

- `Missing required environment variable`:
  - Ensure `.env` exists and keys are set.
- Pinecone index creation issues:
  - Verify `PINECONE_API_KEY`, `PINECONE_CLOUD`, `PINECONE_REGION`.
- Import errors:
  - Re-run `pip install -r requirements.txt` in active virtual env.
- `Could not import ddgs python package`:
  - Install it in your active environment: `pip install -U ddgs`
- No useful document answers:
  - Tune `CHUNK_SIZE`, `CHUNK_OVERLAP`, and `MIN_SIMILARITY_SCORE`.

## Security Notes

- Never commit `.env` with real API keys.
- Restrict API keys by environment where possible.
- Validate file size/type in production deployments.
