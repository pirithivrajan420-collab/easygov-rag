# Advanced RAG Chatbot

Chat with your own documents using Claude. Features:

- **Loaders**: `.txt`, `.md`, `.pdf` (per page), `.docx` (incl. tables), `.csv`
- **Chunking**: recursive splitter with overlap
- **Hybrid retrieval**: dense embeddings (ChromaDB) + BM25 keyword search, fused with `HYBRID_ALPHA`
- **Reranking**: local cross-encoder re-scores the top candidates
- **Query rewriting**: follow-up questions become standalone search queries
- **Conversation memory**: sliding window of the last `MEMORY_MAX_TURNS` turns
- **Grounded answers** with numbered citations `[1] [2]` and a source panel
- Three interfaces: **website (Flask + HTML/CSS/JS)**, **terminal**, and **Streamlit**

Embeddings and reranking run locally; only the final answer generation calls the Anthropic API.

## Project layout

```
rag_chatbot/
├── .env                 # your settings + API key
├── settings.py          # central config (reads .env)
├── requirements.txt
├── ingest.py            # index the docs folder
├── server.py            # website backend (Flask API)
├── web/                 # website frontend
│   ├── index.html
│   └── static/ style.css, app.js
├── tests/               # unit tests: python -m unittest discover -s tests
├── chat_cli.py          # terminal chatbot
├── app.py               # Streamlit chatbot
├── docs/                # put your documents here
└── rag/
    ├── loaders.py       # file -> text
    ├── chunking.py      # text -> chunks
    ├── models.py        # embedding + reranker models
    ├── vector_store.py  # ChromaDB wrapper
    ├── retriever.py     # hybrid search + rerank
    ├── memory.py        # conversation window
    ├── prompts.py       # prompt templates
    ├── llm.py           # Anthropic client
    └── pipeline.py      # ingest + ask
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Edit `.env` and set `ANTHROPIC_API_KEY`.

## Run

```bash
python ingest.py            # index docs/ (use --reset to rebuild from scratch)
python server.py            # website -> http://127.0.0.1:5000
python chat_cli.py          # terminal chat
streamlit run app.py        # web UI (you can also upload files in the sidebar)
```

The first run downloads the embedding and reranker models (about 100 MB total).

CLI commands: `/ingest`, `/sources`, `/clear`, `/quit`.

## Tuning

| Setting | Effect |
|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Larger chunks = more context per hit; overlap keeps ideas from being split |
| `HYBRID_ALPHA` | 1.0 = semantic only, 0.0 = keyword only, 0.5 = balanced |
| `CANDIDATE_K` / `TOP_K` | How many candidates are retrieved vs. how many reach the LLM |
| `USE_RERANKER` | Set `false` for faster, lighter retrieval |
| `MIN_RELEVANCE_SCORE` | Drop weak matches (0..1 with the reranker on); try `0.1`-`0.3` |
| `REWRITE_QUERIES` | `false` saves one LLM call per follow-up question |

If you change `EMBEDDING_MODEL`, re-run `python ingest.py --reset`.

## Website

`python server.py` serves the site and the API on `http://127.0.0.1:5000` (set `HOST` / `PORT` env vars to change).

Colours (edit the `:root` variables at the top of `web/static/style.css`):
ice silver `#dde3e8`, deep aubergine `#3a0f34`, marigold `#eaaa00`.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | status, chunk count, whether the API key is set |
| `GET /api/sources` | indexed files |
| `POST /api/chat` | `{session_id, message}`; streams sources then answer tokens (NDJSON) |
| `POST /api/upload` | upload and index documents (PDF, DOCX, TXT, MD, CSV) |
| `POST /api/ingest` | re-index the `docs/` folder |
| `POST /api/clear` | reset a conversation |

For production use a WSGI server instead of `python server.py`, e.g. `pip install waitress` then
`waitress-serve --port=5000 server:app`. The site has no login, so do not expose it publicly with private documents.

## Government-document module (`rag/gov.py`)

- **Document types**: each file is classified automatically (recruitment/exam notice, scheme, circular, act/rules, form, education, other). Users can limit a question to one type with the "Search in" filter.
- **Section-aware chunking**: headings such as `2. ELIGIBILITY`, `Section 4`, `Rule 7`, `Annexure I` are detected, and every chunk starts with `[Document title › Section]` so answers stay precise and sources show the section.
- **Key facts**: dates and deadlines, fees and amounts, age limits, eligibility lines, documents required, websites, emails, phone numbers and reference numbers are extracted per document (button "Facts" in the sidebar). This uses simple rules, so always check the original document.
- **Document management**: upload, re-index and remove documents from the website (`DELETE /api/documents/<name>`).
- Extracted facts are stored in `storage/facts.json`.
- Sample documents in `docs/` are fictional. Replace them with real notices, circulars and scheme guidelines.
- Scanned (image-only) PDFs have no text layer and will index as empty; run OCR on them first.
