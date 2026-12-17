"""EasyGov RAG website backend (Flask).

Run:  python server.py        then open http://127.0.0.1:5000

API
  GET  /api/health               status + chunk count
  GET  /api/sources              indexed files {name: chunks}
  GET  /api/documents            indexed documents with type, title, chunk count
  GET  /api/doc-types            document type labels (used by the search filter)
  GET  /api/facts/<name>         key facts extracted from one document
  DELETE /api/documents/<name>   remove a document from the index and docs folder
  POST /api/chat                 {session_id, message, doc_type?} -> NDJSON stream
                                 first line {"type":"sources",...}, then {"type":"token",...}
  POST /api/upload               multipart "files" -> saves to docs/ and indexes
  POST /api/ingest               re-index the docs folder
  POST /api/clear                {session_id} forget the conversation
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from werkzeug.utils import secure_filename

from rag.gov import DOC_TYPES
from rag.memory import ConversationMemory
from rag.pipeline import RAGPipeline
from settings import BASE_DIR, settings

logger = logging.getLogger("server")

WEB_DIR = BASE_DIR / "web"
MAX_QUESTION_CHARS = 2000
SESSION_TTL_SECONDS = 6 * 3600

app = Flask(__name__, static_folder=str(WEB_DIR / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB per upload request

_pipeline: RAGPipeline | None = None
_pipeline_lock = threading.Lock()
_sessions: dict[str, tuple[ConversationMemory, float]] = {}
_sessions_lock = threading.Lock()


def get_pipeline() -> RAGPipeline:
    global _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            _pipeline = RAGPipeline()
        return _pipeline


def get_memory(session_id: str) -> ConversationMemory:
    now = time.time()
    with _sessions_lock:
        for sid in [s for s, (_, t) in _sessions.items() if now - t > SESSION_TTL_SECONDS]:
            del _sessions[sid]
        memory = _sessions.get(session_id, (None, 0))[0] or ConversationMemory(
            settings.memory_max_turns
        )
        _sessions[session_id] = (memory, now)
        return memory


def _clean_session_id(value) -> str:
    sid = str(value or "")[:64]
    return sid if sid and all(c.isalnum() or c in "-_" for c in sid) else "default"


def _source_dict(i: int, c) -> dict:
    return {
        "n": i,
        "source": c.source,
        "page": c.page,
        "section": c.section,
        "doc_type": DOC_TYPES.get(c.doc_type, ""),
        "score": round(c.score, 3),
        "snippet": c.text[:500],
    }


# ------------------------------------------------------------------ pages
@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


# -------------------------------------------------------------------- API
@app.get("/api/health")
def health():
    pipeline = get_pipeline()
    return jsonify(
        status="ok",
        chunks=pipeline.store.count(),
        model=settings.llm_model,
        has_api_key=bool(settings.anthropic_api_key)
        and "your_anthropic" not in settings.anthropic_api_key,
    )


@app.get("/api/sources")
def sources():
    return jsonify(sources=get_pipeline().store.sources())


@app.get("/api/documents")
def documents():
    return jsonify(documents=get_pipeline().documents())


@app.get("/api/doc-types")
def doc_types():
    return jsonify(doc_types=DOC_TYPES)


@app.get("/api/facts/<name>")
def facts(name):
    rec = get_pipeline().facts(secure_filename(name) or name)
    if rec is None:
        return jsonify(error="No facts found for this document."), 404
    return jsonify(rec)


@app.delete("/api/documents/<name>")
def delete_document(name):
    pipeline = get_pipeline()
    if not pipeline.delete_document(name):
        return jsonify(error="Document not found."), 404
    return jsonify(status="deleted", documents=pipeline.documents())


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    if not message:
        return jsonify(error="Please type a question."), 400
    if len(message) > MAX_QUESTION_CHARS:
        return jsonify(error=f"Question is too long (max {MAX_QUESTION_CHARS} characters)."), 400
    doc_type = str(payload.get("doc_type") or "").strip() or None
    if doc_type and doc_type not in DOC_TYPES:
        return jsonify(error="Unknown document type."), 400
    try:
        settings.validate()
    except Exception as exc:
        return jsonify(error=str(exc)), 500

    pipeline = get_pipeline()
    memory = get_memory(_clean_session_id(payload.get("session_id")))

    def generate():
        try:
            chunks, tokens = pipeline.ask_stream(message, memory, doc_type)
            yield json.dumps(
                {"type": "sources", "sources": [_source_dict(i, c) for i, c in enumerate(chunks, 1)]}
            ) + "\n"
            for tok in tokens:
                yield json.dumps({"type": "token", "text": tok}) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
        except Exception:
            logger.exception("Chat failed")
            yield json.dumps(
                {"type": "error", "message": "Something went wrong while answering. Please try again."}
            ) + "\n"

    return Response(
        stream_with_context(generate()),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/upload")
def upload():
    files = request.files.getlist("files")
    if not files:
        return jsonify(error="No files received."), 400
    pipeline = get_pipeline()
    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    indexed, skipped = {}, []
    for f in files:
        name = secure_filename(f.filename or "")
        if not name or Path(name).suffix.lower() not in settings.supported_extensions:
            skipped.append(f.filename or "(unnamed)")
            continue
        target = settings.docs_dir / name
        f.save(target)
        indexed[name] = pipeline.ingest_file(target)
    status = 200 if indexed else 400
    return (
        jsonify(
            indexed=indexed,
            skipped=skipped,
            supported=list(settings.supported_extensions),
            sources=pipeline.store.sources(),
            documents=pipeline.documents(),
        ),
        status,
    )


@app.post("/api/ingest")
def ingest():
    pipeline = get_pipeline()
    report = pipeline.ingest_directory()
    return jsonify(indexed=report, sources=pipeline.store.sources(), documents=pipeline.documents())


@app.post("/api/clear")
def clear():
    payload = request.get_json(silent=True) or {}
    get_memory(_clean_session_id(payload.get("session_id"))).clear()
    return jsonify(status="cleared")


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Upload too large (max 50 MB)."), 413


if __name__ == "__main__":
    import os

    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=False,
        threaded=True,
    )
