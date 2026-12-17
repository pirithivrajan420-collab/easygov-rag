"""End-to-end government-document RAG pipeline: ingest -> retrieve -> generate."""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from settings import settings

from . import gov, models, prompts
from .llm import LLM
from .loaders import find_files, load_file
from .memory import ConversationMemory
from .retriever import HybridRetriever, RetrievedChunk
from .vector_store import VectorStore

logger = logging.getLogger(__name__)

FACTS_PATH = settings.vector_db_dir.parent / "facts.json"


@dataclass
class Answer:
    text: str
    sources: list[RetrievedChunk]


class RAGPipeline:
    def __init__(self) -> None:
        self.store = VectorStore()
        self.retriever = HybridRetriever(self.store)
        self._llm: LLM | None = None

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = LLM()
        return self._llm

    # ------------------------------------------------------------------ ingest
    def ingest_file(self, path: Path) -> int:
        """(Re)index one file. Returns the number of chunks stored."""
        docs = load_file(path)
        full_text = "\n".join(d.text for d in docs)
        doc_type = gov.classify(full_text, path.name)
        title = gov.pretty_title(path.name)

        ids, texts, metas = [], [], []
        section = ""  # carried across PDF pages so chunks keep their section title
        for doc in docs:
            pieces, section = gov.build_chunks(
                doc.text, title, section, settings.chunk_size, settings.chunk_overlap
            )
            for i, (sec, chunk) in enumerate(pieces):
                digest = hashlib.sha1(
                    f"{doc.source}|{doc.page}|{i}|{chunk}".encode()
                ).hexdigest()
                ids.append(digest)
                texts.append(chunk)
                metas.append(
                    {"source": doc.source, "page": doc.page, "doc_type": doc_type, "section": sec}
                )

        self.store.delete_source(path.name)  # replace stale chunks of this file
        if texts:
            self.store.upsert(ids, texts, metas, models.embed(texts))
            gov.save_record(
                FACTS_PATH,
                path.name,
                {"title": title, "doc_type": doc_type, "facts": gov.extract_facts(full_text)},
            )
        else:
            gov.remove_record(FACTS_PATH, path.name)
        self.retriever.invalidate()
        logger.info("Indexed %s (%s): %d chunks", path.name, doc_type, len(texts))
        return len(texts)

    def ingest_directory(
        self, directory: Path | None = None, reset: bool = False
    ) -> dict[str, int]:
        directory = directory or settings.docs_dir
        if reset:
            self.store.reset()
            gov.clear(FACTS_PATH)
            self.retriever.invalidate()
        report = {}
        for path in find_files(directory, settings.supported_extensions):
            report[path.name] = self.ingest_file(path)
        return report

    # --------------------------------------------------------------- documents
    def documents(self) -> list[dict]:
        facts = gov.load_facts(FACTS_PATH)
        out = []
        for name, n in self.store.sources().items():
            rec = facts.get(name, {})
            dtype = rec.get("doc_type", "general")
            out.append(
                {
                    "name": name,
                    "title": rec.get("title", name),
                    "chunks": n,
                    "doc_type": dtype,
                    "doc_type_label": gov.DOC_TYPES.get(dtype, gov.DOC_TYPES["general"]),
                }
            )
        return out

    def facts(self, name: str) -> dict | None:
        rec = gov.load_facts(FACTS_PATH).get(name)
        if rec is None:
            return None
        dtype = rec.get("doc_type", "general")
        return {**rec, "name": name, "doc_type_label": gov.DOC_TYPES.get(dtype, "")}

    def delete_document(self, name: str) -> bool:
        name = Path(name).name
        if name not in self.store.sources():
            return False
        self.store.delete_source(name)
        gov.remove_record(FACTS_PATH, name)
        target = settings.docs_dir / name
        if target.is_file():
            target.unlink()
        self.retriever.invalidate()
        return True

    # ---------------------------------------------------------------- generate
    def _rewrite(self, question: str, memory: ConversationMemory | None) -> str:
        if not settings.rewrite_queries or memory is None or memory.is_empty():
            return question
        try:
            prompt = (
                f"Conversation:\n{memory.as_text()}\n\nFollow-up question: {question}\n\n"
                "Standalone query:"
            )
            out = self.llm.complete(
                prompts.REWRITE_SYSTEM,
                [{"role": "user", "content": prompt}],
                max_tokens=120,
                temperature=0.0,
            )
            return out.strip().strip('"') or question
        except Exception:
            logger.exception("Query rewrite failed; using original question")
            return question

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        blocks = []
        for i, c in enumerate(chunks, start=1):
            loc = f"{c.source}, page {c.page}" if c.page else c.source
            blocks.append(f"[{i}] (source: {loc})\n{c.text}")
        return "\n\n".join(blocks)

    def _prepare(
        self, question: str, memory: ConversationMemory | None, doc_type: str | None
    ):
        query = self._rewrite(question, memory)
        logger.debug("Search query: %s (filter=%s)", query, doc_type)
        chunks = self.retriever.search(query, doc_type=doc_type)
        if not chunks:
            return chunks, []
        user_msg = (
            f"Context excerpts:\n\n{self._format_context(chunks)}\n\n"
            f"Question: {question}"
        )
        history = memory.messages() if memory else []
        return chunks, history + [{"role": "user", "content": user_msg}]

    def ask(
        self,
        question: str,
        memory: ConversationMemory | None = None,
        doc_type: str | None = None,
    ) -> Answer:
        chunks, messages = self._prepare(question, memory, doc_type)
        if not chunks:
            text = prompts.NO_CONTEXT_REPLY
        else:
            text = self.llm.complete(prompts.ANSWER_SYSTEM, messages)
        if memory is not None:
            memory.add_turn(question, text)
        return Answer(text, chunks)

    def ask_stream(
        self,
        question: str,
        memory: ConversationMemory | None = None,
        doc_type: str | None = None,
    ) -> tuple[list[RetrievedChunk], Iterator[str]]:
        """Retrieve first, then return (sources, token generator)."""
        chunks, messages = self._prepare(question, memory, doc_type)

        def gen() -> Iterator[str]:
            if not chunks:
                text = prompts.NO_CONTEXT_REPLY
                yield text
            else:
                parts: list[str] = []
                for tok in self.llm.stream(prompts.ANSWER_SYSTEM, messages):
                    parts.append(tok)
                    yield tok
                text = "".join(parts)
            if memory is not None:
                memory.add_turn(question, text)

        return chunks, gen()
