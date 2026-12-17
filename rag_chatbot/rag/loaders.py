"""Load documents (txt, md, pdf, docx, csv) into plain-text Document objects."""
from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Document:
    text: str
    source: str  # file name shown in citations
    page: int = 0  # 1-based page number for PDFs, 0 when not applicable


def _load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(text, path.name)]


def _load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(text, path.name, page=i))
    return docs


def _load_docx(path: Path) -> list[Document]:
    from docx import Document as DocxDocument

    d = DocxDocument(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return [Document("\n\n".join(parts), path.name)]


def _load_csv(path: Path) -> list[Document]:
    with path.open(newline="", encoding="utf-8", errors="ignore") as f:
        rows = list(csv.DictReader(f))
    lines = ["; ".join(f"{k}: {v}" for k, v in row.items() if v) for row in rows]
    return [Document("\n".join(lines), path.name)]


_LOADERS = {
    ".txt": _load_text,
    ".md": _load_text,
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".csv": _load_csv,
}


def load_file(path: Path) -> list[Document]:
    loader = _LOADERS.get(path.suffix.lower())
    if loader is None:
        logger.warning("Unsupported file type, skipping: %s", path)
        return []
    try:
        docs = loader(path)
    except Exception:
        logger.exception("Failed to load %s", path)
        return []
    return [d for d in docs if d.text.strip()]


def find_files(directory: Path, extensions: tuple[str, ...]) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in extensions
    )
