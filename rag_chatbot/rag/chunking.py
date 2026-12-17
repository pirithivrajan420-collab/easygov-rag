"""Recursive text chunking with overlap (no heavy dependencies)."""
from __future__ import annotations

SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]


def _atomic(text: str, size: int, seps: list[str]) -> list[str]:
    """Break text into pieces no longer than `size`, preferring natural boundaries."""
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return _atomic(text, size, rest)
    out: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        out.extend(_atomic(piece, size, rest) if len(piece) > size else [piece])
    return out


def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    chunks: list[str] = []
    cur = ""
    for piece in _atomic(text, size, SEPARATORS):
        if len(cur) + len(piece) <= size:
            cur += piece
            continue
        if cur.strip():
            chunks.append(cur.strip())
        tail = cur[-overlap:] if overlap else ""
        if " " in tail:  # start the overlap on a word boundary
            tail = tail[tail.index(" ") + 1 :]
        cur = tail + piece if len(tail) + len(piece) <= size else piece
    if cur.strip():
        chunks.append(cur.strip())
    return chunks
