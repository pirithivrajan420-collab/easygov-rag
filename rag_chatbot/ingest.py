"""Index everything in the docs folder.

Usage:
    python ingest.py            # add / refresh documents
    python ingest.py --reset    # wipe the vector DB first, then re-index
    python ingest.py --dir path/to/folder
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from rag.pipeline import RAGPipeline
from settings import settings

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store")
    parser.add_argument("--dir", type=Path, default=settings.docs_dir)
    parser.add_argument("--reset", action="store_true", help="clear the index first")
    args = parser.parse_args()

    if settings.chunk_overlap >= settings.chunk_size:
        raise SystemExit("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

    pipeline = RAGPipeline()
    with console.status("Embedding and indexing documents..."):
        report = pipeline.ingest_directory(args.dir, reset=args.reset)

    if not report:
        console.print(f"[yellow]No supported files found in {args.dir}[/yellow]")
        console.print(f"Supported: {', '.join(settings.supported_extensions)}")
        return

    table = Table(title="Ingestion report")
    table.add_column("File")
    table.add_column("Chunks", justify="right")
    for name, n in report.items():
        table.add_row(name, str(n))
    console.print(table)
    console.print(f"[green]Done.[/green] Total chunks in store: {pipeline.store.count()}")


if __name__ == "__main__":
    main()
