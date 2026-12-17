"""Terminal chatbot.

Usage:  python chat_cli.py

Commands:  /ingest  re-index the docs folder   /sources  list indexed files
           /clear   forget the conversation     /quit     exit
"""
from __future__ import annotations

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from rag.memory import ConversationMemory
from rag.pipeline import RAGPipeline
from settings import settings

console = Console()


def show_sources(chunks) -> None:
    if not chunks:
        return
    lines = []
    for i, c in enumerate(chunks, start=1):
        loc = f"{c.source} (p.{c.page})" if c.page else c.source
        snippet = c.text.replace("\n", " ")[:110]
        lines.append(f"[bold][{i}][/bold] {loc}  score={c.score:.2f}\n    [dim]{snippet}...[/dim]")
    console.print(Panel("\n".join(lines), title="Sources", border_style="dim"))


def main() -> None:
    settings.validate()
    pipeline = RAGPipeline()
    memory = ConversationMemory(settings.memory_max_turns)

    if pipeline.store.count() == 0:
        console.print("[yellow]Index is empty - indexing the docs folder first...[/yellow]")
        pipeline.ingest_directory()

    console.print(
        Panel(
            f"EasyGov RAG  |  model: {settings.llm_model}\n"
            f"{pipeline.store.count()} chunks indexed. Type /quit to exit.",
            border_style="cyan",
        )
    )

    while True:
        try:
            question = Prompt.ask("\n[bold cyan]You[/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question in {"/quit", "/exit"}:
            break
        if question == "/clear":
            memory.clear()
            console.print("[dim]Conversation cleared.[/dim]")
            continue
        if question == "/sources":
            for name, n in pipeline.store.sources().items():
                console.print(f"  {name}  ({n} chunks)")
            continue
        if question == "/ingest":
            with console.status("Indexing..."):
                report = pipeline.ingest_directory()
            console.print(f"[green]Indexed {len(report)} files.[/green]")
            continue

        try:
            chunks, tokens = pipeline.ask_stream(question, memory)
            console.print("[bold green]Bot[/bold green]")
            text = ""
            for tok in tokens:
                text += tok
                console.print(tok, end="", highlight=False, markup=False)
            console.print()
            show_sources(chunks)
        except Exception as exc:  # keep the chat alive on API/network errors
            console.print(f"[red]Error:[/red] {exc}")

    console.print("\n[dim]Goodbye.[/dim]")


if __name__ == "__main__":
    main()
