"""Sliding-window conversation memory."""
from __future__ import annotations


class ConversationMemory:
    def __init__(self, max_turns: int) -> None:
        self.max_turns = max_turns
        self._messages: list[dict] = []

    def add_turn(self, question: str, answer: str) -> None:
        self._messages.append({"role": "user", "content": question})
        self._messages.append({"role": "assistant", "content": answer})
        self._messages = self._messages[-2 * self.max_turns :]

    def messages(self) -> list[dict]:
        return list(self._messages)

    def is_empty(self) -> bool:
        return not self._messages

    def as_text(self) -> str:
        return "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in self._messages
        )

    def clear(self) -> None:
        self._messages = []
