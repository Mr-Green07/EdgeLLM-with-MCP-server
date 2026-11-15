from collections import deque
from typing import Any

class ConversationMemory:
    """Lightweight in-memory sliding window history buffer."""

    def __init__(self, max_turns: int = 5):
        # max_turns stores user/assistant pairs
        self.max_turns = max_turns
        self.history: deque[dict[str, str]] = deque(maxlen=max_turns * 2)

    def add_user_message(self, message: str):
        self.history.append({"role": "user", "content": message})

    def add_assistant_message(self, message: str):
        self.history.append({"role": "assistant", "content": message})

    def get_messages(self) -> list[dict[str, str]]:
        return list(self.history)

    def clear(self):
        self.history.clear()