"""Session-manager implementations for route handlers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Collection

from src.services.contracts import ChatAgent


class InMemorySessionManager:
    """In-memory agent registry keyed by session id, bounded to max_sessions."""

    def __init__(
        self,
        agent_factory: Callable[[str | None], ChatAgent],
        max_sessions: int = 100,
        *,
        on_evict: Callable[[str], None] | None = None,
    ):
        self._agent_factory = agent_factory
        self._sessions: OrderedDict[str, ChatAgent] = OrderedDict()
        self._max_sessions = max(1, max_sessions)
        self._on_evict = on_evict

    def get_or_create(
        self, thread_id: str | None = None, *, protected: Collection[str] = ()
    ) -> tuple[ChatAgent, str]:
        """Return an existing agent or create a new one, evicting the least recently used."""
        if thread_id and thread_id in self._sessions:
            self._sessions.move_to_end(thread_id)
            return self._sessions[thread_id], thread_id

        agent = self._agent_factory(thread_id)
        self._sessions[agent.session_id] = agent
        self.prune({*protected, agent.session_id})
        return agent, agent.session_id

    def prune(self, protected: Collection[str] = ()) -> None:
        """Evict the least recently used idle sessions and release their state."""
        if len(self._sessions) <= self._max_sessions:
            return
        for thread_id in tuple(self._sessions):
            if thread_id in protected:
                continue
            if self._on_evict is not None:
                self._on_evict(thread_id)
            del self._sessions[thread_id]
            if len(self._sessions) <= self._max_sessions:
                break

    def get(self, thread_id: str) -> ChatAgent | None:
        """Return an existing agent without creating one, or None."""
        return self._sessions.get(thread_id)

    def contains(self, thread_id: str) -> bool:
        """Whether a session is currently registered."""
        return thread_id in self._sessions
