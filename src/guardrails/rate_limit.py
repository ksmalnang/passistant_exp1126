"""Simple in-memory rate limiting."""

from __future__ import annotations

import math
import time
from collections import deque


class InMemoryRateLimiter:
    """Enforce a fixed number of requests per rolling window."""

    _SWEEP_THRESHOLD = 1024

    def __init__(self, limit: int, window_seconds: int = 60) -> None:
        self._limit = max(limit, 1)
        self._window_seconds = max(window_seconds, 1)
        self._events: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        """Return whether the key is allowed to proceed."""
        allowed, _ = self.check(key)
        return allowed

    def check(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for the given client key."""
        now = time.monotonic()
        cutoff = now - self._window_seconds

        if len(self._events) >= self._SWEEP_THRESHOLD:
            self._prune_at(cutoff)

        events = self._events.get(key)
        if events is not None:
            while events and events[0] <= cutoff:
                events.popleft()
            if not events:
                del self._events[key]
                events = None

        if events is not None and len(events) >= self._limit:
            retry_after = max(1, math.ceil(events[0] + self._window_seconds - now))
            return False, retry_after

        if events is None:
            events = deque()
            self._events[key] = events
        events.append(now)
        return True, 0

    def prune(self) -> int:
        """Remove client buckets whose timestamps have all expired."""
        return self._prune_at(time.monotonic() - self._window_seconds)

    def _prune_at(self, cutoff: float) -> int:
        expired = [
            key for key, events in self._events.items() if not events or events[-1] <= cutoff
        ]
        for key in expired:
            del self._events[key]
        return len(expired)
