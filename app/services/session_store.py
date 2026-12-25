"""Thread-safe in-memory TTL session store with sliding-window expiration."""
from dataclasses import dataclass
from threading import Lock
from typing import Callable, Optional

from cachetools import TTLCache

from app.config import settings
from app.schemas import ChatTurn


@dataclass(frozen=True)
class SessionTurn:
    user_query: str
    rewritten_query: str
    spoken_summary: str

    def to_chat_turn(self) -> ChatTurn:
        return ChatTurn(
            question=self.rewritten_query[:3000],
            answer=self.spoken_summary[:3000],
        )

    def to_context_dict(self) -> dict[str, str]:
        return {
            "user_query": self.user_query,
            "rewritten_query": self.rewritten_query,
            "spoken_summary": self.spoken_summary,
        }


class SessionStore:
    """In-memory TTLCache keyed by session_id with sliding-window TTL refresh."""

    def __init__(
        self,
        maxsize: int = settings.SESSION_MAX_SIZE,
        ttl: int = settings.SESSION_TTL_SECONDS,
        max_turns: int = settings.SESSION_MAX_TURNS,
        timer: Optional[Callable[[], float]] = None,
    ) -> None:
        self.max_turns = max_turns
        self._lock = Lock()
        cache_kwargs = {"maxsize": maxsize, "ttl": ttl}
        if timer is not None:
            cache_kwargs["timer"] = timer
        self._cache: TTLCache[str, list[SessionTurn]] = TTLCache(**cache_kwargs)

    def _refresh_unlocked(self, session_id: str, turns: list[SessionTurn]) -> None:
        # Remove and re-insert so TTLCache resets the entry expiry on every access/update.
        self._cache.pop(session_id, None)
        self._cache[session_id] = turns

    def get_turns(self, session_id: str) -> list[SessionTurn]:
        with self._lock:
            turns = self._cache.get(session_id)
            if turns is None:
                return []
            snapshot = list(turns)
            self._refresh_unlocked(session_id, snapshot)
            return list(snapshot)

    def append_turn(
        self,
        session_id: str,
        user_query: str,
        rewritten_query: str,
        spoken_summary: str,
    ) -> list[SessionTurn]:
        turn = SessionTurn(
            user_query=user_query,
            rewritten_query=rewritten_query,
            spoken_summary=spoken_summary,
        )
        with self._lock:
            existing = list(self._cache.get(session_id, ()))
            existing.append(turn)
            trimmed = existing[-self.max_turns :]
            self._refresh_unlocked(session_id, trimmed)
            return list(trimmed)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            return self._cache.pop(session_id, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


session_store = SessionStore()
