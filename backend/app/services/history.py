"""Ephemeral session-scoped analysis history store (no permanent image persistence)."""

import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional


class SessionHistoryStore:
    """In-memory session store keeping MRI analyses strictly scoped to a session."""

    def __init__(self, max_items_per_session: int = 25, max_sessions: int = 200):
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, OrderedDict[str, Dict[str, Any]]]" = OrderedDict()
        self._max_items = max_items_per_session
        self._max_sessions = max_sessions

    def add(self, session_id: str, record: Dict[str, Any]) -> None:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = OrderedDict()
                while len(self._sessions) > self._max_sessions:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(session_id)

            bucket = self._sessions[session_id]
            bucket[record["analysis_id"]] = record
            bucket.move_to_end(record["analysis_id"])
            while len(bucket) > self._max_items:
                bucket.popitem(last=False)

    def list_items(self, session_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            bucket = self._sessions.get(session_id)
            if not bucket:
                return []
            # Newest first
            return list(reversed(list(bucket.values())))

    def get(self, session_id: str, analysis_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            bucket = self._sessions.get(session_id)
            if not bucket:
                return None
            return bucket.get(analysis_id)

    def get_latest(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            bucket = self._sessions.get(session_id)
            if not bucket:
                return None
            last_key = next(reversed(bucket))
            return bucket[last_key]

    def delete(self, session_id: str, analysis_id: str) -> bool:
        with self._lock:
            bucket = self._sessions.get(session_id)
            if not bucket or analysis_id not in bucket:
                return False
            del bucket[analysis_id]
            return True


history_store = SessionHistoryStore()
