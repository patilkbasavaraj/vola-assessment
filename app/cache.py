"""A small in-memory key-value store for per-user context."""
import hashlib
import time

import pandas as pd


def fingerprint(user_df: pd.DataFrame) -> str:
    """A short hash of the user's rows. If the data changes, the hash changes."""
    hashes = pd.util.hash_pandas_object(user_df, index=False).values
    return hashlib.sha256(hashes.tobytes()).hexdigest()


class UserCache:
    """Keys look like user:{id}:profile, user:{id}:query_history, user:{id}:viz_state."""

    def __init__(self, ttl_seconds: float, history_size: int):
        self.ttl = ttl_seconds
        self.history_size = history_size
        self._store = {}  # key -> (expires_at, value)

    def get(self, key: str):
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, value = item
        if time.time() > expires_at:
            del self._store[key]
            return None
        return value

    def set(self, key: str, value) -> None:
        self._store[key] = (time.time() + self.ttl, value)

    def invalidate(self, user_id: str) -> None:
        for key in [k for k in self._store if k.startswith(f"user:{user_id}:")]:
            del self._store[key]

    def add_history(self, user_id: str, entry: dict) -> None:
        key = f"user:{user_id}:query_history"
        history = (self.get(key) or []) + [entry]
        self.set(key, history[-self.history_size:])  # keep only the last N
