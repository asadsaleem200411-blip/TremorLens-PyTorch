
import math
import threading
import time
from collections import OrderedDict


class PredictionCache:
    """Thread-safe LRU cache with time-based expiration."""

    def __init__(self, max_entries=256, ttl_seconds=300):
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or max_entries < 1
        ):
            raise ValueError("max_entries must be a positive integer.")

        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not math.isfinite(ttl_seconds)
            or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds must be a finite positive number.")

        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._entries = OrderedDict()
        self._lock = threading.RLock()

        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    @staticmethod
    def make_key(latitude, longitude, magnitude, mag_type):
        try:
            values = tuple(float(value) for value in (
                latitude, longitude, magnitude
            ))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Cache inputs must be finite numbers.") from exc

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Cache inputs must be finite numbers.")

        category = str(mag_type).strip()

        if not category:
            raise ValueError("Magnitude type cannot be empty.")

        return (
            values[0].hex(),
            values[1].hex(),
            values[2].hex(),
            category,
        )

    def _remove_expired(self, now):
        """Remove expired entries and update the expiration counter."""
        expired_keys = [
            key
            for key, (_, expires_at) in self._entries.items()
            if now >= expires_at
        ]

        for key in expired_keys:
            del self._entries[key]

        self._expirations += len(expired_keys)

    def get(self, key):
        now = time.monotonic()

        with self._lock:
            entry = self._entries.get(key)

            if entry is None:
                self._misses += 1
                return False, None

            value, expires_at = entry

            if now >= expires_at:
                del self._entries[key]
                self._expirations += 1
                self._misses += 1
                return False, None

            self._entries.move_to_end(key)
            self._hits += 1
            return True, value

    def set(self, key, value):
        with self._lock:
            now = time.monotonic()
            self._remove_expired(now)

            self._entries.pop(key, None)

            while len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1

            expires_at = now + self.ttl_seconds
            self._entries[key] = (value, expires_at)

    def clear(self):
        with self._lock:
            removed = len(self._entries)
            self._entries.clear()
            return removed

    def stats(self):
        now = time.monotonic()

        with self._lock:
            self._remove_expired(now)

            return {
                "entries": len(self._entries),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "expirations": self._expirations,
            }
