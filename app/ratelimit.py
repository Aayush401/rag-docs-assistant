"""In-memory per-IP sliding-window rate limiter for query endpoints."""

import time
from collections import defaultdict, deque
from functools import lru_cache
from threading import Lock


class RateLimiter:
    """Thread-safe sliding-window rate limiter keyed by client identifier (IP)."""

    def __init__(self, max_requests: int = 10, window_seconds: float = 60.0) -> None:
        """Initialize rate limiter with request cap and sliding window duration."""
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check_and_record(self, client_id: str) -> bool:
        """Record a request if under the limit; return False when limit is exceeded."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            timestamps = self._hits[client_id]
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()
            if len(timestamps) >= self.max_requests:
                return False
            timestamps.append(now)
            return True

    def reset(self) -> None:
        """Clear all recorded request timestamps."""
        with self._lock:
            self._hits.clear()


@lru_cache
def get_rate_limiter() -> RateLimiter:
    """Return the shared 10-requests-per-minute query rate limiter."""
    return RateLimiter(max_requests=10, window_seconds=60.0)
