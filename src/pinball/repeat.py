"""Count identical last messages per caller inside a time window (loop / retry detector).

Nothing readable is stored: the key is a hash of caller + last-message digest.
Kept outside the reloadable routing state, like `sticky`.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict, deque

from pinball.config import Repeat


class Repeats:
    def __init__(self, cfg: Repeat, clock=time.monotonic) -> None:
        self._cfg = cfg
        self._clock = clock
        self._lock = threading.Lock()
        self._seen: OrderedDict[str, deque[float]] = OrderedDict()

    def hit(self, caller: str, tail: str) -> int:
        """Record one request; return how many identical ones are inside the window."""
        key = hashlib.sha256(f"{caller}\0{tail}".encode()).hexdigest()[:32]
        now = self._clock()
        with self._lock:
            times = self._seen.setdefault(key, deque())
            while times and now - times[0] > self._cfg.window_seconds:
                times.popleft()
            times.append(now)
            self._seen.move_to_end(key)
            while len(self._seen) > self._cfg.keys:
                self._seen.popitem(last=False)
            return len(times)
