"""The last few long texts she opened, for reading on: a document of 40,000 characters was fetched and parsed five times, a
web page asked for again for every part (Stitch Loop, 12/26). In memory only, for minutes, a few at most; asked for from the
start, everything is read anew."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Hashable

KEEP_S = 600.0
KEEP_TEXTS = 4
KEEP_CHARS = 4_000_000


def whose(config: object) -> tuple[str, str]:
    """Who is reading, and where: one tool serves several people and rooms, and none goes on in what another opened."""
    c = config.get("configurable") if isinstance(config, dict) else None
    c = c if isinstance(c, dict) else {}
    identity = c.get("identity") if isinstance(c.get("identity"), dict) else {}
    return str(identity.get("user_id") or ""), str(c.get("thread_id") or "")


class KeptTexts:
    def __init__(self, *, clock=time.monotonic, keep_s: float = KEEP_S) -> None:
        self._clock, self._keep_s, self._lock = clock, keep_s, threading.Lock()
        self._texts: OrderedDict[Hashable, tuple[float, object, str]] = OrderedDict()
        self._timer: threading.Timer | None = None          # one for all of them, however often something is kept

    def _tidy(self) -> None:          # the caller holds the lock
        for old in [k for k, (until, _, _) in self._texts.items() if until <= self._clock()]:
            del self._texts[old]

    def _arm(self) -> None:           # the caller holds the lock
        if self._timer is None and self._texts:
            first = min(until for until, _, _ in self._texts.values())
            self._timer = threading.Timer(max(0.0, first - self._clock() + 1.0), self.tidy)
            self._timer.daemon = True
            self._timer.start()

    def tidy(self) -> None:
        with self._lock:
            self._timer = None
            self._tidy()
            self._arm()

    def drop(self, key: Hashable) -> None:
        """It is being opened anew: what was kept of it no longer counts, whatever comes of that."""
        with self._lock:
            self._texts.pop(key, None)

    def put(self, key: Hashable, about: object, text: str) -> None:
        """ABOUT goes back with TEXT as it is (a file's name, a page's title). Gone after KEEP_S, asked for or not."""
        with self._lock:
            self._tidy()
            self._texts.pop(key, None)
            if len(text) > KEEP_CHARS:
                return
            self._texts[key] = (self._clock() + self._keep_s, about, text)
            while len(self._texts) > KEEP_TEXTS or sum(len(t) for _, _, t in self._texts.values()) > KEEP_CHARS:
                self._texts.popitem(last=False)
            self._arm()

    def get(self, key: Hashable) -> tuple[object, str] | None:
        with self._lock:
            self._tidy()
            found = self._texts.get(key)
            return (found[1], found[2]) if found else None
