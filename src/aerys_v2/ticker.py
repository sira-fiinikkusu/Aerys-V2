"""The loop under her watchers, the ones that look at something again and again: one tick, a wait, the next tick (Stitch Loop
12/29: the same nine lines stood in eighteen places). A tick that fails costs that tick, never the watcher. How often, when
and what: each watcher's own tick() says that, and it is what the tests call.
Not on it: warm_heads.py (waits before its first look, and each of its steps fails alone) and looks_around.py."""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable


def tick_forever(tick: Callable[[], object], every_s: float, name: str, log: logging.Logger, *,
                 stop: threading.Event | None = None, wake: threading.Event | None = None,
                 sleep: Callable[[float], object] | None = None) -> None:
    """NAME is how the log calls it when a tick fails. STOP ends the loop, also in the middle of a wait. WAKE cuts one wait
    short (somebody has news for it). SLEEP: the watcher's own way to wait, where it was given one. One of the three: a wait
    can listen to one of them only."""
    if sum(x is not None for x in (stop, wake, sleep)) > 1:
        raise ValueError(f"{name}: stop, wake or sleep, not several")
    wait = sleep or (stop or wake or threading.Event()).wait
    while stop is None or not stop.is_set():
        try:
            tick()
        except Exception:  # noqa: BLE001
            log.warning("%s tick failed", name, exc_info=True)
        wait(every_s)
        if wake is not None:
            wake.clear()
