"""How her judges ask Jev: one client, one bounded call, one rule for what counts as a score (Stitch Loop 12/29, the same
lines stood in twelve modules). What is asked, and what an answer means, stays with each judge.

Not on it: the reflex's own call (reflex.py), which reads choices and has its own deadline; it only takes its client here.
"""
from __future__ import annotations

import contextvars
import threading
import time
from collections.abc import Callable
from typing import Any


def score(v: Any) -> float | None:
    """V as a chance between 0 and 1, or None: a bool, a word, a NaN or a 1.2 is no score. Never raises."""
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0 else None


def client_with(api_key: str, *, model: str, timeout_s: float, retries: int = 0) -> Any:
    from typesafe_sdk import RetryPolicy, TypeSafeClient       # only where there is a key: the offline tests have no SDK

    return TypeSafeClient(api_key=api_key, model=model, timeout=timeout_s, retry=RetryPolicy(max_retries=retries))


def client_for(settings: Any, *, model: str, timeout_s: float, retries: int = 0) -> Any | None:
    """On the reflex's TypeSafe key, which all her judges share; None without one."""
    key = getattr(settings, "typesafe_api_key", None)
    return client_with(key.get_secret_value(), model=model, timeout_s=timeout_s, retries=retries) if key else None


class Bounded:
    """One request in a thread of its own, waited for TIMEOUT_S and not a moment longer. An answer that lands later is never
    used: when it landed decides, not when the caller woke up. AT_ONCE: how many may be under way (None: no limit), so a
    broken line can't leave a pile of abandoned calls."""

    def __init__(self, client: Any, *, model: str, timeout_s: float, at_once: int | None = None):
        self.client, self.model, self.timeout_s = client, model, timeout_s
        self._inflight = threading.BoundedSemaphore(at_once) if at_once else None

    def _ask(self, state: dict, questions: dict, read: Callable[[Any], Any]) -> tuple[Any, str]:
        """(what READ made of the answers, ""), or (None, why there is nothing): "busy", "timeout" or the error's name.
        Never raises."""
        started = time.monotonic()
        box: dict = {}
        done = threading.Event()

        def leave() -> None:
            if self._inflight is not None:
                self._inflight.release()

        def run() -> None:
            try:
                box["got"] = read(self.client.system_one(state=state, questions=questions, model=self.model).answers)
            except Exception as exc:  # noqa: BLE001 -- a judge never costs the turn
                box["error"] = type(exc).__name__
            finally:
                box["at"] = time.monotonic()
                done.set()
                leave()

        if self._inflight is not None and not self._inflight.acquire(blocking=False):
            return None, "busy"
        try:
            threading.Thread(target=contextvars.copy_context().run, args=(run,), daemon=True).start()
        except Exception as exc:  # noqa: BLE001
            leave()
            return None, type(exc).__name__
        if not done.wait(self.timeout_s) or box["at"] - started > self.timeout_s:
            return None, "timeout"
        return box.get("got"), box.get("error", "")
