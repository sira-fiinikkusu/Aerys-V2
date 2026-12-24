"""Keep her fixed opening warm, so the first thing anyone asks after a quiet hour is not the slow one (#350).

Every turn of hers starts with a long text that stays the same from turn to turn: her tools, persona and rules, and on
his private turns Kael's shared notes and her stick's history. The service keeps it ready for one hour after its last
use; past that the next turn waits for it to be read again: 4.5 s for that model call against 2.1 s (12 of 50 calls,
12/23). So when an opening a person's turn used has been quiet for REFRESH_AFTER_S, it is sent once more, to the same
service, with a one-line question whose answer is thrown away. That call touches nothing: no thread, no record, no
memory, no tool runs, and never the paid key (that path exists only inside a turn, plan_key.py). In the morning the
opening used last goes once although it is cold, so the day's first words are not the slow ones.

Off unless WARM_HEADS is on: `note` is then a no-op and no thread runs. Only with PROMPT_CONTEXT_TRAILING: without it a
thread's first prompt carries the clock and her memories in its opening, which is never the same twice."""
from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

REFRESH_AFTER_S = 50 * 60       # of the hour it is kept for; a check a minute never misses it
KEPT_S = 59 * 60                # past this it has gone cold: a refresh would only pay for reading it again
MIN_TOKENS = 15_000             # what the service kept for the call, TOOLS INCLUDED: less is quick to read again. (Counting the
                                # opening's own letters was wrong: hers are 9,000 to 18,000, the 25,000 tokens of tools stand before it.)
MAX_HEADS = 6                   # conversation and action, his, hers and the shared room's
ASK = {"type": "text", "text": "\n(No one is talking. Answer with a single full stop.)"}


@dataclass
class _Head:
    block: dict
    ask: Callable[[list[dict]], dict | None]
    used: float                 # the last call that carried it, a turn's or a refresh
    talked: float = field(default=0.0)      # the last turn that carried it


class HeadKeeper:
    """What to keep warm, and when. `clock` is monotonic seconds, `hour` the local hour (both injected in tests)."""

    def __init__(self, *, start_hour: int, end_hour: int, idle_stop_h: float,
                 clock: Callable[[], float] = time.monotonic, hour: Callable[[], int] | None = None) -> None:
        self._hours = (start_hour, end_hour)
        self._idle_stop_s = idle_stop_h * 3600
        self._clock = clock
        self._hour = hour or (lambda: datetime.now(ZoneInfo("America/New_York")).hour)
        self._heads: dict[tuple, _Head] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._night = False                     # the last check was outside the hours

    def note(self, key: tuple, blocks: list[dict], ask: Callable[[list[dict]], dict | None], kept_tokens: int) -> None:
        """A person's turn just used this opening, and the service holds KEPT_TOKENS of that call. ASK sends a refresh through the pool that turn used: usage counts, or
        None when the pool is busy (a turn is on it: try again at the next check). Openings are told apart by their text."""
        head = blocks[0] if blocks else {}
        if "cache_control" not in head or kept_tokens < MIN_TOKENS or len(blocks) < 2:
            return
        now = self._clock()
        key = (*key, hashlib.sha256(head["text"].encode()).hexdigest()[:16])
        with self._lock:
            if key not in self._heads:
                log.info("warm head: keeping one more (%d letters, %d tokens with her tools)", len(head["text"]), kept_tokens)
            self._heads[key] = _Head(dict(head), ask, now, now)
            for old in sorted(self._heads, key=lambda k: self._heads[k].talked)[:-MAX_HEADS]:
                del self._heads[old]

    def due(self) -> list[tuple]:
        start, end = self._hours
        if not start <= self._hour() < end:
            self._night = True
            return []
        now = self._clock()
        with self._lock:
            for key in [k for k, h in self._heads.items() if now - h.talked >= self._idle_stop_s]:
                del self._heads[key]
            if self._night:
                self._night = False
                newest = max(self._heads, key=lambda k: self._heads[k].talked, default=None)
                self._heads = {newest: self._heads[newest]} if newest is not None else {}
                return list(self._heads)
            for key in [k for k, h in self._heads.items() if now - h.used >= KEPT_S]:
                del self._heads[key]
            return [k for k, h in self._heads.items() if now - h.used >= REFRESH_AFTER_S]

    def refresh(self) -> int:
        """Send every due opening once. Returns how many went. A failure is dropped: the next turn is only slower."""
        sent = 0
        for key in self.due():
            with self._lock:
                head = self._heads.get(key)
                if head is None:
                    continue
                block, ask, before = dict(head.block), head.ask, head.used
            began = self._clock()
            try:
                usage = ask([block, dict(ASK)])
            except Exception as error:  # noqa: BLE001
                log.info("warm head: not refreshed (%s)", type(error).__name__)
                with self._lock:
                    if self._heads.get(key) is head and head.used == before:
                        del self._heads[key]
                continue
            if usage is None:
                continue                        # someone is talking to her on that pool; look again in a minute
            sent += 1
            with self._lock:
                if self._heads.get(key) is head and head.used == before:       # a turn may have used it meanwhile
                    head.used = began
            log.info("warm head: refreshed (%d letters, %.1f s, %s read from the warm copy, %s written)", len(block["text"]),
                     self._clock() - began, usage.get("cache_read_input_tokens"), usage.get("cache_creation_input_tokens"))
        return sent

    def run_forever(self, every_s: float = 60.0) -> None:
        while not self._stop.wait(every_s):
            try:
                self.refresh()
            except Exception:  # noqa: BLE001
                log.warning("warm head: check failed", exc_info=True)

    def start(self) -> None:
        threading.Thread(target=self.run_forever, daemon=True, name="warm-heads").start()

    def stop(self) -> None:
        self._stop.set()


_KEEPER: HeadKeeper | None = None


def arm(settings) -> HeadKeeper | None:
    """Start keeping, when the switch is on (cli --serve calls this once)."""
    global _KEEPER
    if not getattr(settings, "warm_heads", False) or _KEEPER is not None:
        return _KEEPER
    if not getattr(settings, "prompt_context_trailing", False):
        log.warning("warm heads: not started, PROMPT_CONTEXT_TRAILING is off (an opening is then never the same twice)")
        return None
    _KEEPER = HeadKeeper(start_hour=settings.warm_heads_start_hour, end_hour=settings.warm_heads_end_hour,
                         idle_stop_h=settings.warm_heads_idle_stop_h)
    _KEEPER.start()
    log.info("warm heads: on, %d:00 to %d:00", settings.warm_heads_start_hour, settings.warm_heads_end_hour)
    return _KEEPER


def on() -> bool:
    return _KEEPER is not None


def note(key: tuple, blocks: list[dict], ask: Callable[[list[dict]], dict | None], kept_tokens: int) -> None:
    """Called after a successful model call. Only a turn somebody is waiting on counts (TURN_FLAGS, as plan_key)."""
    if _KEEPER is None:
        return
    from aerys_v2.factory import TURN_FLAGS

    if TURN_FLAGS.get() is None:
        return
    try:
        _KEEPER.note(key, blocks, ask, kept_tokens)
    except Exception:  # noqa: BLE001
        log.warning("warm head: not noted", exc_info=True)
