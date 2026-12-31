"""Keep her fixed opening warm, so the first thing anyone asks after a quiet hour is not the slow one (#350).

Every turn of hers starts with a long text that stays the same from turn to turn: her tools, persona and rules, and on
his private turns Kael's shared notes and her stick's history. The service keeps it ready for one hour after its last
use; past that the next turn waits for it to be read again: 4.5 s for that model call against 2.1 s (12 of 50 calls,
12/23). So when an opening a person's turn used has been quiet for REFRESH_AFTER_S, it is sent once more, to the same
service, with a one-line question whose answer is thrown away. That call touches nothing: no thread, no record, no
memory, no tool runs, and never the paid key (that path exists only inside a turn, plan_key.py). In the morning each
person's own newest openings go once although they are cold, so the day's first words are not the slow ones: one for each
way they talk to her (aloud or typed, a talk or something to do), since each has its own tools or text and none helps
another. Of 43 mornings to 12/30 only 13 began the way the night before had ended. They are kept
PERSON_TIMES as long as the others: of 30 mornings to 12/28, 10 began within 12 hours of his last word and 29 within 30.

AFTER A RESTART (12/24) the keeper knows no opening, so it writes down which ones people really used: not their text, only
who asked, where and how (v2_followup_state, WHICH). A few seconds after the next start each is made again by the code that
is running now (her real graph, up to the point where the model would be asked: `_look`) and sent once. An opening is
written down only after that very remake gave the same key and text as the turn's own, so what can't be remade is left out.
All of this is the process that answers people at the door (cli --serve: voice, glasses, desk, the DMs that come through
it). A process of its own, like --discord, starts as before.

Off unless WARM_HEADS is on: `note` is then a no-op and no thread runs. Only with PROMPT_CONTEXT_TRAILING: without it a
thread's first prompt carries the clock and her memories in its opening, which is never the same twice."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langgraph.config import get_config

from aerys_v2.state import HOUSEHOLD_VOICE_ID

log = logging.getLogger(__name__)

REFRESH_AFTER_S = 50 * 60       # of the hour it is kept for; a check a minute never misses it
KEPT_S = 59 * 60                # past this it has gone cold: a refresh would only pay for reading it again
MIN_TOKENS = 15_000             # what the service kept for the call, TOOLS INCLUDED: less is quick to read again. (Counting the
                                # opening's own letters was wrong: hers are 9,000 to 18,000, the 25,000 tokens of tools stand before it.)
PERSON_TIMES = 2.5              # a person's own newest opening outlasts the idle limit this many times (12 h: 30 h)
MAX_HEADS = 10                  # his and hers, each way they talk to her, and the shared room's
FIRST_CHECK_S = 5.0             # after a start: soon, but not in the way of it
ROOM_MB = 1200                  # free memory a warm-up after a restart wants: it starts a process of about 200 MB, in the very
                                # minute an update runs its checks, and the machine froze once from too little (12/23 20:43)
SPARE_MB = 600                  # under this nothing is sent at all: each opening kept in use also keeps its process, and those are the
                                # first the machine can have back (review 12/30)
COLD_TRIES = 10                 # after a start the way out may not be back yet (a power cut): one try a minute, this many
WHICH = "warm_openings"         # v2_followup_state: the openings in use, as recipes (never their text)
ASK = {"type": "text", "text": "\n(No one is talking. Answer with a single full stop.)"}


@dataclass
class _Head:
    block: dict
    ask: Callable[[list[dict]], dict | None]
    used: float                 # the last call that carried it, a turn's or a refresh
    talked: float = field(default=0.0)      # the last turn that carried it
    recipe: dict | None = None  # who asked, where and how: enough to make it again after a restart
    proven: bool | None = None  # made again from the recipe it came out the same; None = not looked at yet
    cold: bool = False          # made again after a restart, or the morning's first, and not sent yet
    tries: int = 0              # how often sending it then failed


#: Set while an opening is made again: the plan's model puts (itself, the blocks) here and asks nothing (oauth_model).
_LOOKING: ContextVar[list | None] = ContextVar("warm_heads_looking", default=None)
looking = _LOOKING.get


class _PlanOnly(BaseCallbackHandler):
    """While looking, a model that would really be asked (the paid key's, the local one) is refused before it is."""
    raise_error = run_inline = True

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        if (kwargs.get("invocation_params") or {}).get("_type") not in ("claude-oauth-sdk", "local-failover"):
            raise RuntimeError("a warm-up only looks at the plan's openings")


def _recipe(partial: bool) -> dict | None:
    """What it takes to make this turn's opening again, read inside the turn; None outside a graph."""
    try:
        config = get_config()
        conf = config["configurable"]
        return json.loads(json.dumps({"node": config["metadata"]["langgraph_node"], "partial": partial, "conf": {
            k: conf[k] for k in ("identity", "thread_id", "specialist", "tier") if k in conf}}))
    except (RuntimeError, KeyError, TypeError, ValueError):
        return None


def _person(recipe: dict | None) -> str | None:
    """Whose own conversation this is. None for a guest or a voice nobody placed, and for what is no person talking: her
    heartbeat, the morning bell, Kael's threads. Those carry the owner's id too, so the thread has to be his own."""
    conf = (recipe or {}).get("conf") or {}
    who = str((conf.get("identity") or {}).get("user_id") or "")
    return who if who and not who.startswith("voice-") and str(conf.get("thread_id")).startswith(f"person:{who}") else None


def _way(recipe: dict) -> tuple:
    """How they talked to her, as far as it changes her opening: aloud, in a room without a wake word, something to do."""
    conf = recipe["conf"]
    who = conf.get("identity") or {}
    return who.get("voice") is True, who.get("ambient") is True, conf.get("specialist") is True


def _own(heads: dict[tuple, _Head]) -> set[tuple]:
    """Each person's newest opening for each way they talk to her."""
    by_age = sorted(heads, key=lambda k: heads[k].talked)
    return set({(who, *_way(heads[k].recipe)): k for k in by_age if (who := _person(heads[k].recipe))}.values())


def _room(mb: int | None = None) -> bool:
    """Is there memory to spare (MB, else ROOM_MB)? True on a machine that doesn't say."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:")) >= (mb or ROOM_MB) * 1024
    except (OSError, StopIteration, ValueError):
        return True


def _rows(text: str | None) -> list[dict]:
    """The written list, newest first. What can't be read counts as not written: the next turns write it anew."""
    try:
        rows = [r for r in json.loads(text or "[]")
                if isinstance(r, dict) and isinstance(r.get("at"), (int, float)) and isinstance(r.get("recipe"), dict)]
    except (ValueError, TypeError):
        log.warning("warm head: the written list can't be read; starting a new one")
        return []
    return sorted(rows, key=lambda r: -r["at"])


def _key(key: tuple, head: dict) -> tuple:
    return (*key, hashlib.sha256(head["text"].encode()).hexdigest()[:16])


@dataclass
class Graphs:
    """Her graphs that answer people, and who may use the full one (the choice service._ask_turn makes)."""
    chat: object
    main: object = None
    guest: object = None
    household: object = None
    allowed: frozenset[str] | None = None

    def of(self, recipe: dict):
        if recipe["node"] == "chat":
            return self.chat.builder.compile()      # the same node without the saver: no thread is read or written
        person = (recipe["conf"].get("identity") or {}).get("user_id")
        if self.allowed is None or person in self.allowed:
            return self.main
        return self.household if person == HOUSEHOLD_VOICE_ID and self.household is not None else self.guest

    def remake(self, recipe: dict) -> tuple[tuple, dict, Callable]:
        """(key, opening, ask) as a turn with this recipe would send it now. Nothing is asked; raises if it can't be."""
        from aerys_v2.oauth_model import _schema_key, warm_client_for

        model, blocks = copy_context().run(_look, self.of(recipe), recipe["conf"])
        pool = warm_client_for(model.model, model.bound_tools, model.turn_timeout_s, partial=recipe["partial"])
        return _key((_schema_key(model.model, model.bound_tools),), blocks[0]), dict(blocks[0]), pool.refresh


def _look(graph, conf: dict) -> tuple:
    """Run her real graph up to the model: (the model, what it would have been asked). No trace of it either."""
    from openinference.instrumentation import suppress_tracing

    seen: list = []
    _LOOKING.set(seen)
    with suppress_tracing():
        graph.invoke({"messages": [HumanMessage(content=".")]},
                     {"configurable": json.loads(json.dumps(conf)), "callbacks": [_PlanOnly()]})
    return seen[0]


class HeadKeeper:
    """What to keep warm, and when. `clock` is monotonic seconds, `hour` the local hour (both injected in tests)."""

    def __init__(self, *, start_hour: int, end_hour: int, idle_stop_h: float,
                 clock: Callable[[], float] = time.monotonic, hour: Callable[[], int] | None = None,
                 graphs: Graphs | None = None, store=None) -> None:
        self._hours = (start_hour, end_hour)
        self._idle_stop_s = idle_stop_h * 3600
        self._clock = clock
        self._hour = hour or (lambda: datetime.now(ZoneInfo("America/New_York")).hour)
        self._heads: dict[tuple, _Head] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._night = False                     # the last check was outside the hours
        self._graphs, self._store = (graphs, store) if store is not None else (None, None)
        self._recalled = self._graphs is None   # nothing to make them with, or nowhere to write: as before
        self._written = float("-inf")           # the newest turn the written list knows

    def note(self, key: tuple, blocks: list[dict], ask: Callable[[list[dict]], dict | None], kept_tokens: int,
             recipe: dict | None = None) -> None:
        """A person's turn just used this opening, and the service holds KEPT_TOKENS of that call. ASK sends a refresh through the pool that turn used: usage counts, or
        None when the pool is busy (a turn is on it: try again at the next check). Openings are told apart by their text."""
        head = blocks[0] if blocks else {}
        if "cache_control" not in head or kept_tokens < MIN_TOKENS or len(blocks) < 2:
            return
        now = self._clock()
        key = _key(key, head)
        with self._lock:
            old = self._heads.get(key)
            proven = True if old and old.proven else None
            if old is None:
                log.info("warm head: keeping one more (%d letters, %d tokens with her tools)", len(head["text"]), kept_tokens)
            if old is not None and old.recipe:
                # Two pools share his opening, and one process is made ready after a restart. Once it was spoken aloud, it
                # is the speaking pool's: that is the answer somebody stands and waits for.
                aloud = bool(old.recipe.get("partial") or (recipe or {}).get("partial"))
                # In a shared room a clip nobody placed and his own voice send the same opening: it is his (review 12/28).
                if _person(recipe) and not _person(old.recipe):
                    proven = None                   # made again from his, to be sure
                elif old.proven or _person(old.recipe):     # still the one that was proven; only the pool may be another
                    recipe = old.recipe
                recipe = recipe and {**recipe, "partial": aloud}
            self._heads[key] = _Head(dict(head), ask, now, now, recipe, proven)
            own = _own(self._heads)             # a guest and a few threads of Kael's never push a person's out
            for old in sorted(self._heads, key=lambda k: (k in own, self._heads[k].talked))[:-MAX_HEADS]:
                del self._heads[old]

    def _about(self) -> bool:
        start, end = self._hours
        return start <= self._hour() < end

    def recall(self) -> None:
        """Once after a start, within the hours: make the openings people used again, to be sent once. `due` decides
        which: none that was last used too long ago, and past the night only each person's newest, as every morning."""
        if self._recalled or not self._about():
            return
        kept = _rows(self._store.get_state(WHICH))      # a database that is away raises here, and is asked again in a minute
        now, wall = self._clock(), time.time()
        self._recalled, self._written = True, now - (wall - kept[0]["at"]) if kept else self._written
        for row in kept:
            try:
                key, block, ask = self._graphs.remake(row["recipe"])
            except Exception as error:  # noqa: BLE001
                log.info("warm head: one could not be made again after the restart (%s)", type(error).__name__)
                continue
            with self._lock:                # a turn may have used it already: that one stands
                self._heads.setdefault(key, _Head(block, ask, now, now - (wall - row["at"]), row["recipe"], True, True))

    def write_down(self) -> None:
        """Which openings are in use, for the next start. Each is made again here first: only the same one counts."""
        if self._graphs is None or not self._recalled:
            return
        with self._lock:
            heads = dict(self._heads)
        for key, head in heads.items():
            if head.proven is None:
                try:
                    head.proven = self._graphs.remake(head.recipe)[0] == key
                except Exception:  # noqa: BLE001
                    head.proven = False
                if not head.proven:
                    log.info("warm head: one can't be made again after a restart (%d letters)", len(head.block["text"]))
        proven = [h for h in heads.values() if h.proven]
        newest = max((h.talked for h in proven), default=self._written)
        if newest > self._written:
            wall = time.time() - self._clock()
            self._store.set_state(WHICH, json.dumps([{"at": wall + h.talked, "recipe": h.recipe} for h in proven]),
                                  datetime.now(timezone.utc))
            self._written = newest

    def due(self) -> list[tuple]:
        if not self._about():
            self._night = True
            return []
        now = self._clock()
        with self._lock:
            own = _own(self._heads)
            for key, head in list(self._heads.items()):
                if now - head.talked >= self._idle_stop_s * (PERSON_TIMES if key in own else 1):
                    del self._heads[key]
            if self._night:
                self._night = False
                first = [k for k in self._heads if k in own] or sorted(self._heads, key=lambda k: self._heads[k].talked)[-1:]
                self._heads = {k: self._heads[k] for k in first}
                for head in self._heads.values():       # as after a restart: tried again when somebody is just talking to her
                    head.used, head.cold = now, True
                return list(self._heads)
            for key in [k for k, h in self._heads.items() if now - h.used >= KEPT_S and not h.cold]:   # cold: nothing to lose
                del self._heads[key]
            return [k for k, h in self._heads.items() if h.cold or now - h.used >= REFRESH_AFTER_S]

    def refresh(self) -> int:
        """Send every due opening once. Returns how many went. A failure is dropped: the next turn is only slower. Only
        one made again after a restart is tried again: right after a start the way out may not be back yet."""
        sent = 0
        for key in self.due():
            with self._lock:
                head = self._heads.get(key)
                if head is None:
                    continue
                block, ask, before = dict(head.block), head.ask, head.used
            if not _room(SPARE_MB):
                return sent                     # nothing at all; at the next check, a minute from now, it may be better
            if head.cold and not _room():
                log.info("warm head: waiting for memory before the next one")
                continue                        # only this one waits: those in use behind it have their process (review 12/30)
            began = self._clock()
            try:
                usage = ask([block, dict(ASK)])
            except Exception as error:  # noqa: BLE001
                log.info("warm head: not refreshed (%s)", type(error).__name__)
                head.tries += 1
                with self._lock:
                    if (self._heads.get(key) is head and head.used == before
                            and not (head.cold and head.tries < COLD_TRIES)):
                        del self._heads[key]
                continue
            if usage is None:
                continue                        # someone is talking to her on that pool; look again in a minute
            sent += 1
            with self._lock:
                if self._heads.get(key) is head and head.used == before:       # a turn may have used it meanwhile
                    head.used = began
            log.info("warm head: %s (%d letters, %.1f s, %s read from the warm copy, %s written)",
                     "ready again" if head.cold else "refreshed", len(block["text"]),
                     self._clock() - began, usage.get("cache_read_input_tokens"), usage.get("cache_creation_input_tokens"))
            head.cold = False
        return sent

    def run_forever(self, every_s: float = 60.0) -> None:
        wait = min(FIRST_CHECK_S, every_s)
        while not self._stop.wait(wait):
            wait = every_s
            for step in (self.recall, self.refresh, self.write_down):
                try:
                    step()
                except Exception:  # noqa: BLE001
                    log.warning("warm head: check failed", exc_info=True)

    def start(self) -> None:
        threading.Thread(target=self.run_forever, daemon=True, name="warm-heads").start()

    def stop(self) -> None:
        self._stop.set()


_KEEPER: HeadKeeper | None = None


def arm(settings, graphs: Graphs | None = None) -> HeadKeeper | None:
    """Start keeping, when the switch is on (cli --serve calls this once: only the container that answers people)."""
    global _KEEPER
    if not getattr(settings, "warm_heads", False) or _KEEPER is not None:
        return _KEEPER
    if not getattr(settings, "prompt_context_trailing", False):
        log.warning("warm heads: not started, PROMPT_CONTEXT_TRAILING is off (an opening is then never the same twice)")
        return None
    from aerys_v2.followups import PostgresFollowupStore

    store = PostgresFollowupStore(settings.database_url) if settings.database_url else None
    _KEEPER = HeadKeeper(start_hour=settings.warm_heads_start_hour, end_hour=settings.warm_heads_end_hour,
                         idle_stop_h=settings.warm_heads_idle_stop_h, graphs=graphs, store=store)
    _KEEPER.start()
    log.info("warm heads: on, %d:00 to %d:00", settings.warm_heads_start_hour, settings.warm_heads_end_hour)
    return _KEEPER


def on() -> bool:
    return _KEEPER is not None


def note(key: tuple, blocks: list[dict], ask: Callable[[list[dict]], dict | None], kept_tokens: int,
         partial: bool = False) -> None:
    """Called after a successful model call. Only a turn somebody is waiting on counts (TURN_FLAGS, as plan_key)."""
    if _KEEPER is None:
        return
    from aerys_v2.factory import TURN_FLAGS

    if TURN_FLAGS.get() is None:
        return
    try:
        _KEEPER.note(key, blocks, ask, kept_tokens, _recipe(partial))
    except Exception:  # noqa: BLE001
        log.warning("warm head: not noted", exc_info=True)
