"""Her long-term memory in a spoken conversation (#324).

Typed talk gives her what fits the sentence, found by an embedding call to an outside service: about 280 ms, nearly all
of it that call. By voice she had only the short profile, so "what did I want for my birthday?" asked in the kitchen
found nothing in front of her. The reply starts beside the router (speculation.py), so there is no quiet moment to hide
280 ms in: they would all land on her first word. So a voice turn gets it in two steps:

- her FIRST model pass: the profile and the memories found by the sentence's own words, one round trip to the database
  (services/context.build_word_context, with its own time limit);
- every LATER pass (a tool ran, there is time): the full recall, exactly as in typed talk, looked up once.

One TurnRecall per turn, made by the voice path and carried on that run's config only. It keeps whatever came back for
the rest of the turn, an empty or failed answer too: a database that is away is not asked again at every tool step.
(Typed talk still asks again there: a lookup that failed once may well work a second later, and nobody is standing and
waiting.)"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from aerys_v2.services.context import MEMORIES_HEAD, WordRecall, _is_uuid

log = logging.getLogger(__name__)

#: Where the prompt builder finds the turn's TurnRecall: in the run's configurable, under this key.
CONFIG_KEY = "voice_recall"


@dataclass(frozen=True)
class VoiceRecall:
    """What the main action graph carries (factory.action_stack_for; the guest, household and wake graphs have none).
    words None: VOICE_FULL_RECALL is off, the turn keeps the profile and only its log line is written."""
    words: Callable[..., WordRecall] | None
    shared_surfaces: frozenset[str] = frozenset()


def placed(identity: dict | None, thread_id: str = "", shared_surfaces: Iterable[str] = ()) -> bool:
    """Is this spoken line surely the person it is answered as? Voice ID scored it and named them, and neither of the
    two existing fences doubts it: her memory search's (unsure_who) and the household shelf's (voice_unplaced, the
    stricter one for his glasses). Everything else keeps the profile."""
    from aerys_v2.services.household import voice_unplaced
    from aerys_v2.services.recall_search import unsure_who

    ident = identity if isinstance(identity, dict) else {}
    speaker = ident.get("speaker") if isinstance(ident.get("speaker"), dict) else {}
    named = str(speaker.get("id") or "").strip().lower() not in ("", "unknown")
    return bool(ident.get("voice") and _is_uuid(ident.get("user_id")) and named
                and not voice_unplaced(ident) and not unsure_who(ident, thread_id, shared_surfaces))


def _remembers(block: str) -> bool:
    """Does the block hold memories (their own, or the household shelf's), not the profile alone?"""
    from aerys_v2.services.household import HOUSEHOLD_HEAD

    return MEMORIES_HEAD in block or HOUSEHOLD_HEAD in block


def begin(action_graph: object, configurable: dict, started: float) -> "TurnRecall | None":
    """The turn's recall, or None when this turn keeps the profile (or runs on a graph that has none)."""
    has = getattr(action_graph, "voice_recall", None)
    if not isinstance(has, VoiceRecall) or not placed(configurable.get("identity"),
                                                      str(configurable.get("thread_id") or ""), has.shared_surfaces):
        return None
    return TurnRecall(has.words, started)


class TurnRecall:
    def __init__(self, words: Callable[..., WordRecall] | None, started: float) -> None:
        self._words, self._started = words, started
        self._word: WordRecall | None = None
        self._full: str | None = None
        self._ms: dict[str, int] = {}
        self._first_words_ms: int | None = None

    @property
    def on(self) -> bool:
        return self._words is not None

    def block(self, *args, first: bool, full: Callable[..., str] | None, **shelf) -> str:
        """What she knows about them, for this pass. ARGS and SHELF are the memory call's own (person, sentence, privacy,
        the household shelf), so the fences that made them hold here unchanged."""
        if first or full is None:
            return self._by_words(*args, **shelf)
        if self._full is None:
            self._full = self._timed("full", full, "", *args, **shelf)
        # The full recall came back without memories (the service or the database was away): what the words found stays.
        if not _remembers(self._full) and self._word is not None and self._word.block:
            return self._word.block
        return self._full

    def _by_words(self, *args, **shelf) -> str:
        if self._word is None:
            self._word = self._timed("words", self._words, WordRecall("", note="failed"), *args, **shelf)
        return self._word.block

    def _timed(self, name: str, fn: Callable, failed, *args, **shelf):
        began = time.monotonic()
        try:
            return fn(*args, **shelf)
        except Exception:  # noqa: BLE001 - a lookup never costs the turn
            log.warning("voice recall: the %s lookup raised; going on without it", name, exc_info=True)
            return failed
        finally:
            self._ms[name] = round((time.monotonic() - began) * 1000)

    def spoke(self) -> None:
        """Her first words of the turn just went to the speaker."""
        if self._first_words_ms is None:
            self._first_words_ms = round((time.monotonic() - self._started) * 1000)

    def log(self) -> None:
        """One line per turn: times and counts, never a word of it."""
        if not self.on:
            words = "off"
        elif self._word is None:
            words = "never asked"
        else:
            words = f"{self._ms['words']} ms, {self._word.rows} rows" + (f" ({self._word.note})" if self._word.note else "")
        if self._full is None:
            full = "not needed"
        else:
            full = f"{self._ms['full']} ms, {'used' if _remembers(self._full) else 'no memories'}"
        # A reply that didn't stream is spoken whole once the turn is done, which is now.
        spoken = (f"{self._first_words_ms} ms" if self._first_words_ms is not None
                  else f"not streamed, ready at {round((time.monotonic() - self._started) * 1000)} ms")
        log.info("voice recall | by words: %s | full recall: %s | first words: %s", words, full, spoken)
