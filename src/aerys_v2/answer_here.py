"""A late answer that goes back down the channel it was asked on (#361, Chris 1/1/2027: "follow ups dont seem to work").

When she does something for him she answers twice: a short line now, the outcome a moment later, announced on the speaker
he talked to. His watch is no speaker Home Assistant can announce on, so the outcome went to Discord. For the devices in
VOICE_ANSWER_HERE_DEVICES the streaming door (/ask/stream) stays open until the turn is really over, and the outcome goes
into that same stream: the watch speaks it, shows it, and can listen again after a question.

`Here` is one turn's open channel. service.py says expect() when something is still to come, say() with the words and
finish() when that part is done; the door (transports/http_api.py) hands the words on. A channel that is gone (he closed
the app) takes no words: say() is False and they go the way they always went.
"""

from __future__ import annotations

import contextvars
import queue
import threading

#: The open channel of the turn this context belongs to. None everywhere but on a listed device's streaming turn.
HERE: contextvars.ContextVar = contextvars.ContextVar("answer_here", default=None)
#: How long a turn may keep its channel open. Home Assistant gives a voice run five minutes in all.
HOLD_S = 240.0
#: Home Assistant's side gives up after 20 s without a line, so an open channel says that it is still there.
BEAT_S = 5.0
#: How long the door has to hand her words on before they count as not taken.
TAKEN_S = 12.0


class _Said:
    def __init__(self, text: str) -> None:
        self.text, self.taken, self.withdrawn = text, threading.Event(), False


class Here:
    def __init__(self, device_id: str, events: queue.Queue, *, mic=None) -> None:
        self.device_id, self.events = str(device_id), events
        self.mic = mic or (lambda: False)       # whether a question of hers here opens the microphone again
        self.may_listen = False                 # the door's word on that for THIS speaker, by the rule of any answer of hers
        self.last = ""                          # her last words that were taken
        self._lock, self._open, self._waiting = threading.Lock(), True, 0

    def expect(self) -> None:
        with self._lock:
            self._waiting += 1

    def finish(self) -> None:
        with self._lock:
            self._waiting -= 1
        self.events.put(("settled", None))

    def waiting(self) -> bool:
        with self._lock:
            return self._waiting > 0

    def say(self, text: str, device_id: str | None) -> bool:
        """Hand TEXT to the open channel. False when it is closed, for another device, or nobody took the words."""
        if str(device_id or "") != self.device_id or not (text or "").strip():
            return False
        said = _Said(text)
        with self._lock:
            if not self._open:
                return False
            self.events.put(("late", said))
        if said.taken.wait(TAKEN_S):
            return True
        with self._lock:
            if said.taken.is_set():
                return True
            said.withdrawn = True               # they go another way now; the door must not say them too
            return False

    def take(self, said: _Said) -> bool:
        """The door is about to hand SAID on. False when it was given up meanwhile."""
        with self._lock:
            return not said.withdrawn

    def taken(self, said: _Said) -> None:
        with self._lock:
            self.last = said.text
            said.taken.set()

    def close(self) -> None:
        with self._lock:
            self._open = False


def devices_from(settings) -> frozenset[str]:
    """voice_answer_here_devices (csv of device ids) as a set; empty by default."""
    raw = str(getattr(settings, "voice_answer_here_devices", "") or "") if settings is not None else ""
    return frozenset(d.strip() for d in raw.split(",") if d.strip())


def plain(piece: str) -> str:
    """PIECE without the emotion tags, for a device that also SHOWS her words. Unlike the whole-text version it keeps the
    spaces at both ends: pieces are put together again on the other side."""
    from aerys_v2.service import strip_emotion_tags

    bare = strip_emotion_tags(piece)
    if bare == piece or not bare:
        return bare
    lead = piece[:len(piece) - len(piece.lstrip())]
    return lead + bare.strip() + piece[len(piece.rstrip()):]


def watched(fn):
    """FN, a turn's background part, with the channel told when it is over, whatever happened in it."""
    here = HERE.get()
    if here is None:
        return fn
    here.expect()

    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            here.finish()

    return run
