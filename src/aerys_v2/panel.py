"""The panel face seam — her desk avatar mirrors what the brain is doing.

The reTerminal panel is deliberately dumb: it loops one MJPEG face state and
exposes ``POST /state`` to swap it. This module is the brain-side half: a
single fire-and-forget callable the service layer pokes at three phases of a
turn — ``working`` (tools are grinding), ``speaking`` (words are leaving for a
speaker), ``idle`` (the turn settled). The mood baked into the reply's
ElevenLabs emotion tags picks WHICH face; the phase picks idle-vs-speaking.

Design constraints, in order:
- NEVER touch the hot path: every HTTP send happens on a daemon thread with a
  short timeout, and every failure is swallowed to a debug log. A dark panel
  must cost nothing; a slow panel must cost nothing.
- The panel owns no timing. TTS playback duration is invisible to the brain
  (the voice pipeline speaks the returned text after we've moved on), so a
  ``speaking`` push schedules its own flip back to the idle face after a
  length-based estimate — cancelled the moment any newer push lands.
- Unknown states 404 on the panel and she keeps her current face; a missing
  clip is cosmetic, never an error.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Callable

log = logging.getLogger(__name__)

# Face states installed on the panel's SD card (finish.sh -> /faces/*.mjpeg).
# Moods without a speaking variant fall back to the nearest one that reads
# right in motion: grumpy speaks as neutral (deadpan).
_IDLE = {
    "neutral": "neutral_idle",
    "happy": "happy_idle",
    "celebrate": "happy_idle",
    "playful": "playful_idle",
    "grumpy": "grumpy_idle",
    "surprised": "surprised",
    "affection": "heart_emote",
    "concern": "neutral_idle",
    # 8/04 sprite drop (Veo batch): dedicated faces for moods that used to
    # borrow a neighbor's — laughter wore "happy", deadpan wore "grumpy".
    "laughing": "laughing",
    "unimpressed": "unimpressed_dead",
}
_SPEAKING = {
    "neutral": "neutral_speaking",
    "happy": "happy_speaking",
    "celebrate": "clap",
    "playful": "playful_speaking",
    "grumpy": "neutral_speaking",
    "surprised": "surprised",
    "affection": "heart_hands",
    "concern": "concerned_speaking",
    # A laugh keeps laughing while she talks; deadpan delivery IS the joke.
    "laughing": "laughing",
    "unimpressed": "unimpressed_dead",
}
# 10/28 HeyGen faces: use the previous face until the new clip is mapped.
_FACE_FALLBACKS = {
    "clap": "happy_speaking",
    "playful_speaking": "happy_speaking",
    "heart_hands": "heart_emote",
    "concerned_speaking": "neutral_speaking",
}
# 10/28 HeyGen faces: the heart-hands clip runs ~6 s; finish before the gentle hold.
HEART_HANDS_S = 6.5
# 10/28 The clap clip runs ~6.6 s; finish before settling happy.
CLAP_S = 6.6


def _minimum_hold_s(state: str) -> float:
    # 10/28 Read clip minimums at call time so timing overrides take effect.
    return {"heart_hands": HEART_HANDS_S, "clap": CLAP_S}.get(state, 0.0)


# Owner ask 2026-09-26: the landscape coffee clip ("working") was so unlike her other
# faces that it was unsettling when it popped up. Tool time now wears her own portrait
# "thinking" loop (finger on chin, eyes up), which also has world versions.
WORKING_STATE = "thinking"

# ElevenLabs v3 emotion tags -> mood. First recognized tag in the text wins —
# the polisher leads with the dominant emotion, so first is most representative.
_TAG_MOODS = {
    # neutral is mapped explicitly so a leading calm tag WINS over a later
    # colorful one — the polisher leads with the dominant emotion.
    "neutral": ("softly", "calmly", "gently", "thoughtfully", "quietly", "evenly"),
    "happy": (
        "warmly", "happily", "cheerfully",
        "delighted", "brightly",
    ),
    # 10/28 Celebrating replies clap before settling happy.
    "celebrate": (
        "excitedly", "excited", "proudly", "triumphantly", "cheering", "celebrating",
    ),
    # Split from happy 8/04: these words now have their own face.
    "laughing": ("laughs", "laughing", "giggles", "giggling", "chuckles"),
    "playful": ("playfully", "teasing", "teasingly", "mischievously", "smirks", "slyly"),
    "grumpy": (
        "annoyed", "frustrated", "grumbles", "sighs", "exasperated",
    ),
    # Split from grumpy 8/04: dry delivery gets the disappointment ladder.
    "unimpressed": ("deadpan", "flatly", "sarcastically", "dryly", "unimpressed"),
    "surprised": ("surprised", "gasps", "shocked", "amazed", "astonished"),
    "affection": ("lovingly", "affectionately", "tenderly", "adoringly"),
    "concern": ("reassuringly", "sympathetically", "comfortingly", "concerned", "worriedly"),
}
_WORD_TO_MOOD = {
    word: mood for mood, words in _TAG_MOODS.items() for word in words
}
_TAG_RE = re.compile(r"\[([a-z][a-z ]*)\]")
_HEART_RE = re.compile("[❤\U0001f49a\U0001f496\U0001f5a4\U0001f49c\U0001f970\U0001f60d\U0001f497]")


def mood_of(text: str) -> str:
    """Extract the mood a reply should wear on the panel.

    Emotion tags only appear on voice-styled replies; text replies usually
    carry none and read neutral — except hearts, which are unambiguous enough
    to earn the heart_emote on any channel.
    """
    for match in _TAG_RE.finditer(text or ""):
        for word in match.group(1).split():
            mood = _WORD_TO_MOOD.get(word)
            if mood is not None:
                return mood
    if _HEART_RE.search(text or ""):
        return "affection"
    return "neutral"


# The ceiling on the speaking estimate. It was 20 s until 2026-11-28: a 437-character
# reply played for 28 s on the office satellite while the estimate stopped at 20, so her
# face and the desk mirror went quiet 7 s before she did. The per-character rate was right
# (it predicted 27.7 s); only the ceiling was wrong. 100 s covers the longest caption
# (1600 characters). A newer push still cancels the hold at once.
_SPEAKING_CAP_S = 100.0
# The longest speaking hold that is still treated as an acknowledgement ("On it, one sec") that the
# working face should wait for. Longer than this is a real reply.
_ACK_HOLD_S = 8.0


def speaking_estimate_s(text: str) -> float:
    """Rough TTS playback duration for the speaking->idle auto-flip.

    Tags are stripped first (spoken silently as emotion). ~16-18 chars/sec is
    typical conversational TTS; clamp so one-word acks still hold the speaking
    face a beat and rambles don't pin it for a minute.
    """
    visible = _TAG_RE.sub("", text or "")
    return max(2.5, min(_SPEAKING_CAP_S, 1.5 + len(visible) / 16.0))


# The panel's LVGL Montserrat font covers printable ASCII — emojis and exotic
# glyphs render as gaps. Curly punctuation gets flattened, everything else
# non-ASCII drops. Length cap raised 220 -> 1600 for polish8 (8/15): the strip
# credits-scrolls long text at reading pace now — the panel is the owner's
# office conversation surface, not a glance band. The cap that remains is a
# sanity belt against pathological rambles, not a display rule.
_CAPTION_CHARS = 1600
_CAPTION_FLATTEN = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"',
     "—": "-", "–": "-", "…": "..."}
)


def caption_of(text: str) -> str:
    """Panel-safe caption from a spoken reply: tags stripped, punctuation
    flattened, non-ASCII dropped, whitespace collapsed, length-capped."""
    visible = _TAG_RE.sub("", text or "").translate(_CAPTION_FLATTEN)
    ascii_only = visible.encode("ascii", "ignore").decode()
    collapsed = " ".join(ascii_only.split())
    if len(collapsed) > _CAPTION_CHARS:
        collapsed = collapsed[: _CAPTION_CHARS - 3].rstrip() + "..."
    return collapsed


def parse_face_map(csv: str) -> dict[str, str]:
    """PANEL_FACE_MAP ('state=file,...') -> {state: file}; malformed pairs are skipped."""
    out: dict[str, str] = {}
    for part in (csv or "").split(","):
        state, sep, file = part.strip().partition("=")
        if sep and state.strip() and file.strip():
            out[state.strip()] = file.strip()
    return out


#: As much of what he said as his desktop shows above her answer.
HEARD_CHARS = 300


class FacePusher:
    """Callable seam: ``push(phase, text)`` with phase in working|speaking|idle.

    Consecutive duplicate states are skipped (a chat flurry shouldn't restart
    her idle loop), sends ride daemon threads, and a speaking push arms a timer
    that settles her back to the matching idle face — any newer push cancels it.
    """

    _RETRY_S = 5.0        # how long after a push the panel missed it is sent once more

    def __init__(self, url: str, *, client=None, async_send: bool = True,
                 face_map: dict[str, str] | None = None,
                 mirror_url: str | None = None,
                 voice_link: Callable[[], str | None] | None = None, owner_id: str | None = None) -> None:
        import httpx

        self._url = url
        # A second listener for the same pushes (owner ask 2026-11-27: his desktop
        # reacts when he talks to her on the office satellite, and prints her words).
        # It gets the state name as it stands before the send-time face remap (so
        # after the fallbacks above, which follow what the panel can show), and the
        # same caption. Sent after the panel's post on the same thread, with its own
        # swallow: a dark desktop costs the panel nothing and the turn nothing.
        self._mirror_url = mirror_url or None
        # Latest wins on the mirror. Each send takes a number in the order the pushes
        # were decided; a send that was held up behind a slow panel and arrives after
        # a newer one is dropped, so the mirror can never end on stale words.
        self._mirror_lock = threading.Lock()
        # Where her real voice is playing from, asked only for the mirror and only when
        # she is speaking (see tts_link). None = the mirror gets no audio address.
        self._voice_link = voice_link
        self._owner_id = str(owner_id or "")
        self._last_voice_link: str | None = None
        self._mirror_seq = 0
        self._mirror_sent = 0
        # Renames applied at send time only, so moods, dedup and the settle flip all
        # keep reasoning in her state names (see Settings.panel_face_map).
        self._face_map = dict(face_map or {})
        self._client = client or httpx.Client(timeout=2.0)
        self._async = async_send
        self._lock = threading.Lock()
        self._last_state: str | None = None
        self._last_caption = ""
        self._last_heard = ""
        self._gen = 0
        self._timer: threading.Timer | None = None
        self._timer_fires_at = 0.0
        self._hold_is_ack = False

    def hearing(self, identity: dict, words: str) -> Callable[[str, str], None]:
        """This pusher for ONE spoken turn of his: her answer reaches his desktop with the words she heard above it, so he
        sees what she took him to say (the owner, 12/26 23:33). Only the desktop gets them, never the wall panel, and only
        when the voice was surely his: not somebody else's, and not a turn that is his by default, however likely (somebody
        who speaks right after him is taken for him: outside review 12/27)."""
        from .state import VOICE_OWNER_ASSUMED_KEY

        his = (bool(self._owner_id) and str(identity.get("user_id") or "") == self._owner_id
               and not identity.get(VOICE_OWNER_ASSUMED_KEY))
        heard = " ".join(str(words or "").split())[:HEARD_CHARS] if his else ""
        return lambda phase, text="": self(phase, text, heard) if heard else self(phase, text)

    def __call__(self, phase: str, text: str = "", heard: str = "") -> None:
        try:
            mood = mood_of(text)
            if phase == "working":
                state = WORKING_STATE
            elif phase == "speaking":
                state = _SPEAKING.get(mood, "neutral_speaking")
            else:
                state = _IDLE.get(mood, "neutral_idle")
            # 10/28 HeyGen faces: dedup and timing use the available face.
            if state not in self._face_map:
                state = _FACE_FALLBACKS.get(state, state)
            # Her words ride the speaking push into the panel's top strip;
            # every other phase clears the caption (the strip falls back to
            # timer/glance).
            caption = caption_of(text) if phase == "speaking" else ""

            now = time.monotonic()
            with self._lock:
                if phase == "working" and self._timer_fires_at > now and self._hold_is_ack:
                    # She's mid-ack ("On it — one sec"): let the speaking face
                    # finish its estimated run, THEN switch to the working face.
                    # The pending flip is re-aimed at working instead of idle.
                    self._arm_timer(self._timer_fires_at - now, WORKING_STATE)
                    return
                self._gen += 1      # invalidate any pending deferred send
                self._cancel_timer()
                # A same-state push with NEW words must still go out — the
                # caption is part of what the panel shows.
                heard = heard if caption else ""
                dup = state == self._last_state and caption == self._last_caption and heard in ("", self._last_heard)
                self._last_state = state
                self._last_caption = caption
                self._last_heard = heard
                if phase == "speaking":
                    # Settle back to this mood's idle face when the words run out.
                    delay = max(speaking_estimate_s(text), _minimum_hold_s(state))
                    # Only a short line is an acknowledgement worth waiting out. A long reply still
                    # holding the speaking face when new work starts means he cut in on her: the
                    # working face goes up now, not after the old reply's estimate runs out.
                    self._hold_is_ack = delay <= _ACK_HOLD_S
                    self._arm_timer(
                        delay, _IDLE.get(mood, "neutral_idle")
                    )
            if not dup:
                self._send(state, caption, heard)
        except Exception:  # the panel must never cost a turn anything
            log.debug("face push failed (harmless)", exc_info=True)

    def _arm_timer(self, delay: float, state: str) -> None:
        # Caller holds the lock. One pending deferred send at a time.
        if self._timer is not None:
            self._timer.cancel()
        self._gen += 1
        timer = threading.Timer(delay, self._deferred_send, (self._gen, state))
        timer.daemon = True
        timer.start()
        self._timer = timer
        self._timer_fires_at = time.monotonic() + delay

    def _cancel_timer(self) -> None:
        # Caller holds the lock.
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._timer_fires_at = 0.0

    def _deferred_send(self, gen: int, state: str) -> None:
        try:
            with self._lock:
                if gen != self._gen:
                    return  # a newer push owns the face now
                self._timer = None
                self._timer_fires_at = 0.0
                # The idle flip also wipes the words off the strip — send even
                # on a same-state flip if a caption is still showing.
                if state == self._last_state and self._last_caption == "":
                    return
                self._last_state = state
                self._last_caption = ""
            self._send(state, "")
        except Exception:
            log.debug("face deferred push failed (harmless)", exc_info=True)

    def _send(self, state: str, caption: str = "", heard: str = "") -> None:
        with self._mirror_lock:
            self._mirror_seq += 1
            seq = self._mirror_seq
        if self._async:
            threading.Thread(
                target=self._post, args=(state, caption, seq, heard), daemon=True
            ).start()
        else:
            self._post(state, caption, seq, heard)

    def _missed(self, body: dict, seq: int) -> None:
        """A face the panel didn't take (it answers one request at a time, and a long face upload holds the line):
        forget it was shown, so the same push isn't skipped as a duplicate, and send it once more if nothing newer
        came (12/24: she sat "thinking" at his desk long after she had answered)."""
        def again() -> None:
            if seq != self._mirror_seq:
                return
            try:
                self._client.post(self._url, json=body)
            except Exception:
                log.debug("panel still unreachable (harmless)", exc_info=True)

        with self._lock:
            if seq != self._mirror_seq:         # a newer push owns the face now
                return
            self._last_state, self._last_caption = None, ""
        retry = threading.Timer(self._RETRY_S, again)
        retry.daemon = True
        retry.start()

    def _post(self, state: str, caption: str = "", seq: int = 0, heard: str = "") -> None:
        try:
            body: dict = {"state": self._face_map.get(state, state)}
            if caption:
                body["text"] = caption
            r = self._client.post(self._url, json=body)
            missed = getattr(r, "status_code", 200) >= 500
        except Exception:
            log.debug("panel unreachable (harmless)", exc_info=True)
            missed = True
        if missed:
            self._missed(body, seq)
        if self._mirror_url:
            try:
                mirrored: dict = {"state": state}
                if caption:
                    mirrored["text"] = caption
                    if heard:
                        mirrored["heard"] = heard
                with self._mirror_lock:
                    if seq < self._mirror_sent:
                        return  # a newer push already reached the mirror
                    self._mirror_sent = seq
                    self._client.post(self._mirror_url, json=mirrored)
            except Exception:
                log.debug("panel mirror unreachable (harmless)", exc_info=True)
                return
            # Her words are delivered. Only now ask the house where her voice is, and send that as a
            # message of its own: a slow answer can delay nothing, and if anything newer has gone to the
            # mirror meanwhile the address is simply not sent.
            if caption and self._voice_link is not None:
                try:
                    link = self._voice_link()
                    if link:
                        with self._mirror_lock:
                            # One sound belongs to one reply. A follow-up spoken moments after an
                            # acknowledgement has no sound of its own to find, and must not be given
                            # the acknowledgement's a second time.
                            if seq == self._mirror_sent and link != self._last_voice_link:
                                self._last_voice_link = link
                                self._client.post(self._mirror_url, json={"state": state, "audio": link})
                except Exception:
                    log.debug("voice address not sent (harmless)", exc_info=True)


def build_face_pusher(
    url: str | None, *, client=None, async_send: bool = True,
    face_map: dict[str, str] | None = None, mirror_url: str | None = None,
    voice_link: Callable[[], str | None] | None = None, owner_id: str | None = None,
) -> Callable[[str, str], None] | None:
    """None unless a panel URL is configured — the standard optional-seam arming
    pattern. The URL lives in the environment (PANEL_STATE_URL), never in code:
    it's a LAN address and this repo is public."""
    if not url:
        return None
    return FacePusher(url, client=client, async_send=async_send, face_map=face_map,
                      mirror_url=mirror_url, voice_link=voice_link, owner_id=owner_id)


class TimerStrip:
    """The strip's middle-priority slot: an active-timer line on the panel.

    ``(seconds, desc, label, device)`` adds a timer; the line shows the next one to ring, "Timer 15 minutes
    'pasta' — rings 7:47 PM", and moves on to the one after it shortly after ring time. ``(None, "", label,
    device)`` takes one away (cancel). 12/24: it keeps a list, the way the hallway's mirror does; with one slot,
    cancelling the laundry blanked the pasta.
    Same contract as everything panel-shaped: fire-and-forget daemon threads,
    every failure swallowed — the strip must never cost a timer turn anything.
    """

    _CLEAR_GRACE_S = 90.0  # the ring itself deserves a moment on the strip

    def __init__(self, strip_url: str, *, client=None, async_send: bool = True) -> None:
        import httpx

        self._url = strip_url
        self._client = client or httpx.Client(timeout=2.0)
        self._async = async_send
        self._lock = threading.Lock()
        self._post_lock = threading.Lock()
        self._timers: list[dict] = []           # ends (epoch s), desc, label, device
        self._clear_timer: threading.Timer | None = None

    def __call__(self, seconds: int | None, desc: str = "", label: str = "", device: str = "") -> None:
        try:
            with self._lock:
                if seconds is None or seconds <= 0:
                    self._take_away(label, device)
                else:
                    self._timers.append({"ends": time.time() + seconds, "desc": desc, "label": label, "device": device})
            self._show()
        except Exception:
            log.debug("timer strip push failed (harmless)", exc_info=True)

    def _take_away(self, label: str, device: str) -> None:
        # Caller holds the lock. The same rule Home Assistant found it by: its name, else the one on the speaker
        # that asked, else the only one there is.
        if label:
            gone = [t for t in self._timers if t["label"].casefold() == label.casefold()]
            gone = [t for t in gone if t["device"] == device][:1] or gone[:1]
        else:
            gone = [t for t in self._timers if device and t["device"] == device] or self._timers
        self._timers = [t for t in self._timers if t not in gone]

    def _line(self) -> str:
        """What the strip should say now; arms the look-again for when that timer has rung."""
        from datetime import datetime
        from zoneinfo import ZoneInfo

        with self._lock:
            now = time.time()
            self._timers = sorted((t for t in self._timers if t["ends"] + self._CLEAR_GRACE_S > now),
                                  key=lambda t: t["ends"])
            if self._clear_timer is not None:
                self._clear_timer.cancel()
                self._clear_timer = None
            if not self._timers:
                return ""
            first = self._timers[0]
            t = threading.Timer(first["ends"] + self._CLEAR_GRACE_S - now + 0.1, self._post)
            t.daemon = True
            t.start()
            self._clear_timer = t
        rings = datetime.fromtimestamp(first["ends"], ZoneInfo("America/New_York"))
        named = f" '{first['label']}'" if first["label"] else ""
        return f"Timer {first['desc']}{named} - rings {rings.strftime('%-I:%M %p')}"

    def _show(self) -> None:
        if self._async:
            threading.Thread(target=self._post, daemon=True).start()
        else:
            self._post()

    def _post(self) -> None:
        try:
            with self._post_lock:       # one at a time, each with the line as it stands: the last one is the truth
                self._client.post(self._url, json={"timer": self._line()})
        except Exception:
            log.debug("panel unreachable (harmless)", exc_info=True)


def build_timer_strip(
    panel_state_url: str | None, *, client=None, async_send: bool = True
) -> Callable[[int | None, str, str, str], None] | None:
    """Timer-strip seam, armed off the SAME env knob as the face (the /strip
    endpoint lives beside /state on the panel)."""
    if not panel_state_url:
        return None
    strip_url = panel_state_url.replace("/state", "/strip")
    return TimerStrip(strip_url, client=client, async_send=async_send)
