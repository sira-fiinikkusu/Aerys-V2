"""#330 (Chris 12/18 18:00, "the no-wake-word satellite project"): a satellite that listens without a wake word.

When his office satellite's "Listen without wake word" switch is on, every sentence the room says reaches the door.
Most of it isn't for her. His terms (18:00-18:22): mute wins (the firmware's job), "office for now", and nothing kept
that isn't for her. So this gate runs at the door, BEFORE the turn exists anywhere: no model call, no thread, no turn
record, no memory. What it keeps is the decision and a score (one log line), never the words.

How it decides (Jev judges, code decides; the TypeSafe rule):
  - A voice the door did not place as his (another enrolled voice, a guest, the household tier) is skipped here,
    with no outside call, UNLESS it says her real name (Chris 12/20, option B): then it is judged strictly (the
    cold bar, no follow-up leniency, and no answer when Jev can't judge), because talking ABOUT her is not talking
    TO her, and the name it needed to get in is no evidence on its own. The voices he approved for the room
    (voice_ambient_people) are judged like his.
  - Her own reply coming back through the mic is skipped (an echo of what she just said on this speaker).
  - Inside a follow-up window (she answered on this speaker moments ago) the turn is a reply to her unless Jev is
    very sure it isn't (the lenient D90 threshold).
  - Otherwise (a cold sentence) she answers only when Jev is fairly sure it was said to her, a bar that is lower
    when her name is in it. If Jev can't answer in time, a cold sentence is answered only when it has her name in
    it: in doubt, she stays quiet.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass

from aerys_v2.addressed_check import AddressedCheck, MODEL, SKIP_BELOW, TIMEOUT_S
from aerys_v2.jev import client_for

QUESTION_ID = "said_to_her_in_the_room"
QUESTIONS = {
    QUESTION_ID: {
        "type": "noul",
        "instructions": (
            "A microphone in a room picked up `heard`. Nobody said a wake word first: the people in the room talk "
            "to each other, take phone and video calls, and play videos, and every sentence reaches this check. "
            "The assistant is named Aerys (speech-to-text may spell it Aries, Iris, Eris, Ares or Harris). "
            "`she_said` is the assistant's last reply on this speaker, if any, and may be old or empty. "
            "Were the words in `heard` said to the assistant?"
        ),
        "criteria": {
            "true": "The speaker is addressing the assistant: a request or question for it (with or without its "
                    "name), or a direct reply to what it just said.",
            "false": "The speaker is talking to another person, on a call, to themselves, reading aloud, or the "
                     "words come from a video or TV, and they are not a request to the assistant.",
        },
    }
}

#: The names speech-to-text writes for hers (the stop list in http_api uses the same set).
# 12/18 trial: the local whisper also writes her as "Aerith" (a Final Fantasy name it knows better); only his
# voice ever passes on the name, so a near spelling costs little.
_NAME = re.compile(r"\b(aerys|aeris|aerith|aereth|erith|aries|arys|aris|arris|airis|ayris|ayres|iris|eris|ares|harris)\b", re.I)


def names_her(text: str) -> bool:
    return bool(_NAME.search(str(text or "")))


#: 12/20 (Chris, after two living-room wakes): the speech-to-text's name hint can turn a noise into a transcript that is
#: ONLY her name. Such a transcript, with no other word, is treated as noise at the door unless she spoke moments ago.
# 12/20 21:21: it also came out as "Aerys.  Aerys.  Aerys.  Aerys.  Aerys." (the hint word repeated): any number of names
# and nothing else is the same noise.
_ONLY_NAME = re.compile(r"^\W*(?:(?:hey\W+)?" + _NAME.pattern.replace("\\b", "") + r"\W*)+$", re.I)


def only_her_name(text: str) -> bool:
    """TEXT is her name and nothing else ("Aerys.", "Aeris?", "hey Aerys")."""
    return bool(_ONLY_NAME.match(str(text or "").strip()))


#: Chris 12/20 (option B): a voice he did not approve reaches her only by her REAL name, as a whole word. Not the
#: loose catcher above, which is loose on purpose for his own voice ("Arris" would catch a guest named Harris).
# 12/20 office test: the local whisper wrote her name "Aeris" in 3 of 3 of his sentences (even with the "Aerys." hint), so
# that spelling counts too. Still not the loose list (no "Aris"/"Arris"/"Harris"/"Iris"/"Aerith").
_REAL_NAME = re.compile(r"(?<![A-Za-z])ae(?:rys|ris)(?![A-Za-z])", re.I)


def says_her_real_name(text: str) -> bool:
    return bool(_REAL_NAME.search(str(text or "")))


#: #330, the last layer (Chris 12/20: "Aerys herself under the LangChain watch mode could determine not to respond if
#: it doesnt make sense"). On a turn the room's no-wake-word path let in (identity["ambient"]), she may answer with
#: this marker instead of words: nothing is spoken, nothing lands in her thread, no mic reopens. Not a bracket tag:
#: "[quietly]" is an emotion tag the speech engine performs, and the two must never be confused.
QUIET_MARKER = "<<QUIET>>"
#: Counts only at the START of her reply (after any emotion tags she put first). Anywhere else it is a slip, cleaned
#: out of what is said, and the words around it are her answer.
_QUIET_AT_START = re.compile(r"^\s*(?:\[[^\]\n]{1,40}\]\s*)*<<\s*quiet\s*>>", re.I)
_QUIET_ANYWHERE = re.compile(r"<<\s*quiet\s*>>", re.I)
#: Inside the turn only (never from the model, never said): she answered with the quiet marker after a tool had run.
#: What she did must not go unrecorded, so that turn lands in her thread and the record with QUIET_ACTED_REPLY as her
#: reply, and nothing is spoken.
QUIET_ACTED = "<<QUIET:ACTED>>"
QUIET_ACTED_REPLY = "(I stayed quiet.)"
#: The turn record's marker for a turn she chose to stay quiet on (no words in the row: nothing kept that isn't for her).
AMBIENT_QUIET_MARKER = "ambient_quiet"


def chose_quiet(reply: str) -> bool:
    """She answered with the quiet marker: the words she heard were not for her."""
    return bool(_QUIET_AT_START.match(str(reply or "")))


_TAGS_ONLY = re.compile(r"^\s*(?:\[[^\]\n]{1,40}\]\s*)+$")


def only_tags(text: str) -> bool:
    """TEXT is emotion tags and nothing else so far (whatever follows may still be the quiet marker)."""
    return bool(_TAGS_ONLY.match(str(text or "")))


def without_quiet(text: str) -> str:
    """TEXT with any stray quiet marker taken out (never spoken, never shown)."""
    return _QUIET_ANYWHERE.sub("", str(text or ""))


_WORD = re.compile(r"[a-z0-9']+")


def echoes_her(heard: str, said: str) -> bool:
    """Her own words coming back through the mic, even a short reply or a question (Neon 12/18): at least three words
    heard, and an IN-ORDER run of at least three of her words makes up at least 80% of them. Order matters (Neon r2):
    "yes do that" is his, even if a long reply of hers happened to contain those three words somewhere. The caller
    checks only right after she spoke (the follow-up window), never against an old reply."""
    words = _WORD.findall(str(heard or "").lower())[-60:]
    hers = _WORD.findall(str(said or "").lower())[-800:]
    if len(words) < 3 or not hers:
        return False
    best, prev = 0, [0] * (len(hers) + 1)
    for w in words:
        cur = [0] * (len(hers) + 1)
        for j, h in enumerate(hers, 1):
            if h == w:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best >= 3 and best >= 0.8 * len(words)


@dataclass(frozen=True)
class Verdict:
    answer: bool
    why: str
    p: float | None = None


def decide(p: float | None, *, follow_up: bool, named: bool, answer_at: float, answer_named_at: float) -> Verdict:
    """The decision, in code, from Jev's chance that the words were said to her (None = no answer in time)."""
    if follow_up:
        if p is None:
            # Neon 12/18: answering every sentence while Jev is down would renew the window with each reply. In doubt,
            # only her name answers, as for a cold sentence.
            return Verdict(named, "her name, no judge" if named else "no judge, no name", None)
        if p < SKIP_BELOW:
            return Verdict(False, "not a reply to her", p)
        return Verdict(True, "a reply to her", p)
    if p is None:
        return Verdict(named, "her name, no judge" if named else "no judge, no name", None)
    bar = answer_named_at if named else answer_at
    return Verdict(p >= bar, "said to her" if p >= bar else "not said to her", p)


def speaking_s(reply: str) -> float:
    """About how long she takes to say this reply aloud: ~2.5 words a second plus a moment for the voice to
    start, capped so a very long answer can't hold the lenient window open for minutes."""
    words = len(str(reply or "").split())
    return min(90.0, 1.5 + words / 2.5) if words else 0.0


#: The door's memory of what she said on each speaker (AmbientGate.replied), told of follow-ups too: those are spoken
#: long after /ask has answered, by the turn's own thread.
_told_of_followups = None


def on_follow_up(tell) -> None:
    global _told_of_followups
    _told_of_followups = tell


def she_said(device_id: str | None, words: str, left_s: float | None = None) -> None:
    """A spoken follow-up went out on this speaker. Never raises: her memory of it can't cost a turn."""
    if _told_of_followups is not None and device_id:
        try:
            _told_of_followups(device_id, words, left_s)
        except Exception:  # noqa: BLE001
            logging.getLogger(__name__).warning("ambient: a follow-up wasn't noted", exc_info=True)


#: Two speakers that hear one sentence finish it at slightly different moments (12/29: one second apart, twice).
SAME_SENTENCE_S = 4.0


class OneRoom:
    """Which person began a turn on which speaker, just now (RAM only; who and when, never words). Nobody talks to two rooms
    at once: what another open microphone hears in those seconds is that same sentence (12/29: he asked the living room, and
    the kitchen answered too, twice). SURE: the voice was recognized as that person. The far speaker often hears him too
    faintly for that and takes him for a guest, so only two people who are both surely recognized, and different, count as two."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._turns: dict[str, tuple[float, str, bool]] = {}
        self._lock = threading.Lock()

    def _elsewhere(self, device_id: str, person: str, sure: bool, now: float) -> bool:
        return any(dev != device_id and 0 <= now - at <= SAME_SENTENCE_S and (who == person or not (sure and was_sure))
                   for dev, (at, who, was_sure) in self._turns.items())

    def took_turn(self, device_id: str | None, person: str | None, sure: bool) -> None:
        """A turn began on this speaker with the wake word: it always counts."""
        if device_id and person:
            with self._lock:
                self._turns[str(device_id)] = (self.clock(), str(person), sure)

    def same_sentence(self, device_id: str | None, person: str | None, sure: bool) -> bool:
        """Is what this open microphone heard a sentence already being answered on another speaker?"""
        if not device_id or not person:
            return False
        with self._lock:
            return self._elsewhere(str(device_id), str(person), sure, self.clock())

    def claim(self, device_id: str | None, person: str | None, sure: bool) -> bool:
        """The same question for a sentence about to be let in, and if it is free it is this speaker's: one step, so two
        microphones that ask at the same moment can't both have it."""
        if not device_id or not person:
            return True
        with self._lock:
            now = self.clock()
            if self._elsewhere(str(device_id), str(person), sure, now):
                return False
            self._turns[str(device_id)] = (now, str(person), sure)
            return True


class AmbientGate:
    """Per-speaker memory of her last reply (RAM only, her words, never his) plus the bounded Jev look.

    check(heard, she_said) -> p or None; a None check means Jev isn't set up (then only her name answers a cold
    sentence). Thread-safe; one lock around the tiny per-device table."""

    def __init__(self, check=None, *, clock=time.monotonic, follow_up_s: float = 30.0, answer_at: float = 0.6,
                 answer_named_at: float = 0.35, follow_up_at: float = 0.3, guest_answer_at: float = 0.6,
                 shadow=None, newer=None):
        self.check, self.clock = check, clock
        # #330 item 4 (12/18): her local gate on Leviathan, asked BESIDE Jev and only logged (shadow), never acted on.
        self.shadow = shadow
        # #330 (1/2): a newer Jev, asked beside the one that decides, with exactly the same words, and only logged.
        self.newer = newer
        self.follow_up_s, self.answer_at, self.answer_named_at = follow_up_s, answer_at, answer_named_at
        self.follow_up_at, self.guest_answer_at = follow_up_at, guest_answer_at
        self._last: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()

    def replied(self, device_id: str | None, reply: str, left_s: float | None = None) -> None:
        """She answered on this speaker (a reply with words): opens its follow-up window.

        The window counts from when she has FINISHED speaking, not from when the words were ready: the reply is
        marked here, before the speaker plays it, so the time she is still talking is added (12/18 trial: a
        20-second answer used most of the 30 s and his follow-up arrived just after the window closed). LEFT_S: how much
        of that talking is still to come, when the caller knows (a follow-up the speaker has already finished: none)."""
        if device_id and str(reply or "").strip():
            with self._lock:
                self._last[str(device_id)] = (self.clock() + (speaking_s(reply) if left_s is None else left_s), str(reply)[-4000:])

    def last_reply(self, device_id: str | None) -> tuple[bool, str]:
        """(she spoke on this speaker within the window, her last words there, '' when none)."""
        with self._lock:
            got = self._last.get(str(device_id or ""))
        if got is None:
            return False, ""
        at, said = got
        return (self.clock() - at) <= self.follow_up_s, said

    def judge(self, device_id: str | None, heard: str, *, strict: bool = False) -> Verdict:
        """strict (12/20, a guest who said her name to get in): the cold bar only, no follow-up leniency, her name
        counts for nothing (it was the entry ticket), and no answer at all when Jev can't judge."""
        recent, she_said = self.last_reply(device_id)
        # The lenient bar only when she asked him something (her last words end in a question): otherwise the window
        # would renew itself with every reply and let a phone call through line by line (review 12/18).
        follow_up = recent and she_said.rstrip().rstrip('"\'').endswith("?")
        if strict:
            recent = follow_up = False
        boxes = []
        for ask, name, said in ((self.shadow, "local", she_said if recent else ""), (self.newer, "newer", she_said)):
            if ask is not None:
                try:                                # the shadow can never cost a turn (review 12/18)
                    boxes.append(self._shadow_look(device_id, ask, name, heard, said, recent, follow_up))
                except Exception:  # noqa: BLE001
                    pass
        p = None
        if self.check is not None:
            try:
                p = self.check(heard, she_said, "")
            except Exception:  # noqa: BLE001 -- a broken judge is "no answer", never a crash
                p = None
        if strict:
            verdict = (Verdict(False, "a guest, no judge", None) if p is None else
                       Verdict(p >= self.guest_answer_at, "said to her (a guest)" if p >= self.guest_answer_at
                               else "not said to her (a guest)", p))
        else:
            verdict = self._verdict(p, heard, recent, follow_up)
        for box in boxes:
            try:
                box["jev"] = (p, verdict.answer)
                self._shadow_log(device_id, box)
            except Exception:  # noqa: BLE001
                pass
        return verdict

    def _verdict(self, p, heard: str, recent: bool, follow_up: bool) -> Verdict:
        if recent and not follow_up and p is not None:
            # Chris 12/18 20:22 ("im having to say aerys each time"): right after she answered him, his next sentence
            # is likely still to her even when she asked nothing; a middle bar, not the cold one.
            ok = p >= self.follow_up_at
            return Verdict(ok, "continuing with her" if ok else "not said to her", p)
        return decide(p, follow_up=follow_up, named=names_her(heard), answer_at=self.answer_at,
                      answer_named_at=self.answer_named_at)

    # ---- #330 item 4: the local gate in shadow --------------------------------------------------------------------
    # Asked on its own thread so it never delays her; when both answers are in, ONE line: both scores, both decisions,
    # agree or differ. Numbers only, never the words. Lost answers (a busy card, a timeout) are simply not logged.
    def _shadow_look(self, device_id, ask, name: str, heard: str, she_said: str, recent: bool, follow_up: bool) -> dict:
        box = {"done": threading.Event(), "name": name}

        def run():
            try:
                lp = ask(heard, she_said)
                box["local"] = (lp, self._verdict(lp, heard, recent, follow_up).answer) if lp is not None else None
                if lp is None:
                    box["lost"] = getattr(ask, "last_error", "") or "no answer"
            except Exception as e:  # noqa: BLE001 -- the shadow never touches a turn
                box["local"], box["lost"] = None, type(e).__name__
            box["done"].set()
            self._shadow_log(device_id, box)
        threading.Thread(target=run, daemon=True, name="ambient-shadow").start()
        return box

    def _shadow_log(self, device_id, box: dict) -> None:
        with self._lock:
            if box.get("logged") or "jev" not in box or not box["done"].is_set():
                return
            box["logged"] = True
        local, (jp, ja) = box.get("local"), box["jev"]
        if local is None:
            # A lost answer is counted by its cause, numbers only, so a cold card or a bad token can't hide.
            logging.getLogger(__name__).info("voice: ambient shadow on %s: jev=%s %s lost (%s)", device_id,
                                             "none" if jp is None else f"{jp:.2f}", box["name"], box.get("lost") or "no answer")
            return
        lp, la = local
        logging.getLogger(__name__).info(
            "voice: ambient shadow on %s: jev=%s (%s) %s=%.2f (%s) -> %s", device_id,
            "none" if jp is None else f"{jp:.2f}", "answer" if ja else "skip", box["name"], lp, "answer" if la else "skip",
            "agree" if ja == la else "DIFFER")


class LocalGate:
    """Her local gate on Leviathan (aerys-gate, POST /gate). Returns P(said to her) or None; never raises."""

    def __init__(self, url: str, token: str, *, timeout: float = 12.0, client=None):
        import httpx

        # It runs on its own thread, so a long timeout costs nothing: a cold load after 3 quiet minutes takes seconds.
        self.url, self._token = url.rstrip("/"), token
        self._client = client or httpx.Client(timeout=timeout)
        self.last_error = ""

    def __call__(self, heard: str, she_said: str) -> float | None:
        try:
            r = self._client.post(f"{self.url}/gate", json={"heard": heard[-1000:], "she_said": she_said[-600:]},
                                  headers={"Authorization": f"Bearer {self._token}"})
            if r.status_code != 200:
                self.last_error = f"http {r.status_code}"
                return None
            v = r.json().get("p")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not -1e-4 <= v <= 1.0 + 1e-4:
                self.last_error = "odd answer"
                return None
            self.last_error = ""
            return min(1.0, max(0.0, float(v)))     # a float sum can land a hair past 1.0 (review 12/18)
        except Exception as e:  # noqa: BLE001 -- Leviathan stepped aside, or the card is busy
            self.last_error = type(e).__name__
            return None


def gate_for(settings) -> AmbientGate:
    """Always a gate (the door must never treat an ambient turn as an ordinary one); Jev only with its key."""
    check = None
    try:
        client = client_for(settings, model=MODEL, timeout_s=TIMEOUT_S)
        check = AddressedCheck(client, questions=QUESTIONS, question_id=QUESTION_ID) if client else None
    except Exception:  # noqa: BLE001 -- the brain still serves; only her name answers a cold sentence
        logging.getLogger(__name__).warning("ambient: couldn't build the Jev check; only her name answers", exc_info=True)
    kw = {}
    if settings is not None:
        kw = {"follow_up_s": settings.voice_ambient_follow_up_s, "answer_at": settings.voice_ambient_answer_at,
              "answer_named_at": settings.voice_ambient_answer_named_at,
              "follow_up_at": settings.voice_ambient_follow_up_at,
              "guest_answer_at": settings.voice_ambient_guest_answer_at}
    url = str(getattr(settings, "voice_ambient_local_gate_url", "") or "") if settings is not None else ""
    tok = getattr(settings, "voice_ambient_local_gate_token", None) if settings is not None else None
    if url and tok is not None:
        try:
            kw["shadow"] = LocalGate(url, tok.get_secret_value())
        except Exception:  # noqa: BLE001 -- no shadow, never a brain that won't start
            logging.getLogger(__name__).warning("ambient: couldn't build the local gate's shadow", exc_info=True)
    newer = str(getattr(settings, "voice_ambient_newer_model", "") or "") if settings is not None else ""
    if newer and check is not None:
        try:
            # Its own client and its own thread: it can't slow or block the one that decides.
            beside = AddressedCheck(client_for(settings, model=newer, timeout_s=3.0), model=newer, timeout_s=3.0,
                                    questions=QUESTIONS, question_id=QUESTION_ID)
            kw["newer"] = lambda heard, she_said: beside(heard, she_said, "")
        except Exception:  # noqa: BLE001
            logging.getLogger(__name__).warning("ambient: couldn't build the newer Jev's shadow", exc_info=True)
    return AmbientGate(check, **kw)
