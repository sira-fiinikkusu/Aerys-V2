"""HTTP transport — the authed /ask door (1e's code half).

n8n mapping: this is the webhook-trigger pattern (like kael-dm or the Myo gesture
webhook), except one FastAPI app serves every future HTTP caller: the HA voice
pipeline tomorrow, the reTerminal later, ad-hoc curl always. Same rule as every
transport: normalize → ask() → reply. No model logic lives here.

Auth: a single Bearer token from Settings (api_token). The voice satellite webhook
taught the pattern — the header check happens before ANYTHING else runs.
"""

import hmac
import re
import threading
import time
import logging
import unicodedata
import uuid
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from aerys_v2.answer_here import BEAT_S, HERE, HOLD_S, Here, devices_from, plain
from aerys_v2.state import (DESK_SURFACE, HOUSEHOLD_VOICE_ID, SPEAKER_LEANS_OWNER, SURFACE_KEY, Identity,
                            VOICE_OWNER_ASSUMED_KEY, PENDANT_DEVICE, PENDANT_HANGING, PENDANT_HELD, PENDANT_KEY,
                            PENDANT_OTHER, PENDANT_SURFACE, is_lens_surface, is_pendant_surface)

log = logging.getLogger(__name__)


#: The identity an unrecognized voice lands on. Named once so the door and the
#: engage gate cannot drift on what "a stranger spoke" means.
GUEST_VOICE_ID = "voice-guest"
HOUSEHOLD_DISPLAY = "Household (Voice)"
OWNER_HEARD_MAX = 256          # D43: devices remembered for the carry window
OWNER_CARRY_MAX_S = 300        # the setting's ceiling (config.voice_owner_carry_s)
#: T-17 (11/13): one forever-thread for every unrecognized voice let a 2 AM stray ("Call Ryan's nearest")
#: answer his "Thank you" eight hours later. A guest conversation is a SESSION per device: after this
#: many quiet seconds the next guest turn starts a fresh thread and sees nothing older.
GUEST_SESSION_IDLE_S = 600


_STOP_PHRASES = {
    "stop", "stop talking", "stop it", "okay stop", "ok stop", "hold on",
    "hold up", "thats enough", "enough", "be quiet", "quiet", "shush", "shh",
}
_STOP_NAMES = {"aerys", "harris", "iris", "ares", "aries", "eris"}
#: 11/13: stop phrases that end a longer capture while she's talking ("…Air traffic control, that's
#: enough"). Never a word that ends ordinary questions ("why is the office so quiet?", "is that enough?");
#: a bare "stop" at the end counts only after her name or after her own words (see _ends_with_stop).
_STOP_TAILS = {"stop talking", "stop it", "okay stop", "ok stop", "shut up", "be quiet", "thats enough",
               "that is enough", "enough already", "hush", "shush", "shh", "stop please", "please stop"}
_ECHO_RUN = 6
_ECHO_HEARD_MAX, _ECHO_SAID_MAX = 80, 600       # bounded work per turn (Codex 11/13)
_QUESTION_WORDS = {"who", "what", "when", "where", "why", "how", "which", "is", "are", "was", "were", "do",
                   "does", "did", "can", "could", "would", "should", "will", "wont", "isnt", "arent", "didnt",
                   "whats", "whos", "wheres", "whens", "whys", "hows", "whatre", "wheres"}


def _asks(text: str) -> bool:
    """A question, not a command: the speech-to-text marks it, or it opens like one."""
    words = _words(text)
    return (text or "").strip().endswith("?") or bool(words and words[0] in _QUESTION_WORDS)


def _words(text: str) -> list[str]:
    # Apostrophes disappear; other punctuation separates words.
    return "".join(
        "" if char in "'’" else " " if unicodedata.category(char).startswith("P") else char
        for char in (text or "").lower()
    ).split()


def _is_echo(text: str, said: str) -> bool:
    """11/13: her own voice coming back through the mic: a run of at least _ECHO_RUN of her recent words,
    in order, making up nearly all of what it heard. A question about what she said ("were those bright
    lights moving around?") shares a few words, never a long verbatim run (Codex 11/13)."""
    run, heard = _echo_run(text, said)
    if heard >= _ECHO_RUN and run == heard:
        return True                     # word for word what she said, even her own question
    if _asks(text):                     # "Why do the office lights…?" is his, whatever it quotes
        return False
    return heard >= _ECHO_RUN and run >= _ECHO_RUN and run >= 0.9 * heard


def _echo_run(text: str, said: str) -> tuple[int, int]:
    """(the longest run of her recent words, in order, inside what the mic heard; how many words it heard)."""
    heard, hers = _words(text)[-_ECHO_HEARD_MAX:], _words(said)[-_ECHO_SAID_MAX:]
    if not heard or not hers:
        return 0, len(heard)
    best, prev = 0, [0] * (len(hers) + 1)
    for h in heard:
        cur = [0] * (len(hers) + 1)
        for j, w in enumerate(hers, 1):
            if w == h:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best, len(heard)


def _ends_with_stop(text: str, said: str = "") -> bool:
    """11/13: while she's talking the mic hears her too ("…Air traffic control stop."): a stop at the END
    of what it heard is his. A bare "stop" there counts after her name, or after her own words."""
    if _is_stop_phrase(text):
        return True
    if _asks(text):                     # "Why did you stop talking?" is a question, not a stop
        return False
    run, heard = _echo_run(text, said)
    if heard >= _ECHO_RUN and run == heard:
        return False                    # her own words ("…please stop talking") are not his stop
    words = _words(text)
    named = False
    while words and words[-1] in _STOP_NAMES:
        words, named = words[:-1], True
    if any(len(words) >= n and " ".join(words[-n:]) in _STOP_TAILS for n in (1, 2, 3)):
        return True
    if words and words[-1] == "stop":
        before = words[:-1]
        return named or bool(before and before[-1] in _STOP_NAMES) or _is_echo(" ".join(before), said)
    return False


#: Words that carry no request of their own around a stop ("that's good, thanks, that's enough"; "can you please stop talking").
_NO_REQUEST = set("""a aerys all alright and but can could cool did enough fine for get good got great guess have hey i im it its just know
me mind much my never nice no now oh ok okay perfect please really right said so sorry sure thank thanks that thats the then this
to told too very wait want we well will would yeah yep yes you your""".split())


def _asked_before_stop(text: str, said: str) -> str:
    """What he asked for before the stop at the end ("Turn off the lights, that's enough"), as he said it, or "" (12/24: she
    went quiet and the request was thrown away). Her own words coming back through the mic are never his: with nothing to
    compare them to, a whole stop phrase, or when what is left is mostly hers, there is no request."""
    if not said.strip() or _is_stop_phrase(text):
        return ""
    raw = text.split()
    words = [(w, i) for i, token in enumerate(raw) for w in _words(token)]
    while words and words[-1][0] in _STOP_NAMES:
        words.pop()
    tail = next((n for n in (3, 2, 1) if " ".join(w for w, _ in words[-n:]) in _STOP_TAILS), 1)      # 1: the bare "stop"
    words = words[:-tail]
    while words and words[-1][0] in {"and", "then", "so", "but", "please", "just", "now", "okay", "ok"}:
        words.pop()
    from difflib import SequenceMatcher

    hers, words = _words(said)[-_ECHO_SAID_MAX:], words[-_ECHO_HEARD_MAX:]
    # The mic hears her first, then him: once a run of her words is in it, what comes after the LAST word that lines up with
    # hers is his (review 12/24: after the longest run, a misheard word left the rest of her sentence standing as his).
    blocks = [b for b in SequenceMatcher(None, [w for w, _ in words], hers, autojunk=False).get_matching_blocks() if b.size]
    if max((b.size for b in blocks), default=0) >= 3:
        words = words[blocks[-1].a + blocks[-1].size:]
    asked = [w for w, _ in words]
    # Misheard all through, it still sounds like her: "clothes it be four the storm gets hear".
    if len(asked) >= 5:
        heard, n = " ".join(asked), len(asked)
        for at in range(max(1, len(hers) - n + 1)):
            if SequenceMatcher(None, heard, " ".join(hers[at:at + n]), autojunk=False).ratio() >= 0.7:
                return ""
    if len(set(asked) - _NO_REQUEST) < 2 or sum(w in set(hers) for w in asked) >= 0.7 * len(asked):
        return ""
    return " ".join(raw[words[0][1]:words[-1][1] + 1]).strip(" ,;")


def _is_stop_phrase(text: str) -> bool:
    words = _words(text)
    if words and words[0] in _STOP_NAMES:
        words = words[1:]
    if words and words[-1] in _STOP_NAMES:
        words = words[:-1]
    return " ".join(words) in _STOP_PHRASES


class SpeakerTag(BaseModel):
    id: str = "unknown"
    confidence: float = 0.0
    # Every enrolled voice's score for this clip, when the caller has them (the recognizer returns them
    # all). Only used to tell which way an UNSURE clip leans; who the turn belongs to is still id + confidence.
    # Typed loosely on purpose: a malformed score must never reject a voice turn (it then simply
    # does not lean).
    scores: object = None


class AskRequest(BaseModel):
    text: str = Field(min_length=1)
    # A live-voice TEST session (Chris 12/16 22:17: "I dont want to fill her memory of me with testing"; 22:20 "A
    # works"): the turn runs and is kept, but on its own duplex-test thread and filed under the duplex-test test body,
    # so her memory writer, her other-body lines and her history readers skip it, as they skip Kael's test machine.
    # Refused (422) together with a voice turn, which would fold onto his person thread.
    test_session: bool = False
    # Callers name their conversation; curl defaults to a shared scratch thread.
    # (Checkpointer keys, not sessions.) IGNORED when voice=True — a voice turn folds
    # into the owner's person thread regardless of what thread_id was sent.
    thread_id: str = "http:default"
    display_name: str = "Chris (HTTP)"
    # HA's aerys_conversation component passes the originating satellite's
    # ConversationInput.device_id here so the spoken follow-up answers on the SAME
    # device. Every other caller (curl, tests) omits it -> single-satellite default.
    device_id: str | None = None
    # EXPLICIT voice flag: a voice caller sets this True to arm the voice behaviors
    # (parallel-start, emotion tags, standard-tier pin) AND fold the turn into the
    # owner's person-keyed thread. Default False = a plain HTTP caller, byte-for-byte
    # the old behavior (thread_id flows through verbatim, no voice-ness). This replaces
    # the old 'name a voice:* thread_id' convention now that voice is person-keyed.
    voice: bool = False
    # Rendering-surface hint (state.SURFACE_KEY). The g2-bridge sends 'lens' so
    # she writes lens-native (~350 chars, one paragraph) and the bridge's display
    # summarizer stays a fallback instead of a paraphrase layer (owner ask
    # 2026-08-26). Absent/None = no surface styling, byte-for-byte old behavior.
    surface: str | None = None
    # surface "pendant" only: True while they hold it close (its motion sensor). Anything else reads as hanging.
    held: Any = None
    # Speaker ID (2026-09-20): set by HA's aerys_conversation from the
    # aerys_speaker_stt wrapper's verdict — {"id": "chris"|"<another enrolled voice>"|"unknown",
    # "confidence": 0.71}. Absent = untagged = the owner (pre-speaker-ID behavior).
    speaker: SpeakerTag | None = None
    # #330: the satellite heard this WITHOUT a wake word (its "Listen without wake word" switch was on). Set by HA's
    # aerys_conversation from the switch at turn time. The door's ambient gate decides before the turn exists.
    ambient: bool | None = None
    # T-44 (12/24), measure only: how loud the sentence arrived (aerys_speaker_stt/level.py). Logged, never decided on;
    # Any, so an odd value costs the log line and never the turn.
    mic_level: Any = None


class DeskRequest(BaseModel):
    """POST /desk: what he typed in the window beside her on his desktop. Words only: the door fixes who
    is speaking, the thread and the surface itself, and ignores anything else a caller sends."""
    text: str = Field(min_length=1)          # no upper end (12/24): a long paste of his is for her to read


class DeskReply(BaseModel):
    reply: str


class HushRequest(BaseModel):
    """The office button (Chris 11/13): which satellite it sits beside."""
    device_id: str = Field(min_length=1, max_length=128)


class StoppedRequest(BaseModel):
    """HA, when a satellite hears a wake word (11/14). Its firmware already cut her off itself if she
    was talking. state is HA's read of that satellite then, and changed_s how long ago it changed:
    the firmware's own stop can flip "responding" to "idle" before HA reads it (Codex 11/14)."""
    device_id: str = Field(min_length=1, max_length=128)
    wake_word: str = Field(default="", max_length=64)
    state: str = Field(default="", max_length=32)
    changed_s: float | None = Field(default=None, ge=0)
    # When HA got the wake word (epoch seconds): the hold dates from then, so an ask he began after it
    # is never held, and a notice that arrives late is dropped (Codex 11/14).
    at: float | None = Field(default=None, ge=0)


#: an idle satellite that changed this recently was talking a moment ago: her name then was a stop
JUST_STOPPED_S = 3.0
#: a wake-word notice older than this is stale (HA and the rack are on one LAN, both on NTP)
STOPPED_STALE_S = 10.0


def _log_mic_level(device_id, level) -> None:
    """T-44: one line of numbers per spoken sentence, right before the gate's own line for it. Never words."""
    if not isinstance(level, dict):
        return
    try:
        speech, noise, snr, peak, seconds = (float(level[k]) for k in ("speech", "noise", "snr", "peak", "seconds"))
    except (KeyError, TypeError, ValueError, OverflowError):
        return
    log.info("voice: mic level on %s: speech=%.1f noise=%.1f snr=%.1f peak=%.1f dB, %.1fs", device_id, speech, noise,
             snr, peak, seconds)


def _log_speaker_verdict(device_id, speaker, identity, who, owner_turn, carried) -> None:
    """#315: one INFO line per scored voice clip: the device, the top score, its margin over the runner-up,
    and what the door made of it. Telemetry only: it never changes the turn, and a failure here is swallowed."""
    try:
        scores = sorted((float(v) for v in (getattr(speaker, "scores", None) or {}).values()), reverse=True)
        top = scores[0] if scores else float(getattr(speaker, "confidence", 0.0) or 0.0)
        margin = (scores[0] - scores[1]) if len(scores) > 1 else None
        spk = identity.get("speaker") if isinstance(identity.get("speaker"), dict) else {}
        if spk.get("household"):
            verdict = "household (placed nowhere)"
        elif carried is not None:
            verdict = "his by default (moments after him)"
        elif who is None and owner_turn and identity.get(VOICE_OWNER_ASSUMED_KEY):
            verdict = "his by default (leans him)" if spk.get(SPEAKER_LEANS_OWNER) else "his by default (unsure)"
        elif who is None and owner_turn:
            verdict = "his (named match)"
        elif spk.get("demoted"):
            verdict = "guest"
        else:
            verdict = "another enrolled voice" + (" (unsure)" if spk.get("unsure") else "")
        log.info("voice: speaker on %s: top=%.3f margin=%s -> %s", device_id, top,
                 "n/a" if margin is None else f"{margin:.3f}", verdict)
    except Exception:
        log.debug("voice: the speaker verdict line failed", exc_info=True)


def _open_mic(settings, satellite: str) -> None:
    """Open a satellite's mic as if he'd said her name (the keep-listening reopen, on demand)."""
    import httpx

    from aerys_v2.factory import OPEN_MIC_MESSAGE

    r = httpx.post(
        f"{settings.ha_base_url.rstrip('/')}/api/services/assist_satellite/start_conversation",
        headers={"Authorization": f"Bearer {settings.ha_token.get_secret_value()}"},
        json={"entity_id": satellite, "start_message": OPEN_MIC_MESSAGE, "preannounce": False},
        timeout=15.0,
    )
    r.raise_for_status()


class AskReply(BaseModel):
    reply: str
    thread_id: str
    keep_listening: bool = False


class KaelNoteRequest(BaseModel):
    """POST /kael-note — Kael's reply into the thread she pinged him from.

    thread_id comes from the message_kael payload's return address (task #66).
    family_visible defaults False by owner design: "tests do poison memory" —
    only deliberately-flagged notes become shared family context.
    """

    thread_id: str
    text: str
    family_visible: bool = False


class KaelNoteReply(BaseModel):
    ok: bool
    message_id: str


class KaelTicketUpdate(BaseModel):
    """POST /kael-ticket/{id} — Kael's word on a ticket she opened (board #176).

    status is an A2A task state Kael may set: working, input-required, completed,
    failed, canceled. text is required when it goes back to the owner
    (input-required, completed, failed): an answer with no words is the 1-way
    line all over again.
    """

    status: str
    text: str = ""
    family_visible: bool = False


def build_app(ask_fn, api_token: str | None, owner_person_id: str | None = None,
              gaps_fn=None, health_probe=None, kael_note_fn=None,
              a2a_memory_fn=None, settings=None, speaker_redirect=None, satellite_voice=None,
              kael_tickets=None, home_notice_fn=None, home_webhook_token: str | None = None,
              guest_clock=None, desk_token: str | None = None, conversation_cue_fn=None,
              conversation_summary_fn=None, ambient_gate=None, heard_cue_fn=None,
              mic_room_fn=None) -> FastAPI:
    """App factory — ask_fn injected like every other transport (testable with fakes).

    owner_person_id: when set, every authed HTTP caller IS the owner. The Bearer
    token already proves it's the owner's own infrastructure calling (HA voice
    pipeline, curl from the LAN), so identity.user_id becomes the owner's
    persons.id — the key the memory-context seam retrieves by. That's how
    voice-Chris gets HIS memories instead of an anonymous "http-caller" bucket.
    display_name stays whatever the caller said (channel flavor, not identity).

    health_probe: a zero-arg callable that RAISES when her durable store is
    unreachable (factory.health_probe_for). None = nothing to probe, and /health
    reports ok — the DB-less dev/CI shape. See the /health handler for why this
    seam exists at all.
    """
    # openapi_url=None too: docs_url/redoc_url only hide the HTML pages; the raw
    # /openapi.json schema is a separate default and would otherwise leak the exact
    # endpoint/field shapes to any unauthenticated prober on the tunnel.
    app = FastAPI(
        title="aerys-v2 brain", docs_url=None, redoc_url=None, openapi_url=None
    )
    # n8n mapping: this is the Identity Resolver's job for HTTP — except HTTP has
    # exactly one possible person, so "resolution" is a constant.
    http_user_id = owner_person_id or "http-caller"

    # Function-level import: keep http_api's module surface free of the discord
    # dependency (this is the general HTTP door), while reusing the ONE canonical
    # person-thread key builder the text gateways use — no drift on the format.
    from aerys_v2.transports.discord_gateway import person_thread_key
    from aerys_v2.config import speaker_person_map, home_job_member_map

    from aerys_v2.keep_listening import ToggleReader, consume_dismissal, mark_opened

    toggle = ToggleReader(settings)
    ambient_devices = {d.strip() for d in str(getattr(settings, "voice_ambient_devices", "") or "").split(",")
                       if d.strip()}
    if ambient_gate is None:
        # #330: never None. An ambient turn must not be answered as an ordinary one just because the gate wasn't wired;
        # without Jev, only her name answers a cold sentence.
        from aerys_v2.ambient import AmbientGate

        ambient_gate = AmbientGate()
    from aerys_v2.ambient import on_follow_up

    from aerys_v2.ambient import OneRoom
    one_room = OneRoom(guest_clock or time.monotonic)      # one sentence, one answer, whoever heard it
    on_follow_up(ambient_gate.replied)       # her real answer after "Let me check" opens the window too (12/24)

    if heard_cue_fn is None:
        # #330 heard cue (12/20): None unless ha_token and voice_heard_cue_map are both set.
        from aerys_v2.heard_cue import heard_cue_for

        heard_cue_fn = heard_cue_for(settings)
    if mic_room_fn is None:
        # #330 (12/24): None unless ha_token and voice_ambient_room_sensors are both set.
        from aerys_v2.mic_room import mic_room_fn_for

        mic_room_fn = mic_room_fn_for(settings)

    answer_here_devices = devices_from(settings)            # #361
    speaker_persons = speaker_person_map(settings) if settings is not None else {}
    # #330: whose named voice may use the no-wake-word room: the owner always, plus voice_ambient_people (Chris 12/19).
    ambient_people = {http_user_id} | {speaker_persons[n.strip().lower()] for n in
                                        str(getattr(settings, "voice_ambient_people", "") or "").split(",")
                                        if n.strip().lower() in speaker_persons}

    members = home_job_member_map(settings) if settings is not None else {}

    def resolve_speaker(speaker_id: str, confidence: float, scores=None, pendant: bool = False) -> tuple[str, str] | None:
        """(user_id, display_name) for a tagged voice turn, or None = leave it the owner's.

        Enrolled name -> that person (the owner's own name -> unchanged). "unknown", an
        unlisted name, or a confidence under the floor -> the guest identity when
        voice_unknown_speaker=guest (its own thread; ask()'s allowlist keeps house
        control away from it), else unchanged. Untagged never reaches here.
        """
        if settings is None:
            return None
        name = (speaker_id or "unknown").strip().lower()
        said_unknown = name == "unknown"   # what the RECOGNIZER said, before our floor
        if confidence < settings.voice_speaker_min_confidence:
            person = speaker_persons.get(name)
            if person in members:
                return person, f"{name.capitalize()} (Voice)"
            name = "unknown"
        if said_unknown and confidence >= settings.voice_guest_demote_below:
            # 12/05 (a household member asked for the weather and was answered with HIS calendar): the confidence
            # of an "unknown" verdict is the TOP score, whoever it belongs to. That morning it was theirs (0.35 vs
            # his 0.09), and this branch handed their turn to him. An unsure clip that clearly leans another
            # enrolled voice (his 11/30 rule, the same test leans_owner uses) is that person's turn.
            other = leans_other(scores)
            if other is not None:
                return other
        if said_unknown and confidence >= settings.voice_guest_demote_below:
            # Not a match, but not a stranger either — too close to call. The owner
            # keeps his own turn rather than being answered as a guest in his house.
            # Only when the RECOGNIZER itself was unsure: a NAMED match knocked down
            # by voice_speaker_min_confidence must never land on the owner — that
            # would hand his wife's uncertain turn to Chris, which is the worse error.
            return None
        person = speaker_persons.get(name)
        if person is not None:
            if person == owner_person_id:
                return None
            return person, f"{name.capitalize()} (Voice)"
        if settings.voice_unknown_speaker == "guest" or pendant:      # that setting is about the rooms, never the pendant
            return GUEST_VOICE_ID, "Guest (Voice)"
        return None

    def owner_confirmed(speaker_id: str, confidence: float) -> bool:
        """A NAMED match to the owner's own print at or above the floor. Anything else
        that still lands on the owner (untagged, or the recognizer's unsure band) is
        his turn by default only: chat answers it as his, memory never takes it (D2)."""
        if settings is None:
            return False
        name = (speaker_id or "").strip().lower()
        return (speaker_persons.get(name) == owner_person_id
                and confidence >= settings.voice_speaker_min_confidence)

    def leans_owner(scores) -> bool:
        """An unsure clip that still clearly leans the owner (his ruling 11/30: "it should be able to clearly
        decide if it leans me or leans [her] since our voices are dramatically different"): his own print
        scores highest, inside the unsure band or better (never down where a stranger scores), and ahead of
        every other enrolled voice by the margin. It does not lean him when there are no scores, when any
        score is not a plain finite number, when no other voice was scored to compare with, on a tie inside
        the margin, or with someone else on top."""
        import math

        if settings is None or not owner_person_id or not isinstance(scores, dict) or not scores:
            return False
        his, others = [], []
        for name, score in scores.items():
            if isinstance(score, bool):
                return False
            try:
                value = float(score)
            except (TypeError, ValueError, OverflowError):
                return False
            if not math.isfinite(value):
                return False
            (his if speaker_persons.get(str(name).strip().lower()) == owner_person_id else others).append(value)
        if not his or not others:
            return False
        if max(his) < settings.voice_guest_demote_below:       # stranger territory: a carried or very faint clip
            return False
        # (a hair of slack: 0.35 - 0.25 is 0.0999... in floating point, and that is the margin)
        return max(his) - max(others) >= settings.voice_owner_lean_margin - 1e-9

    def leans_other(scores) -> tuple[str, str] | None:
        """(person, "Name (Voice)") when an unsure clip clearly leans an enrolled voice that is NOT the owner's: the
        mirror of leans_owner (his 11/30 rule, both directions). That voice's print scores highest, at or above the
        unsure band, and ahead of every other scored print (his included) by the same margin. None otherwise: no or
        malformed scores, a tie inside the margin, the owner on top, or everyone down where a stranger scores."""
        import math

        if settings is None or not isinstance(scores, dict) or len(scores) < 2:
            return None
        values = {}
        for name, score in scores.items():
            if isinstance(score, bool):
                return None
            try:
                value = float(score)
            except (TypeError, ValueError, OverflowError):
                return None
            if not math.isfinite(value):
                return None
            key = str(name).strip().lower()
            if key in values:
                return None             # two prints under one name (" Chris " and "chris"): malformed (Codex 12/05)
            values[key] = value
        # His own print must have been scored and beaten: a map missing him is no evidence the clip isn't his,
        # and his turn by default never moves on an incomplete comparison (Codex 12/05).
        if not owner_person_id or not any(speaker_persons.get(n) == owner_person_id for n in values):
            return None
        top = max(values, key=values.get)
        person = speaker_persons.get(top)
        if person is None or person == owner_person_id:
            return None
        if values[top] < settings.voice_guest_demote_below:
            return None
        runner_up = max(v for n, v in values.items() if n != top)
        if values[top] - runner_up < settings.voice_owner_lean_margin - 1e-9:
            return None
        return person, f"{top.capitalize()} (Voice)"

    clock = guest_clock or time.monotonic
    guest_sessions: dict[str, tuple[float, str]] = {}
    guest_lock = threading.Lock()
    owner_heard: dict[str, float] = {}         # D43: when each device last heard HIM (never a carried clip)
    # #343 the house room (VOICE_HOUSE_ROOM, default off): the satellites in ha_satellite_map are places in one room.
    # Off, or no satellite map: no ledger, no mark on any turn, and the door below runs exactly as before.
    house_devices: set[str] = set()
    if settings is not None and getattr(settings, "voice_house_room", False):
        from aerys_v2.factory import satellite_map_from

        house_devices = set(satellite_map_from(settings.ha_satellite_map))
    house_ledger = None
    if house_devices:
        from aerys_v2.house_room import PlaceLedger, shared_view_minutes

        # Fail closed at boot: every place is shared until his verified voice is the only one in a fresh window.
        house_ledger = PlaceLedger(clock=lambda: clock(), devices=sorted(house_devices),
                                   window_s=settings.voice_house_shared_minutes * 60,
                                   keep_s=max(3600, shared_view_minutes(settings) * 60))

    def heard_owner(device_id) -> None:
        # The pendant is worn among people: there an unclear clip right after his is as likely somebody else's, so his
        # turns are not remembered for it and nothing is carried over (in his office the same clip is nearly always his).
        if not device_id or device_id == PENDANT_DEVICE:
            return
        with guest_lock:
            now = clock()
            owner_heard[str(device_id)] = now
            if len(owner_heard) > OWNER_HEARD_MAX:
                # Bounded (Codex 11/13): an entry past the longest window is useless; then the oldest go.
                for k in [k for k, seen in owner_heard.items() if now - seen > OWNER_CARRY_MAX_S]:
                    owner_heard.pop(k, None)
                for k in sorted(owner_heard, key=owner_heard.get)[:max(0, len(owner_heard) - OWNER_HEARD_MAX)]:
                    owner_heard.pop(k, None)

    def owner_just_spoke(device_id) -> float | None:
        """D43: seconds since this device last heard him, when inside voice_owner_carry_s; else None."""
        window = int(getattr(settings, "voice_owner_carry_s", 0) or 0) if settings is not None else 0
        if not device_id or window <= 0:
            return None
        with guest_lock:
            seen = owner_heard.get(str(device_id))
            age = None if seen is None else clock() - seen
        return age if age is not None and 0 <= age <= window else None

    def guest_thread(device_id, who: str = GUEST_VOICE_ID) -> str:
        """The guest's thread for THIS conversation: per device, and new after GUEST_SESSION_IDLE_S of quiet. The
        household tier (who=HOUSEHOLD_VOICE_ID) keeps its own sessions the same way, never shared with a guest's."""
        key = str(device_id or "-") if who == GUEST_VOICE_ID else f"{who}|{device_id or '-'}"
        with guest_lock:
            now = clock()
            last, session = guest_sessions.get(key, (None, ""))
            if not session or last is None or now - last >= GUEST_SESSION_IDLE_S:
                session = f"{key}:{int(time.time())}-{uuid.uuid4().hex[:6]}"   # unique even within a second
            guest_sessions[key] = (now, session)
            if len(guest_sessions) > 256:                      # bounded: forget devices quiet a day or more
                for k in [k for k, (seen, _) in guest_sessions.items() if now - seen >= 86400]:
                    guest_sessions.pop(k, None)
        return f"{person_thread_key(who)}:{session.split('|', 1)[-1]}"

    def voice_thread() -> str:
        """The checkpointer thread a voice turn rides. When an owner is configured (the
        Bearer proves it IS the owner's own infrastructure calling), voice folds into
        his continuous 'person:{owner_id}' thread — the SAME thread as his DM/guild/
        Telegram text, so voice joins cross-surface continuity. Without an owner (dev/CI)
        there is no owner thread to join, so fall back to the legacy shared voice thread."""
        return person_thread_key(http_user_id) if owner_person_id else "voice:beta"

    def require_token(request: Request) -> None:
        # Locked shut unless a REAL token is configured — None OR empty/whitespace
        # means 503 for everything except /health, never an open door. (An empty
        # API_TOKEN in .env parses to "" not None; without this check the credential
        # becomes the literal string "Bearer " — trivially guessable, public repo.)
        if not api_token or not api_token.strip():
            raise HTTPException(status_code=503, detail="api_token not configured")
        auth = request.headers.get("authorization", "")
        # Constant-time compare — no timing side channel on the token (CWE-208).
        if not hmac.compare_digest(auth, f"Bearer {api_token}"):
            raise HTTPException(status_code=401, detail="bad token")

    @app.get("/health")
    def health() -> JSONResponse:
        """Liveness AND reachability of her memory — 200 healthy, 503 degraded.

        Unauthenticated on purpose: docker HEALTHCHECK + HA availability probes.

        This used to `return {"status": "ok"}` — a literal that could not fail.
        It reported healthy through a ~13.5 hour outage on 2026-07-30/31 while
        every real turn raised OperationalError against a dead pooled connection.
        An endpoint that always says ok teaches everyone downstream to stop
        believing it, so it now answers with something it can actually be wrong
        about: a real query through the same pool the turns use.

        ★ The 503 body is DELIBERATELY generic. This route is unauthenticated and
        reachable through the Cloudflare tunnel, and psycopg's exception text
        embeds the connection string — host, user, and password. The operator
        gets the real exception in the logs; an anonymous prober gets six words.
        """
        if health_probe is None:
            return JSONResponse({"status": "ok"})
        try:
            health_probe()
        except Exception:
            # exception(): full traceback to the operator's side, never the wire.
            log.exception("health probe failed — checkpoint store unreachable")
            return JSONResponse(
                status_code=503,
                content={"status": "degraded", "detail": "checkpoint store unreachable"},
            )
        return JSONResponse({"status": "ok"})

    @app.get("/v1/models")
    def models(_: None = Depends(require_token)) -> dict:
        # Extended OpenAI Conversation validates the connection with a models.list
        # call before saving (observed live: three 404s = "unexpected error" in the
        # HA UI). One stub entry satisfies it.
        return {"object": "list", "data": [
            {"id": "aerys-v2", "object": "model", "owned_by": "aerys"}]}

    @app.post("/v1/chat/completions")
    def openai_compat(body: dict, _: None = Depends(require_token)) -> dict:
        """OpenAI-protocol shim — exists so HA's Extended OpenAI Conversation can
        point at the Brain like any OpenAI server (same integration the current
        voice pipeline uses, different base_url). We take the LAST user message as
        the turn; HISTORY comes from our checkpointer, not from the request — HA
        resends its own transcript, and two history owners is the contamination
        bug again, so the request transcript is deliberately ignored."""
        msgs = body.get("messages", [])
        last_user = next(
            (m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), ""
        )
        if isinstance(last_user, list):  # OpenAI content-parts form
            last_user = " ".join(
                p.get("text", "") for p in last_user if isinstance(p, dict)
            )
        if not last_user.strip():
            raise HTTPException(status_code=400, detail="no user message")
        # TOOLS block: the EXPLICIT voice flag (identity.voice=True) is what arms
        # ack-then-act inside ask() (service.py parallel-start) — this is ALWAYS a voice
        # turn (HA's Extended OpenAI Conversation IS the voice pipeline). For a device
        # command, `reply` here is the router's generated acknowledgment — HA speaks it
        # immediately — and the action finishes in the background, its real outcome
        # appended to this same thread. The transport contract stays one-request-one-
        # string; the asynchrony lives entirely behind the ask() seam. The thread is the
        # owner's person thread (voice_thread) so voice joins cross-surface continuity.
        reply = ask_fn(
            last_user,
            # Voice/HTTP is the owner's own private channel — pin privacy_context so his
            # dm/private memories surface (the consumption default is now 'public'/fail-
            # closed, so private channels must opt in explicitly). voice=True is the
            # explicit signal now that the thread is person-keyed and no longer names
            # 'voice'; it also tags this turn's content fail-closed 'private' at ingest
            # (relaxed off-hot-path by the judge), the same protection a DM gets.
            {
                "user_id": http_user_id,
                "display_name": "Chris (Voice)",
                "privacy_context": "private",
                "voice": True,
            },
            voice_thread(),   # owner's person thread (voice rides the owner thread — owner decision)
        )
        return {
            "id": "aerys-v2",
            "object": "chat.completion",
            "model": body.get("model", "aerys-v2"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    # speaker_redirect is injected on its own by cli.py (explicit beats derived; tests can
    # pass a fake). Correction to a20bc2f's message: cli.py DOES pass settings here — the
    # first office test failed on mpv's keep-open, not on missing wiring.

    @app.post("/conversation/cue")
    def conversation_cue(body: dict, _: None = Depends(require_token)) -> dict:
        """D84 (#293): the glasses bridge sends the transcript window of a conversation Chris is having; she
        answers with ONE short cue for his lens, or nothing. Read-only graph; 404 when the mode isn't armed."""
        if conversation_cue_fn is None:
            raise HTTPException(status_code=404, detail="conversation mode is off")
        session, transcript = body.get("session"), body.get("transcript")
        started = body.get("started") or ""
        shown = body.get("shown") or []
        if (not isinstance(session, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session)
                or not isinstance(transcript, str) or not transcript.strip() or len(transcript) > 50_000
                or not isinstance(started, str) or len(started) > 32
                or not isinstance(shown, list) or len(shown) > 10
                or not all(isinstance(s, str) and len(s) <= 200 for s in shown)):
            raise HTTPException(status_code=422, detail="want session (id), transcript (text), started (optional), "
                                                        "shown (up to 10 earlier cues, optional)")
        try:
            cue = conversation_cue_fn(session, transcript, started, shown)
        except Exception as exc:
            log.warning("conversation cue failed (%s)", type(exc).__name__)   # the class only, never the words
            cue = None
        return {"cue": cue or ""}

    @app.post("/conversation/summary")
    def conversation_summary(body: dict, _: None = Depends(require_token)) -> dict:
        """D84 (#293, owner 12/05 18:34): the note's title and summary in her own words, when he stops a
        conversation. Read-only graph; 404 when the mode isn't armed; no summary on failure (the bridge saves the
        transcript anyway)."""
        if conversation_summary_fn is None:
            raise HTTPException(status_code=404, detail="conversation mode is off")
        session, transcript = body.get("session"), body.get("transcript")
        started = body.get("started") or ""
        if (not isinstance(session, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session)
                or not isinstance(transcript, str) or not transcript.strip() or len(transcript) > 420_000
                or not isinstance(started, str) or len(started) > 32):
            raise HTTPException(status_code=422, detail="want session (id), transcript (text), started (optional)")
        try:
            got = conversation_summary_fn(session, transcript, started)
        except Exception as exc:
            # The class only: an exception's text can carry the transcript or her answer (Codex 12/05).
            log.warning("conversation summary failed (%s)", type(exc).__name__)
            got = None
        title, summary = got if got else ("", "")
        return {"title": title, "summary": summary}

    @app.post("/ask", response_model=AskReply)
    def ask_route(body: AskRequest, _: None = Depends(require_token)) -> AskReply:
        arrived = time.time()                   # #330: an ambient turn let in later still dates from here
        if (body.surface or "").strip().lower() == PENDANT_SURFACE:
            # Always spoken, always from the one pendant; and a clip that came without a verdict on the voice is an
            # unknown voice, never his by default: anybody near it can touch it.
            body = body.model_copy(update={"surface": PENDANT_SURFACE, "voice": True, "device_id": PENDANT_DEVICE,
                                           "ambient": False, "speaker": body.speaker or SpeakerTag()})
        # #330: heard without a wake word. A turn from a device that can listen that way, sent without the mark at all,
        # counts as ambient (review 12/18); only voice turns are ever ambient (checked below).
        ambient_mark = bool(body.ambient) if body.ambient is not None else str(body.device_id or "") in ambient_devices
        if body.test_session and (body.voice or str(body.thread_id or "").startswith("voice")):
            # A voice turn folds onto his person thread, so a test mark could not hold there (Gemini review 12/16).
            raise HTTPException(status_code=422, detail="test_session is for non-voice asks only")
        identity: Identity = {
            "user_id": http_user_id,
            "display_name": body.display_name,
            # Owner's own authed channel → private context (see openai_compat note).
            "privacy_context": "private",
        }
        # Only carry device_id when the caller sent one — keeps the identity dict
        # byte-for-byte as before for every non-satellite caller (curl, tests).
        if body.device_id:
            identity["device_id"] = body.device_id
        # Same carry-only-when-sent contract as device_id: every non-lens caller's
        # identity dict stays byte-for-byte unchanged.
        # 'desk' belongs to the desk door alone: it would hand a caller here the one loop and his private
        # space, so the word is dropped if it is sent (Gemini review 11/28).
        if body.surface and body.surface.strip().lower() != DESK_SURFACE:
            identity["surface"] = body.surface
        # Voice is armed by the EXPLICIT body.voice flag OR a legacy voice thread name.
        # The HA aerys_conversation component predates the tie-in and still posts
        # thread_id="voice:beta" with NO voice flag — so a "voice"-prefixed thread is
        # treated as a voice turn here too, folding it onto the owner's person thread
        # instead of stranding it on the standalone voice:beta thread (the "2nd
        # person_id" bug, 2026-07-05). Both paths get ack-then-act, emotion tags, and
        # content tagged fail-closed 'private' at ingest like a DM. A plain caller
        # (voice=False, non-voice thread — curl/tests) is byte-for-byte unchanged.
        owner_turn = False                           # D43: a voice turn that was surely or likely HIM
        if body.voice or str(body.thread_id or "").startswith("voice"):
            from aerys_v2.speaker_redirect import turn_started

            if not ambient_mark:
                # what this turn says later is from a turn begun now. #330: an ambient sentence starts a turn only
                # once the gate below passes it; a skipped one must not end a hush guard as "his new ask".
                turn_started(body.device_id)
            identity["voice"] = True
            thread_id = voice_thread()
            if body.speaker is None:
                # D43 for a clip with no verdict at all (owner 12/06 10:32, "2. mine"): too short to score, moments
                # after him on the same speaker, it is his turn by default only, as a stray unknown clip is. It does
                # not renew the carry window (only his own turns do).
                untagged_carried = owner_just_spoke(body.device_id) if owner_person_id else None
                if untagged_carried is not None:
                    identity[VOICE_OWNER_ASSUMED_KEY] = True
                    log.info("voice: an untagged clip on %s %ds after him counts as his by default (D43)",
                             body.device_id, int(untagged_carried))
                elif (owner_person_id and speaker_persons and not is_lens_surface(identity)
                        and settings is not None and settings.voice_unknown_speaker == "guest"):
                    # The household tier (owner 12/05 20:57: "yes unscored voice gets household tier, not mine."): no
                    # verdict at all (the recognizer down, too slow or too short a clip, or a speaker whose assistant
                    # skips the matching step) is nobody's turn in particular. His glasses are his by device (11/27).
                    # Only where voices are enrolled at all (a brain with no speaker ID set up has no verdicts to
                    # miss), and not when the setting sends unknown voices to him on purpose (Codex 12/05).
                    identity["user_id"], identity["display_name"] = HOUSEHOLD_VOICE_ID, HOUSEHOLD_DISPLAY
                    thread_id = guest_thread(body.device_id, HOUSEHOLD_VOICE_ID)
                elif owner_person_id:
                    identity[VOICE_OWNER_ASSUMED_KEY] = True    # his lens, untagged: his by default only
            else:
                # Who spoke decides WHOSE turn this is. The Bearer proved the owner's
                # infrastructure is calling; the voice decides the person.
                who = resolve_speaker(body.speaker.id, body.speaker.confidence, body.speaker.scores,
                                      pendant=is_pendant_surface(identity))
                leaned = (who is not None and who[0] != GUEST_VOICE_ID
                          and (body.speaker.id or "unknown").strip().lower() == "unknown")
                # D43 (11/13): the recognizer named no one, and this speaker heard him moments ago ("Thank
                # you." after his ask is too short to score): his turn by default only, never a named voice.
                carried = None
                if (who is not None and who[0] == GUEST_VOICE_ID and owner_person_id
                        and (body.speaker.id or "unknown").strip().lower() == "unknown"):
                    carried = owner_just_spoke(body.device_id)
                    if carried is not None:
                        who = None
                        log.info("voice: an unknown clip on %s %ds after him counts as his by default (D43)",
                                 body.device_id, int(carried))
                placed_nowhere = False
                if who is None and owner_person_id and not owner_confirmed(body.speaker.id, body.speaker.confidence):
                    identity[VOICE_OWNER_ASSUMED_KEY] = True    # the unsure band: his by default only
                    # The household tier, 20:58 ("yes thats fine"): a clip the recognizer heard but could not place, that
                    # leans nobody, is not his turn either. Kept his: a clip that clearly leans him (11/30), a clip
                    # carried from him moments before on the same speaker (D43, kept 12/05 21:03), and the setting
                    # that sends unknown voices to him on purpose.
                    if (carried is None and not leans_owner(body.speaker.scores)
                            and settings is not None and (is_pendant_surface(identity) or (
                                speaker_persons and settings.voice_unknown_speaker == "guest"))
                            and not is_lens_surface(identity)):
                        # D43 holds here too: an unsure clip that names no one, moments after him on the same
                        # speaker ("ten minutes" to her "for how long?"), stays his by default only. Without
                        # this a clearer clip lost the carry a fainter one kept (stand-in review 12/06).
                        if (body.speaker.id or "unknown").strip().lower() == "unknown":
                            carried = owner_just_spoke(body.device_id)
                            if carried is not None:
                                log.info("voice: an unsure clip on %s %ds after him counts as his by default (D43)",
                                         body.device_id, int(carried))
                        if carried is None:
                            placed_nowhere = True
                            identity.pop(VOICE_OWNER_ASSUMED_KEY, None)
                # The DOOR decides whether a verdict demotes; the gate obeys that flag
                # rather than re-reading the id, so the two can never disagree.
                demoted = who is not None and who[0] == GUEST_VOICE_ID
                identity["speaker"] = {"id": body.speaker.id, "confidence": body.speaker.confidence,
                                       "demoted": demoted}
                if identity.get(VOICE_OWNER_ASSUMED_KEY) and leans_owner(body.speaker.scores):
                    identity["speaker"][SPEAKER_LEANS_OWNER] = True     # unsure, but clearly his (owner_only.py)
                if placed_nowhere:
                    identity["speaker"]["household"] = True
                    who = (HOUSEHOLD_VOICE_ID, HOUSEHOLD_DISPLAY)
                if carried is not None:
                    identity["speaker"]["carried"] = True
                elif who is None and owner_person_id:
                    if not ambient_mark:
                        # #330 (Neon 12/18): an ambient sentence renews his D43 window only once it is let in.
                        heard_owner(body.device_id)          # his own turn (named or the unsure band)
                    owner_turn = True
                if who is not None and who[0] in members and body.speaker.confidence < settings.voice_speaker_min_confidence:
                    identity["speaker"]["unsure"] = True
                if leaned:
                    # 12/05: an unsure clip that clearly leans another enrolled voice is that person's turn, but
                    # still unsure (not a named match): the same "by default only" marking as the owner's band.
                    identity["speaker"]["unsure"] = True
                    log.info("voice: an unknown clip on %s leans %s; answered as theirs (unsure)",
                             body.device_id, who[1])
                # #315 (owner 12/11 "C"): one line per scored clip, so how sure the recognizer was can be read
                # back per speaker. Numbers and the door's verdict only: never the audio, never the words.
                _log_speaker_verdict(body.device_id, body.speaker, identity, who, owner_turn, carried)
                if who is not None:
                    identity["user_id"], identity["display_name"] = who
                    thread_id = (guest_thread(body.device_id, who[0]) if who[0] in (GUEST_VOICE_ID, HOUSEHOLD_VOICE_ID)
                                 else person_thread_key(who[0]))
        else:
            thread_id = body.thread_id
            if body.test_session:
                raw = str(body.thread_id or "")
                raw = raw[len("duplex-test:"):] if raw.startswith("duplex-test:") else raw
                tag = re.sub(r"[^A-Za-z0-9_-]", "", raw)[-48:] or "session"
                thread_id = f"duplex-test:{tag}"
                identity["channel_id"] = f"portable:duplex-test:{tag}"
        is_voice = bool(identity.get("voice"))
        if is_pendant_surface(identity):
            # Held close is only the two of them when it is surely him; an unsure clip reads as hanging among others.
            his = bool(owner_person_id) and identity.get("user_id") == http_user_id
            identity[PENDANT_KEY] = (PENDANT_OTHER if not his else PENDANT_HELD if body.held is True
                                     and not identity.get(VOICE_OWNER_ASSUMED_KEY) else PENDANT_HANGING)
        # #343: a line in the house room (a mapped satellite, voice, not his glasses). Voice ID placed it as a person
        # only on a scored, named match at or above the floor that the door kept as theirs; anything else (carried,
        # unsure, leaning, untagged, demoted, a guest, the household tier) is a voice nobody placed. Of those, a clip
        # his by default only because it was carried from him (D43) or clearly leans him (11/30) is NEUTRAL for the
        # place (Chris 12/21 11:59): it neither makes the place shared nor counts as his verified voice.
        house_line = (house_ledger is not None and is_voice and not is_lens_surface(identity)
                      and str(body.device_id or "") in house_devices)
        house_his = house_placed = False
        house_noted: list[bool] = []
        if house_line and body.speaker is not None:
            _hs = identity.get("speaker") if isinstance(identity.get("speaker"), dict) else {}
            _named = speaker_persons.get((body.speaker.id or "").strip().lower())
            house_placed = (_named is not None and _named == identity.get("user_id")
                            and body.speaker.confidence >= settings.voice_speaker_min_confidence
                            and not identity.get(VOICE_OWNER_ASSUMED_KEY)
                            and not any(_hs.get(k) for k in ("carried", "unsure", "demoted", "household")))
            house_his = house_placed and bool(owner_person_id) and identity.get("user_id") == http_user_id
        house_neutral = False
        if house_line and not house_placed and owner_person_id and identity.get("user_id") == http_user_id \
                and identity.get(VOICE_OWNER_ASSUMED_KEY):
            _hs = identity.get("speaker") if isinstance(identity.get("speaker"), dict) else {}
            house_neutral = (bool(_hs.get("carried") or _hs.get(SPEAKER_LEANS_OWNER)) if body.speaker is not None
                             else owner_just_spoke(body.device_id) is not None)     # untagged, carried from him

        def house_heard() -> None:
            """#343: this clip was heard near its satellite (who, never what). Once per clip; never for her echo or
            a noise the door already dropped (those return before any call here)."""
            if house_line and not house_noted:
                from aerys_v2.house_room import HIS, MEMBER, NEUTRAL, OTHER

                kind = (HIS if house_his else MEMBER if house_placed else NEUTRAL if house_neutral else OTHER)
                house_ledger.note(body.device_id, kind, house_who())
                house_noted.append(True)

        def house_who() -> str:
            """Who this clip is in the ledger: the placed person, else 'unplaced:' + whoever answers it (so a clip
            only his by default never borrows his verified arrival)."""
            who = str(identity.get("user_id") or "")
            return who if house_placed else f"unplaced:{who}"
        def surely_placed() -> bool:
            """Did the recognizer itself place this clip as the person it is answered as?"""
            sp = identity.get("speaker") if isinstance(identity.get("speaker"), dict) else {}
            return (body.speaker is not None and identity.get("user_id") not in (GUEST_VOICE_ID, HOUSEHOLD_VOICE_ID)
                    and not identity.get(VOICE_OWNER_ASSUMED_KEY)
                    and not any(sp.get(k) for k in ("carried", "unsure", "demoted", "household")))

        def already_answered() -> AskReply:
            log.info("voice: ambient on %s skipped after all (being answered in another room)", body.device_id)
            house_heard()
            return AskReply(reply="", thread_id=thread_id, keep_listening=False)

        ambient = ambient_mark and (is_voice or body.ambient is True)
        if ambient and not is_voice:
            raise HTTPException(status_code=422, detail="ambient is for voice turns only")
        if is_voice:
            _log_mic_level(body.device_id, body.mic_level)      # ahead of every early return below: skipped lines too
        from aerys_v2.ambient import echoes_her, names_her, only_her_name, says_her_real_name

        # Her name said to her counts only in HIS voice (Chris 12/18 19:54, option 2 of 3: "your voice only" for the
        # trial): a clip the door placed as his, scored (not unscored) and not merely carried from his last turn.
        _spk = identity.get("speaker") if isinstance(identity.get("speaker"), dict) else {}
        # 12/19: the same for the household voices he approved for this room (voice_ambient_people), their own named voice.
        guest_strict = False                     # 12/20: set below for a guest who got in by saying her name
        named = (ambient and names_her(body.text) and identity.get("user_id") in ambient_people
                 and body.speaker is not None and not _spk.get("carried")
                 and (identity.get("user_id") == http_user_id or not _spk.get("unsure")))
        if ambient:
            # #330 (Chris 12/18, "nothing kept that isn't for her"): decided here, before the turn exists anywhere.
            # A skip returns before any model call, thread write or turn record; the log keeps the decision and a
            # score, never the words.
            just_spoke, she_said = ambient_gate.last_reply(body.device_id)
            if only_her_name(body.text) and not just_spoke:
                # 12/20 (Chris chose B): a transcript that is only her name, with no other word and no conversation
                # going, is the speech-to-text's name hint answering a noise (twice in the living room). Noise, like
                # her own echo: dropped before it is a turn, and the log keeps no words.
                log.info("voice: ambient on %s skipped (only her name, no other words)", body.device_id)
                return AskReply(reply="", thread_id=thread_id, keep_listening=False)
            if (just_spoke and she_said and not _ends_with_stop(body.text, she_said)
                    and (_is_echo(body.text, she_said) or echoes_her(body.text, she_said))):
                log.info("voice: ambient on %s skipped (her own voice)", body.device_id)
                return AskReply(reply="", thread_id=thread_id, keep_listening=False)
            if one_room.same_sentence(body.device_id, identity.get("user_id"), surely_placed()):
                log.info("voice: ambient on %s skipped (being answered in another room)", body.device_id)
                house_heard()
                return AskReply(reply="", thread_id=thread_id, keep_listening=False)
        if ambient and named:
            # Her name in his voice is a wake word said in a sentence: an ordinary turn with no outside judge, as
            # "hey Aerys" was before (review 12/18; his voice only, Chris 12/18). Anyone else's falls to the gate below.
            log.info("voice: ambient on %s answered (her name)", body.device_id)
        elif ambient:
            spk = identity.get("speaker") if isinstance(identity.get("speaker"), dict) else {}
            # Chris 12/20 (option B): anyone else may reach her by calling her by her REAL name. Only a clip the
            # recognizer scored (never an unscored or carried clip that would count as his by default), and never
            # as him: such a turn stays the guest's or household's own. It is still JUDGED below, because talking
            # ABOUT her ("did you ask Aerys?") is not talking TO her.
            guest_named = (says_her_real_name(body.text) and body.speaker is not None and not spk.get("carried")
                           and not identity.get(VOICE_OWNER_ASSUMED_KEY)
                           and identity.get("user_id") != http_user_id)
            # Review 12/20: an unsure, demoted or household-tier clip that only leans someone is not that person:
            # it is answered as a guest (its own guest thread), never with another member's identity or thread.
            guest_strict = guest_named and (identity.get("user_id") not in ambient_people or spk.get("unsure")
                                            or spk.get("demoted") or spk.get("household"))
            if guest_strict:
                if identity.get("user_id") != GUEST_VOICE_ID and (spk.get("unsure") or spk.get("demoted")
                                                                  or spk.get("household")):
                    identity["user_id"], identity["display_name"] = GUEST_VOICE_ID, "Guest (Voice)"
                    thread_id = guest_thread(body.device_id, GUEST_VOICE_ID)
                log.info("voice: ambient on %s: another voice said her name; judged strictly", body.device_id)
            if not guest_named and (
                    identity.get("user_id") not in ambient_people or body.speaker is None or spk.get("carried")
                    or identity.get(VOICE_OWNER_ASSUMED_KEY)
                    or (identity.get("user_id") != http_user_id and (spk.get("unsure") or spk.get("demoted")
                                                                   or spk.get("household")))):
                # Only a clip the recognizer itself scored as his goes on: anyone else's words stop here, before any
                # outside call (household consent waits on the rest of the household, his 12/16 note). Not a clip that is his only by
                # D43's carry or with no score at all: while he talks in the room, that is anyone's (Neon 12/18).
                # Nor an unsure clip that only leans him: a man on a call or in a video can lean him too (Neon r2).
                log.info("voice: ambient on %s skipped (not surely an approved voice; only those he approved)",
                         body.device_id)
                house_heard()           # #343: skipped, but someone else was heard near this satellite
                return AskReply(reply="", thread_id=thread_id, keep_listening=False)
            verdict = (ambient_gate.judge(body.device_id, body.text, strict=True) if guest_strict
                       else ambient_gate.judge(body.device_id, body.text))
            log.info("voice: ambient on %s %s (%s, p=%s, %d words)", body.device_id,
                     "answered" if verdict.answer else "skipped", verdict.why,
                     "n/a" if verdict.p is None else f"{verdict.p:.2f}", len(body.text.split()))
            if not verdict.answer:
                house_heard()           # #343: not for her, but heard near this satellite
                return AskReply(reply="", thread_id=thread_id, keep_listening=False)
            if not one_room.claim(body.device_id, identity.get("user_id"), surely_placed()):
                return already_answered()       # the other speaker's turn came in while the gate judged this one
            from aerys_v2.speaker_redirect import turn_started

            # For her: from here it is a turn like any other, dated from when it ARRIVED, so a hush he pressed while
            # the gate judged still holds against it (Neon 12/18).
            turn_started(body.device_id, at=arrived)
            if owner_turn:
                heard_owner(body.device_id)
        if ambient and named:
            if not one_room.claim(body.device_id, identity.get("user_id"), surely_placed()):
                return already_answered()
            from aerys_v2.speaker_redirect import turn_started

            turn_started(body.device_id, at=arrived)
            if owner_turn:
                heard_owner(body.device_id)
        if ambient:
            # #330, the last layer (Chris 12/20): a turn let in with no wake word. She may judge it wasn't for her
            # and stay quiet (ambient.QUIET_MARKER); never on a wake-word or typed turn, which never get here.
            identity["ambient"] = True
        # Consume even when OFF, so re-enabling cannot resurrect an answered mic.
        dismissed = is_voice and consume_dismissal(body.device_id, body.text)
        # D34 barge-in, 11/13: while her voice plays on the desk speakers (or more is queued), anything
        # he says there cuts her off first (and holds what's on its way: the hush). A stop at the END of
        # what the mic heard, or a capture that is her own voice coming back, ends it there with no model
        # call; anything else is his new ask. (11/13 18:08: "…Air traffic control stop." missed the old
        # whole-phrase check and she talked on.) After the dismissal above, so a "stop" also clears a mic.
        if (is_voice and speaker_redirect is not None
                and getattr(speaker_redirect, "handles", lambda _d: False)(body.device_id)
                and getattr(speaker_redirect, "quick_playing", lambda _d: False)(body.device_id) is True):
            from aerys_v2.speaker_redirect import hush, recent_said, turn_started

            said = recent_said(body.device_id)
            if not _ends_with_stop(body.text, said) and _is_echo(body.text, said):
                # Only her own voice came back through the mic: nobody spoke, so she carries on.
                log.info("voice: on %s the mic heard only her own voice; dropped, she carries on", body.device_id)
                return AskReply(reply="", thread_id=thread_id, keep_listening=False)
            if not ambient:
                one_room.took_turn(body.device_id, identity.get("user_id"), surely_placed())
            hushed = hush(body.device_id)
            speaker_redirect.stop(body.device_id, hush_at=hushed)
            if _ends_with_stop(body.text, said):
                asked = _asked_before_stop(body.text, said)
                if not asked:
                    log.info("voice: barge-in on %s; he said stop", body.device_id)
                    house_heard()           # #343: a person spoke there (her own echo above is not one)
                    return AskReply(reply="", thread_id=thread_id, keep_listening=False)
                body = body.model_copy(update={"text": asked})      # "turn off the lights, that's enough": both (12/24)
            turn_started(body.device_id)        # his new words start after the hush: their answer plays
            log.info("voice: barge-in on %s; she stopped for his new words", body.device_id)
        elif is_voice and not ambient:
            one_room.took_turn(body.device_id, identity.get("user_id"), surely_placed())     # open microphones elsewhere hear it too
        if dismissed and toggle.enabled():
            house_heard()               # #343: a person spoke there
            return AskReply(reply="", thread_id=thread_id)
        if ambient and heard_cue_fn is not None:
            # #330 heard cue (12/20): a no-wake-word sentence let in (judged, or her name in his voice) and past every
            # early return above: the satellite shows she heard it until she speaks. Fire-and-forget on its own
            # thread; it never delays, changes or fails the turn. Wake-word turns light their own ring and never
            # get here.
            try:
                heard_cue_fn(body.device_id)
            except Exception as exc:
                log.info("voice: heard cue on %s not started (%s)", body.device_id, type(exc).__name__)
        if house_line:
            # #343, before she answers on this satellite: who was heard near it lately decides the posture. Private
            # for the caller when they are the only verified voice heard there (him, as before; or a household member
            # alone: private for her, Chris 12/21 11:59). Anyone else, two people, or a voice nobody placed: shared,
            # with the guild's fence (privacy_context 'public'). A line his by default only is answered on this
            # satellite's own unplaced thread, never written into his as his words; the house room keeps it in view.
            from aerys_v2.house_room import (CONTINUITY_S, HOUSE_CONTINUITY_KEY, HOUSE_NEUTRAL_KEY, HOUSE_PLACE_KEY,
                                             HOUSE_SINCE_KEY, HOUSE_UNPLACED_KEY, SHARED_PLACE, UNPLACED_VOICE_ID)

            house_heard()
            window_s = settings.voice_house_shared_minutes * 60
            if getattr(settings, "household_shelf", False):
                # #344 (Chris 12/21 12:19): a place where only verified household members were heard lately is
                # household-only. It stays SHARED for every fence below and everywhere else; the one difference is
                # the household shelf, opened by HOUSE_HOUSEHOLD_KEY for a caller voice ID placed as themselves.
                from aerys_v2.house_room import HOUSE_HOUSEHOLD_KEY, HOUSEHOLD_PLACE
                from aerys_v2.services.household import ensure as _household

                posture = house_ledger.posture(body.device_id, window_s, identity.get("user_id"),
                                               _household(settings).roster)
                if posture == HOUSEHOLD_PLACE:
                    posture = SHARED_PLACE
                    if house_placed:
                        identity[HOUSE_HOUSEHOLD_KEY] = True
                identity[HOUSE_PLACE_KEY] = posture
            else:
                identity[HOUSE_PLACE_KEY] = house_ledger.posture(body.device_id, window_s, identity.get("user_id"))
            if not house_placed:
                identity[HOUSE_UNPLACED_KEY] = True
            if house_neutral:
                identity[HOUSE_NEUTRAL_KEY] = True
                if house_ledger.his_verified_within(body.device_id, http_user_id, CONTINUITY_S):
                    identity[HOUSE_CONTINUITY_KEY] = True
            if not house_his:
                # A reader who is not his verified voice reads the room only from their own first clip here: in the
                # last hours for a voice placed as itself (Chris 12/23), in the last minutes for one nobody placed.
                # All guests share one name in the ledger, so a longer look would show one guest what another heard.
                from aerys_v2.house_room import shared_view_minutes

                since = house_ledger.heard_since(body.device_id, house_who(),
                                                 shared_view_minutes(settings) * 60 if house_placed else window_s)
                identity[HOUSE_SINCE_KEY] = round(since if since is not None else 0.0, 3)
            if identity[HOUSE_PLACE_KEY] == SHARED_PLACE:
                identity["privacy_context"] = "public"
            if (owner_person_id and identity.get("user_id") == http_user_id
                    and identity.get(VOICE_OWNER_ASSUMED_KEY)):
                thread_id = guest_thread(body.device_id, UNPLACED_VOICE_ID)
        if ambient and mic_room_fn is not None and identity.get("user_id") in ambient_people:
            # #330 (12/24): last, so it never stands before a "stop" or the heard cue. Who is in which room is for the
            # household's own voices, never for a guest who said her name.
            empty = mic_room_fn(body.device_id)
            if empty:
                identity["mic_room_empty"] = empty
        reply = ask_fn(body.text, identity, thread_id)
        if ambient and not str(reply or "").strip():
            # #330: nothing to say (she stayed quiet, or the turn was a cancel or a silent command). No follow-up
            # window, no speaker, no mic, no memory: the moment passes.
            log.info("voice: ambient on %s: nothing said back", body.device_id)
            return AskReply(reply="", thread_id=thread_id, keep_listening=False)
        if is_voice:
            from aerys_v2.service import strip_emotion_tags as _plain

            ambient_gate.replied(body.device_id, _plain(reply))     # #330: her follow-up window on this speaker
        if owner_turn:
            heard_owner(body.device_id)                  # D43: the window runs from when she finished answering him
        keep_listening = False
        if is_voice:
            from aerys_v2.service import strip_emotion_tags

            # Review 12/20: a guest's unnamed answer would be dropped at the wrapper anyway, so no open mic for it.
            keep_listening = (strip_emotion_tags(reply).strip().endswith("?") and toggle.enabled()
                              and not guest_strict)
            if (here := HERE.get()) is not None:
                here.may_listen = toggle.enabled() and not guest_strict     # her late answer may be the question

        # Speaker redirect (2026-09-26): a voice turn from a satellite whose speaker
        # is gone is also spoken on the redirect target (Leviathan's desk speakers).
        if identity.get("voice") and speaker_redirect is not None:
            if keep_listening and speaker_redirect.handles(body.device_id):
                from aerys_v2.factory import OPEN_MIC_MESSAGE, satellite_map_from
                import httpx

                # The dead speaker finishes immediately. Only the redirect's
                # playback acknowledgement may reopen this satellite's mic.
                keep_listening = False
                satellite = satellite_map_from(settings.ha_satellite_map).get(body.device_id)
                if satellite and settings.ha_token is not None:
                    def reopen() -> None:
                        r = httpx.post(
                            f"{settings.ha_base_url.rstrip('/')}/api/services/assist_satellite/start_conversation",
                            headers={"Authorization": f"Bearer {settings.ha_token.get_secret_value()}"},
                            json={"entity_id": satellite, "start_message": OPEN_MIC_MESSAGE, "preannounce": False},
                            timeout=15.0,
                        )
                        r.raise_for_status()
                        mark_opened(body.device_id)

                    speaker_redirect.say(body.device_id, reply, then=reopen)
                else:
                    speaker_redirect.say(body.device_id, reply)
            else:
                speaker_redirect.say(body.device_id, reply)
        # Gap #37: an exchange on Kael's line becomes a durable memory, so the
        # her on any OTHER thread can know it happened. Fires on the FINAL
        # thread_id — a voice turn was already remapped off kael:* above, so
        # voice never lands here. The writer gates + fails open internally.
        if a2a_memory_fn is not None:
            a2a_memory_fn(thread_id, body.text, reply)
        if keep_listening:
            mark_opened(body.device_id)
        return AskReply(reply=reply, thread_id=thread_id, keep_listening=keep_listening)

    @app.post("/ask/stream")
    def ask_stream_route(body: AskRequest, _: None = Depends(require_token)):
        """#147 (Chris 12/13 "voice streaming is approved"): /ask, with her words sent as she writes them. The
        same turn through the same door code (ask_route runs it, unchanged); only a voice banter turn streams, and
        every other turn arrives as one piece at the end. One JSON object per line: {"say": text} for each piece,
        then {"end": true, "reply", "thread_id", "keep_listening", "streamed"}. "streamed" true means the say
        lines were the reply and "reply" repeats them for the record; false means "reply" is still to be spoken.
        A turn refused before it starts answers with the usual HTTP error, not a stream."""
        import contextvars
        import json
        import queue
        import threading

        from fastapi.responses import StreamingResponse

        from aerys_v2.service import VOICE_STREAM_SINK

        events: queue.Queue = queue.Queue()
        # #361: a device that shows her words and can't be announced on keeps this stream until the turn is really over.
        here = (Here(body.device_id, events, mic=toggle.enabled)
                if body.voice and body.device_id and body.device_id in answer_here_devices else None)
        shown = plain if here is not None else (lambda words: words)

        def work() -> None:
            VOICE_STREAM_SINK.set(lambda piece: events.put(("say", shown(piece))))
            HERE.set(here)
            try:
                events.put(("end", ask_route(body, None)))
            except BaseException as exc:  # noqa: BLE001 - carried to the caller's side below
                events.put(("error", exc))

        threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True, name="ask-stream").start()
        first = events.get()
        if first[0] == "error":
            if here is not None:
                here.close()                # no stream follows: what may still come goes the other way at once
            raise first[1]                  # nothing was said yet: the same error /ask would give

        def lines():
            item, said = first, False
            while True:
                kind, value = item
                if kind == "say":
                    said = True
                    yield json.dumps({"say": value}) + "\n"
                elif kind == "end":
                    yield json.dumps({"end": True, "reply": value.reply, "thread_id": value.thread_id,
                                      "keep_listening": value.keep_listening, "streamed": said}) + "\n"
                    return
                else:
                    # Words are already out, so the status is already 200: say plainly that the turn failed.
                    log.warning("ask/stream: the turn failed after words were out (%s)", type(value).__name__)
                    yield json.dumps({"end": True, "error": type(value).__name__, "reply": "", "thread_id": "",
                                      "keep_listening": False, "streamed": said}) + "\n"
                    return
                item = events.get()

        def lines_here():
            """lines(), for a device whose late answers come back here. Same lines, and {"wait": true} while she works."""
            item, said, ended, whole = first, False, None, ""
            until = time.monotonic() + HOLD_S
            try:
                while True:
                    kind, value = item
                    if kind == "say" and value:
                        said, whole = True, whole + value
                        yield json.dumps({"say": value}) + "\n"
                    elif kind == "late" and here.take(value):
                        words = (" " if whole and not whole[-1].isspace() else "") + shown(value.text)
                        said, whole = True, whole + words
                        yield json.dumps({"say": words}) + "\n"
                        here.taken(value)                   # only now: the line above was really handed on
                    elif kind == "end":
                        ended = value
                        if not said and (opening := shown(value.reply)).strip():
                            said, whole = True, opening
                            yield json.dumps({"say": opening}) + "\n"
                        elif not said and here.waiting():
                            # Until Home Assistant has a first piece it doesn't let go of this stream when he closes the
                            # app, and her answer would be handed to nobody (review 1/1). A blank is that piece.
                            whole = " "
                            yield json.dumps({"say": " "}) + "\n"
                    elif kind == "error":
                        log.warning("ask/stream: the turn failed after words were out (%s)", type(value).__name__)
                        yield json.dumps({"end": True, "error": type(value).__name__, "reply": "", "thread_id": "",
                                          "keep_listening": False, "streamed": said}) + "\n"
                        return
                    # One late answer a turn: once it is taken the turn is over here. What its background part still
                    # does (the thread write may wait minutes behind another talk of his) never keeps his microphone shut.
                    if ended is not None and (here.last or not here.waiting() or time.monotonic() >= until):
                        here.close()
                        try:
                            item = events.get_nowait()      # words that came in just before it closed still go out
                            continue
                        except queue.Empty:
                            pass
                        listen = ended.keep_listening if not here.last else (
                            here.may_listen and shown(here.last).strip().endswith("?"))
                        if listen and here.last:
                            mark_opened(body.device_id)
                        yield json.dumps({"end": True, "reply": whole.strip(), "thread_id": ended.thread_id,
                                          "keep_listening": listen, "streamed": said}) + "\n"
                        return
                    try:
                        item = events.get(timeout=BEAT_S)
                    except queue.Empty:
                        item = ("beat", None)
                        yield json.dumps({"wait": True}) + "\n"
            finally:
                here.close()                                # he closed the app: what is still to come goes another way

        return StreamingResponse(lines() if here is None else lines_here(), media_type="application/x-ndjson")

    @app.post("/voice/hush-or-listen")
    def hush_or_listen(body: HushRequest, _: None = Depends(require_token)) -> dict:
        """Chris 11/13 ("a shut up and listen toggle"): his office button 4. If she's talking there (a
        clip playing or more queued), she stops and the queue is dropped; if she's quiet, that satellite's
        mic opens as if he'd said her name. A button can't be misheard."""
        from aerys_v2.speaker_redirect import hush

        device = body.device_id
        redirected = speaker_redirect is not None and speaker_redirect.handles(device)
        if redirected and speaker_redirect.playing(device):
            hushed = hush(device)               # first: nothing on its way starts her up again
            if not speaker_redirect.stop(device, hush_at=hushed):
                log.warning("voice: the button pressed on %s, but the speaker didn't confirm the stop", device)
                return {"did": "nothing", "why": "the speaker didn't stop"}
            log.info("voice: the button hushed her on %s", device)
            return {"did": "hushed"}
        # 11/14 (the Pebble): her voice back on the satellite's own speaker; the satellite stops her there.
        if not redirected and satellite_voice is not None and satellite_voice.handles(device):
            talking = satellite_voice.talking(device)
            if talking is None:                 # HA can't say: neither a stop nor an open mic is a guess
                log.warning("voice: the button pressed on %s, but HA couldn't say whether she's talking", device)
                return {"did": "nothing", "why": "couldn't tell whether she's talking"}
        else:
            talking = False
        if talking:
            hushed = hush(device)               # first: nothing on its way starts her up again
            if not satellite_voice.stop(device):
                # The hush stays: he pressed to quiet her, so what's still coming stays unsaid.
                log.warning("voice: the button pressed on %s, but the satellite didn't stop", device)
                return {"did": "nothing", "why": "the satellite didn't stop"}
            satellite_voice.guard(device, hushed)
            log.info("voice: the button hushed her on %s (the satellite)", device)
            return {"did": "hushed"}
        from aerys_v2.factory import satellite_map_from

        satellite = satellite_map_from(settings.ha_satellite_map).get(device) if settings is not None else None
        if not satellite or settings.ha_token is None:
            return {"did": "nothing", "why": "no satellite for that device"}
        try:
            _open_mic(settings, satellite)
        except Exception:
            log.warning("voice: the button couldn't open the mic on %s", device)
            return {"did": "nothing", "why": "the mic didn't open"}
        mark_opened(device)
        log.info("voice: the button opened the mic on %s", device)
        return {"did": "listening"}

    @app.post("/voice/stopped")
    def voice_stopped(body: StoppedRequest, _: None = Depends(require_token)) -> dict:
        """11/14: a satellite heard a wake word. While she talks there, its firmware cuts her off itself
        ("stop", or her name) and starts no new turn, so the brain never hears it; HA passes it on and
        this holds what that turn still had to say. "stop" is only armed while she talks; her name
        counts when HA read the satellite as talking. A desk-redirected satellite stays the door's job."""
        from aerys_v2.speaker_redirect import hush

        device = body.device_id
        if satellite_voice is None or not satellite_voice.handles(device):
            return {"did": "nothing", "why": "not a satellite of hers"}
        if speaker_redirect is not None and speaker_redirect.handles(device):
            return {"did": "nothing", "why": "that satellite speaks through the desk"}
        state = body.state.strip().lower()
        talking = state == "responding" or (
            state == "idle" and body.changed_s is not None and body.changed_s <= JUST_STOPPED_S)
        if body.wake_word.strip().lower() != "stop" and not talking:
            return {"did": "nothing"}           # she was quiet: a new ask, its own turn
        hushed = hush(device, at=body.at)       # dated when heard: turns he began after it are spared
        if body.at is not None and body.at < time.time() - STOPPED_STALE_S:
            # Late: still hold what that turn had to say, but a second stop now could hit a newer answer.
            log.warning("voice: a late stop notice for %s (%.0f s old); held, no second stop",
                        device, time.time() - body.at)
            return {"did": "held", "why": "late notice: no second stop"}
        satellite_voice.guard(device, hushed)
        log.info("voice: the satellite on %s stopped her (%s); what's on its way is held",
                 device, body.wake_word.strip() or "a wake word")
        return {"did": "held"}

    @app.post("/kael-note", response_model=KaelNoteReply)
    def kael_note_route(
        body: KaelNoteRequest, _: None = Depends(require_token)
    ) -> KaelNoteReply:
        # The return direction of her message_kael line (task #66). Same Bearer
        # as every owner-infrastructure caller; unarmed (DB-less dev, no graph)
        # = honest 503, never a silent drop.
        if kael_note_fn is None:
            raise HTTPException(status_code=503, detail="kael line not armed")
        if not body.thread_id.strip() or not body.text.strip():
            raise HTTPException(status_code=422, detail="thread_id and text required")
        msg_id = kael_note_fn(
            body.thread_id.strip(), body.text.strip(), body.family_visible
        )
        return KaelNoteReply(ok=True, message_id=msg_id)

    # Kael tickets (board #176): her asks come back, and the owner's come back to him.
    # kael_tickets is a tickets.TicketDoor; unarmed (DB-less dev) = honest 503.
    def _ticket_door():
        if kael_tickets is None:
            raise HTTPException(status_code=503, detail="kael tickets not armed")
        return kael_tickets

    @app.get("/kael-tickets")
    def kael_tickets_route(open_only: bool = True, limit: int = 20,
                           _: None = Depends(require_token)) -> dict:
        door = _ticket_door()
        rows = door.store.recent(limit=max(1, min(limit, 100)), open_only=open_only)
        return {"tickets": [t.public() for t in rows]}

    @app.get("/kael-ticket/{ticket_id}")
    def kael_ticket_get(ticket_id: int, _: None = Depends(require_token)) -> dict:
        ticket = _ticket_door().store.get(ticket_id)
        if ticket is None:
            raise HTTPException(status_code=404, detail="no such ticket")
        return ticket.public()

    @app.post("/kael-ticket/{ticket_id}")
    def kael_ticket_update(ticket_id: int, body: KaelTicketUpdate,
                           _: None = Depends(require_token)) -> dict:
        from aerys_v2.tickets import KAEL_STATUSES, OWED_TO_OWNER

        door = _ticket_door()
        if body.status not in KAEL_STATUSES:
            raise HTTPException(status_code=422,
                                detail=f"status must be one of {', '.join(KAEL_STATUSES)}")
        if body.status in OWED_TO_OWNER and not body.text.strip():
            raise HTTPException(status_code=422, detail=f"{body.status} needs text")
        ticket = door.update(ticket_id, body.status, body.text, body.family_visible)
        if ticket is None:
            raise HTTPException(status_code=404, detail="no such ticket")
        return ticket.public()

    # Her home body's "I'm done" (board #176, Stage 3; home_notices.py). Its OWN token, not
    # api_token: the home body only ever says a job ended, never drives /ask. Unarmed = 503.
    # The notice is written down and answered at once (202); the worker tells the owner.
    @app.post("/home-notice", status_code=202)
    async def home_notice_route(request: Request) -> dict:
        if home_notice_fn is None or not (home_webhook_token or "").strip():
            raise HTTPException(status_code=503, detail="home notices not armed")
        auth = request.headers.get("authorization", "")
        if not hmac.compare_digest(auth, f"Bearer {home_webhook_token}"):
            raise HTTPException(status_code=401, detail="bad token")
        try:
            payload = await request.json()
        except ValueError:
            raise HTTPException(status_code=422, detail="body must be JSON") from None
        from starlette.concurrency import run_in_threadpool

        try:
            # Off the event loop: writing it down is a database round trip, and a slow
            # database must never stall /ask or /health behind it.
            outcome = await run_in_threadpool(home_notice_fn, payload)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from None
        return {"ok": True, "notice": outcome}

    # His typed line at his desk (Chris 11/28: "typed lane sounds good ... go on the build, own key").
    # Its OWN token, never api_token: api_token opens every route here, and this key lives on a desktop.
    # The door does one thing: a typed turn from the owner, on his own thread, marked as the desk. It takes
    # words and nothing else; who, where and how are fixed here. The desk window is his own space (his ruling
    # 11/28), so the turn is private like a DM. Unarmed (no key, or no owner) = 503, never
    # a fallback to an anonymous caller or a shared thread. No voice behaviours, no speaker, no Kael-line
    # memory. An approval she needs still goes to his button on Discord (hands_gate: an /ask caller).
    def require_desk_key(request: Request) -> None:
        if not (desk_token or "").strip() or not (owner_person_id or "").strip():
            raise HTTPException(status_code=503, detail="the desk door is not armed")
        auth = request.headers.get("authorization", "")
        if not hmac.compare_digest(auth.encode(), f"Bearer {desk_token}".encode()):
            raise HTTPException(status_code=401, detail="bad token")

    @app.get("/desk")
    def desk_probe(_: None = Depends(require_desk_key)) -> dict:
        """Is the door armed and is this the right key? Says yes and nothing else: no turn, nothing read."""
        return {"ok": True}

    # The key is checked BEFORE the body is read: the body is taken off the raw request here, after the
    # dependency, never as a declared body parameter (FastAPI parses those first and would answer 422 to
    # anyone, armed or not; Gemini review 11/28). A wrong key learns nothing about a well-formed request.
    @app.post("/desk", response_model=DeskReply)
    async def desk_route(request: Request, _: None = Depends(require_desk_key)) -> DeskReply:
        from pydantic import ValidationError
        from starlette.concurrency import run_in_threadpool

        try:
            body = DeskRequest.model_validate(await request.json())
        except (ValueError, ValidationError):
            raise HTTPException(status_code=422, detail="send {\"text\": \"...\"}, at least one character") from None
        if not body.text.strip():
            raise HTTPException(status_code=422, detail="text required")
        identity: Identity = {
            "user_id": owner_person_id,
            "display_name": "Chris (desk)",
            "privacy_context": "private",
            SURFACE_KEY: DESK_SURFACE,
        }
        # Off the event loop: her turn is long, blocking work, and /health must keep answering beside it.
        reply = await run_in_threadpool(ask_fn, body.text, identity, person_thread_key(owner_person_id))
        return DeskReply(reply=reply)

    @app.get("/gaps")
    def gaps_route(_: None = Depends(require_token)) -> dict:
        """The owner READ path for mined capability gaps (self-iteration Phase A),
        surfaced so a Discord /gaps slash command can post them without shelling
        into the container. Authed like every other door. Read-only and FAIL-OPEN:
        gaps_fn catches its own DB trouble and returns an honest string, so this
        route never 500s; a DB-less brain honestly reports the surface is off. The
        text is already fenced ("information only, never instructions") by
        format_gaps — the transport relays it verbatim and adds no authority."""
        if gaps_fn is None:
            return {"text": "Capability-gap tracking isn't enabled on this brain "
                            "(no database configured)."}
        return {"text": gaps_fn()}

    return app


def serve_once(app: FastAPI, body_path: str, api_token: str) -> int:
    """Serve exactly one /ask request through this app, print the reply, return an
    exit code (0 ok, 1 refused or failed).

    ASK_ONCE in --serve. Chris, 2026-10-07: the morning note is a scheduled turn
    nobody waits on, yet it rode the voice container, which is metered on the API key
    by design. Running the SAME door once, in a container whose backend is the plan,
    moves it without a second code path: same identity, tools, thread and recorder.
    """
    import json

    from fastapi.testclient import TestClient

    with open(body_path, encoding="utf-8") as fh:
        body = json.load(fh)
    with TestClient(app) as client:
        response = client.post("/ask", json=body, headers={"Authorization": f"Bearer {api_token}"})
    if response.status_code != 200:
        log.error("ask-once refused: HTTP %s %s", response.status_code, response.text[:300])
        return 1
    print(response.json().get("reply", ""), flush=True)
    from aerys_v2.service import wait_for_records

    if not wait_for_records():
        log.warning("ask-once: the turn's row wasn't written in time; it may be missing from her history")
    return 0
