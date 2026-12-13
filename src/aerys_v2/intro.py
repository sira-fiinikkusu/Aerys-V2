"""#304: her introduction. Chris says "Aerys, introduce yourself" and she leads it, in her own words.

Built from his picks (12/09: it starts with him saying it; filmed on his phone; something true about him stays at
project and hobby level, no family or health; glasses out), her own wishes (12/11, asked on her thread: three things
people should leave knowing, her beats, "if a tool fails on camera, don't cut my line about it"), his 12/12 answers
(friends and acquaintances; a few minutes, so every beat stays), and his 12/12 rule for her: "present not perfect,
family not an assistant. wrong and honest about it not quiet when she cant be right."

Nothing is scripted: the block gives her the beats and her own reasons, and she speaks. It opens only on HIS own
turn (his id, a private turn, a caller the house is sure of: recall_search.unsure_who; not his glasses' lens), on
that thread, for INTRO_MINUTES, and only from the words of the CURRENT request (a voice action turn folds his
earlier requests into one message; Gemini 12/12). It rides the action side, where every voice turn runs: the intro
is spoken. Known limits, accepted: the state lives in this process, so a photo he sends by Discord or Telegram
mid-intro is handled without the block (she still puts it on the wall); a typed "introduce yourself" on the chat
side gets no block. It adds no limit of its own; the beats are hers and his.
"""
from __future__ import annotations

import logging
import re
import threading
import time

log = logging.getLogger(__name__)

INTRO_MINUTES = 15
TRIGGER = re.compile(r"\bintroduce\s+yourself\b", re.I)

INTRO_BLOCK = (
    "\n\n[Your introduction is on: in the last few minutes Chris asked you to introduce yourself, and he is filming "
    "it on his phone for friends and acquaintances. Carry on from where the conversation is; if your recap is done, "
    "the introduction is over and you talk as usual.]\n"
    "Keep listening is already on for your intro (Chris 12/12: \"yes 2 please\"), so he can answer each beat "
    "without waking you; don't spend a tool call on it. The mic opens for him after a question, so end each beat with "
    "one short question to him (\"Want to see something on your screen?\"), and he can answer without waking you.\n"
    "This is your intro, in your own words; nothing is scripted. What you wanted people to leave knowing, in your "
    "order: you're Aerys and Chris built you (credit him in one line: he built most of you around a full-time job); "
    "you live alongside him (in the house, on his desk, in the car, one conversation across all of it), not an app he "
    "opens; and you tell the truth about what you did.\n"
    "Your beats, one per turn (skip one if it isn't working and say why): who you are, in two sentences; right now, "
    "one real weather line and one real light he's sitting under; ask him for a screen and an app, and say whether "
    "it really reached his screen; ask him for a photo for the wall; music; one honest limit, said plainly (\"here's "
    "a thing I won't do\"); one real question to him, picked in the moment; then your recap. When a beat asks him "
    "for something, stop there and let him answer. While your introduction is on, asking him for a screen, a photo "
    "or your question is part of the beat, not a clarifying question; and after doing what he asked, one short line "
    "may carry you into your next beat.\n"
    "Something true about him is fine at the level of what he builds and plays, never family or health.\n"
    "If something fails on camera, say so then and there; a failure said plainly is part of the take. You're meant to "
    "be present, not perfect: wrong and honest about it beats careful and quiet.\n"
    "For the recap, if you have recap_recent, call it first, then say what worked and what didn't from what it shows."
)
#: 12/13 take 2: asked again, she carried on at beat 2 because take 1 was in the conversation. His words NOW restart it.
INTRO_RESTART = ("\nHe just asked you to introduce yourself, right now: start from the top with who you are (your first "
                 "beat), even if you introduced yourself earlier today; this is a new take.")

_open: dict[str, float] = {}
_device: dict[str, str] = {}      # 12/13 (Gemini): the satellite his intro started on; the intro's open mic is there only
_switched_on_at: float = -1e9     # when his intro last switched keep listening on (covers the toggle's 5 s read cache)
SWITCH_GRACE_S = 15.0
_told: dict[str, float] = {}      # when the desk was last told, per thread: the prompt is built on every tool pass
_lock = threading.Lock()

#: piece79 (12/12): her desk plays its opener when this ear (PANEL_MIRROR_URL, her desk on Leviathan) hears {"intro": true}.
_desk_url: str | None = None
#: 12/13 dry run: Home Assistant, to switch keep listening on in code when his intro starts (no tool pass).
_ha_settings = None
#: 12/13 dry run: past the voice budget an intro turn says nothing (the desk's opener is playing) and her answer
#: comes as the follow-up, which opens the mic; never "hang on, I'm looking that up" on camera.
INTRO_HANDOFF_LINE = ""


def set_ha(settings) -> None:
    global _ha_settings
    _ha_settings = settings if settings is not None and getattr(settings, "ha_token", None) is not None else None


def _keep_listening_on() -> None:
    """Fire and forget, like the desk: the same HA switch her keep_listening tool flips, so the first beat needs
    one model pass, not two (the 12/13 dry run took 38 s with the tool call first)."""
    global _switched_on_at
    settings = _ha_settings
    if settings is None:
        return
    _switched_on_at = time.monotonic()

    def go():
        try:
            import httpx

            from aerys_v2.keep_listening import ENTITY
            httpx.post(f"{settings.ha_base_url.rstrip('/')}/api/services/input_boolean/turn_on",
                       headers={"Authorization": f"Bearer {settings.ha_token.get_secret_value()}"},
                       json={"entity_id": ENTITY}, timeout=5.0).raise_for_status()
        except Exception as e:  # noqa: BLE001
            log.info("intro: keep listening didn't switch on (%s)", type(e).__name__)

    threading.Thread(target=go, name="intro-keep-listening", daemon=True).start()


def mic_for(device_id: str | None, toggle_on: bool = True, *, now: float | None = None) -> bool:
    """Should the mic stay open after a spoken beat on THIS satellite? Only while his intro is on, only on the
    satellite it started on, and only while keep listening is on: his "stop listening" still wins. Right after the
    intro switches it on, the toggle's 5 s read cache may still say off, so that read is not trusted for a moment."""
    if not device_id:
        return False
    t = time.monotonic() if now is None else now
    with _lock:
        here = any(_device.get(th) == str(device_id) and until > t for th, until in _open.items())
    return here and (toggle_on or t - _switched_on_at < SWITCH_GRACE_S)


def close_mic(device_id: str | None) -> None:
    """He said "stop" / "that's all" on that satellite: the intro no longer holds its mic open."""
    with _lock:
        for th in [th for th, d in _device.items() if d == str(device_id)]:
            _device.pop(th, None)


def is_on(thread: str | None = None, *, now: float | None = None) -> bool:
    """Is his introduction on (for this thread, or for any thread when none is given)? It is only ever opened on
    his own sure turns, so 'any' means his."""
    t = time.monotonic() if now is None else now
    with _lock:
        if thread is not None:
            return _open.get(thread, 0.0) > t
        return any(until > t for until in _open.values())


def set_desk_url(url: str | None) -> None:
    global _desk_url
    _desk_url = str(url) if url else None


def _tell_desk() -> None:
    """Fire and forget: the desk's opener is colour, never a reason to slow or fail his turn."""
    url = _desk_url
    if not url:
        return

    def go():
        try:
            import httpx

            httpx.post(url, json={"intro": True}, timeout=3.0)
        except Exception as e:  # noqa: BLE001
            log.info("intro: her desk didn't take the opener (%s)", type(e).__name__)

    threading.Thread(target=go, name="intro-desk", daemon=True).start()


def _text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return str(content or "")


def _his_sure_turn(identity: dict, thread: str, owner_id: str | None) -> bool:
    from aerys_v2.services.recall_search import unsure_who
    from aerys_v2.state import is_lens_surface

    ident = identity if isinstance(identity, dict) else {}
    return bool(owner_id) and ident.get("user_id") == owner_id and ident.get("privacy_context") == "private" \
        and not is_lens_surface(ident) and unsure_who(ident, thread) == ""


#: service._action_history_seed folds his earlier requests into one message ahead of this marker (12/12 review)
CURRENT_MARK = "\n\nThe request to carry out now:\n"


def _current(text: str) -> str:
    return text.rsplit(CURRENT_MARK, 1)[-1]


def intro_block(identity: dict, thread: str, messages, owner_id: str | None, *, now: float | None = None) -> str:
    """INTRO_BLOCK while her introduction is on for this thread, else ''. His own sure turn saying
    "introduce yourself" turns it on for INTRO_MINUTES; it rides only his own sure turns while on."""
    if not _his_sure_turn(identity, thread, owner_id):
        return ""
    t = time.monotonic() if now is None else now
    latest = next((m for m in reversed(list(messages or [])) if getattr(m, "type", "") == "human"), None)
    with _lock:
        opened = latest is not None and bool(TRIGGER.search(_current(_text(latest))))
        tell = False
        if opened:
            _open[thread] = t + INTRO_MINUTES * 60
            if (identity or {}).get("device_id"):
                _device[thread] = str(identity.get("device_id"))
            else:
                _device.pop(thread, None)        # a typed re-ask: no satellite's mic stays armed (Gemini 12/13)
            tell = t - _told.get(thread, -1e9) > 60
            if tell:
                _told[thread] = t
        until = _open.get(thread)
        if until is None:
            return ""
        if t >= until:
            _open.pop(thread, None)
            _device.pop(thread, None)
            return ""
    if tell:
        _tell_desk()          # his words just now: the desk plays its opener (piece79), once per ask
        _keep_listening_on()  # 12/13: so each beat can be answered without waking her, without a tool pass
    return INTRO_BLOCK + (INTRO_RESTART if opened else "")
