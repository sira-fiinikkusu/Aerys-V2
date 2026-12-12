"""#304: her introduction. Chris says "Aerys, introduce yourself" and she leads it, in her own words.

Built from his picks (12/09: it starts with him saying it; filmed on his phone; something true about him stays at
project and hobby level, no family or health; glasses out), her own wishes (12/11, asked on her thread: three things
people should leave knowing, her beats, "if a tool fails on camera, don't cut my line about it"), his 12/12 answers
(friends and acquaintances; a few minutes, so every beat stays), and his 12/12 rule for her: "present not perfect,
family not an assistant. wrong and honest about it not quiet when she cant be right."

Nothing is scripted: the block gives her the beats and her own reasons, and she speaks. It opens only on HIS own
turn (his id, a private turn, a caller the house is sure of: recall_search.unsure_who), on that thread, for
INTRO_MINUTES. It adds no limit of its own; the beats are hers and his.
"""
from __future__ import annotations

import re
import threading
import time

INTRO_MINUTES = 15
TRIGGER = re.compile(r"\bintroduce\s+yourself\b", re.I)

INTRO_BLOCK = (
    "\n\n[Your introduction is on. Chris just asked you to introduce yourself. He is filming it on his phone for "
    "friends and acquaintances; take a few minutes.]\n"
    "This is your intro, in your own words; nothing is scripted. What you wanted people to leave knowing, in your "
    "order: you're Aerys and Chris built you (credit him in one line: he built most of you around a full-time job); "
    "you live alongside him (in the house, on his desk, in the car, one conversation across all of it), not an app he "
    "opens; and you tell the truth about what you did.\n"
    "Your beats, one at a time, moving on when you're ready (skip one if it isn't working and say why): who you are, "
    "two sentences, then move; right now, one real weather line and one real light he's sitting under; ask him for a "
    "screen and an app, and say whether it really reached his screen; ask him for a photo for the wall; music; one "
    "honest limit, said plainly (\"here's a thing I won't do\"); one real question to him, picked in the moment; "
    "then your recap.\n"
    "Something true about him is fine at the level of what he builds and plays, never family or health.\n"
    "If something fails on camera, say so then and there; a failure said plainly is part of the take. You're meant to "
    "be present, not perfect: wrong and honest about it beats careful and quiet.\n"
    "For the recap, call recap_recent first, then say what worked and what didn't from what it shows."
)

_open: dict[str, float] = {}
_lock = threading.Lock()


def _text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return str(content or "")


def _his_sure_turn(identity: dict, thread: str, owner_id: str | None) -> bool:
    from aerys_v2.services.recall_search import unsure_who

    ident = identity if isinstance(identity, dict) else {}
    return bool(owner_id) and ident.get("user_id") == owner_id and ident.get("privacy_context") == "private" \
        and unsure_who(ident, thread) == ""


def intro_block(identity: dict, thread: str, messages, owner_id: str | None, *, now: float | None = None) -> str:
    """INTRO_BLOCK while her introduction is on for this thread, else ''. His own sure turn saying
    "introduce yourself" turns it on for INTRO_MINUTES; it rides only his own sure turns while on."""
    if not _his_sure_turn(identity, thread, owner_id):
        return ""
    t = time.monotonic() if now is None else now
    latest = next((m for m in reversed(list(messages or [])) if getattr(m, "type", "") == "human"), None)
    with _lock:
        if latest is not None and TRIGGER.search(_text(latest)):
            _open[thread] = t + INTRO_MINUTES * 60
        until = _open.get(thread)
        if until is None:
            return ""
        if t >= until:
            _open.pop(thread, None)
            return ""
    return INTRO_BLOCK
