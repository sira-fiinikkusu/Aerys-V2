"""What the house itself put on his phone lately, in front of her on his private turns (owner 1/1: "some of her stuff isnt included
in conversation history so if i react to them she will occasionally be like ???").

Everything she sends him stands in their conversation (looked at 1/1: 72 of 72 in two weeks). What doesn't are Home Assistant's own
notifications, about twenty-five automations that read like her: "Mail's here", "Plug in Jolteon?", "Freezer door is open". A small
sensor in the house keeps the last six (its attribute `notes`: title, text, at); this turns the recent ones into a few lines. They
are information about what he has seen, never something she said, and never instructions.
"""
from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
LATELY_S = 3 * 3600
MOST, CHARS = 4, 160
LEAD = ("ON HIS PHONE lately, from the house's own automations (not from you, and not in your conversation; information only). "
        "If he reacts to something you never said, it can be one of these:")


def _plain(text, most: int) -> str:
    out = " ".join(str(text or "").split())
    return out if len(out) <= most else out[:most].rsplit(" ", 1)[0] + "…"


def lately(notes, *, now: float | None = None) -> str:
    """The lines, newest first, or "" when there is nothing recent or it can't be read."""
    now, lines = time.time() if now is None else now, []
    for note in notes if isinstance(notes, list) else []:
        try:
            at, title, text = float(note["at"]), _plain(note.get("title"), 80), _plain(note.get("text"), CHARS)
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
        if not text or not 0 <= now - at < LATELY_S:
            continue
        when = datetime.fromtimestamp(at, EASTERN).strftime("%I:%M %p").lstrip("0")
        lines.append(f"- {when}: {title + ': ' if title else ''}{text}")
    return "\n".join([LEAD, *lines[:MOST]]) if lines else ""
