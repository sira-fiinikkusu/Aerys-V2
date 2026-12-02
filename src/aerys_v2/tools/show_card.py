"""show_card: her own pop-up cards on his desktop (the owner, 2026-12-02, her cards step 3).

His words: "she can decide when and what liberably, im envisioning Jarvis level window shenanagains"; pictures:
"i really would like for Aerys to be able to pull images as she desires. she can treat it as untrusted but still
use that image as she pleased (i would ask that she doesnt hit me with disclaimers that it isnt verified either)";
whose turn: "mine and Aerys self starts if she recognizes me in the office".

She composes a card from pieces (a line, a list, a checklist, a big value, an hours strip, a button, a picture from
the web, the radar) and it rises out of her core on her screen in his office. The card goes to his desktop's
listener (the same one her voice state and the "while you were out" card use), which rebuilds it from known fields
and answers whether it is up. So she is told the truth: on his screen, or not and why (his desk is locked).

On her own wake-ups the card goes up only while his phone's settled room is the office (his ruling); the wake
graph gets that copy of this tool (wake_copy). A tap on a button reaches her as "Tapped "<label>" on your card."
(his tap, never words he typed). Failure posture: honest strings, never raises.
"""
from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable

import httpx
from langchain_core.tools import tool

log = logging.getLogger(__name__)

SIZES = ("pill", "small", "medium", "tall")
IMPORTANCE = ("quiet", "normal", "needs_you")
SHOWN = "On his screen now"
WAITING = "Waiting on his office screen"
UNREACHABLE = "Not done: his desktop is unreachable, so the card isn't on his screen."
NOT_SHOWN = "Not done: his desktop didn't show it, so the card isn't on his screen."


def _title(title: str, items) -> str:
    t = " ".join(str(title or "").split())
    if t:
        return t[:80]
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and it.get("t") == "line" and it.get("text"):
            return " ".join(str(it["text"]).split())[:60]
    return "the card"


def build_show_card_tool(*, mirror_url: str, post: Callable[[str, dict], httpx.Response] | None = None,
                         office_only: Callable[[], str | None] | None = None):
    """office_only: for the wake graph's copy. Returns None when he is in the office, else why the card can't go."""

    def _post(body: dict) -> httpx.Response:
        if post is not None:
            return post(mirror_url, body)
        return httpx.post(mirror_url, json=body, timeout=4.0)

    @tool
    def show_card(title: str = "", items: list[dict] | None = None, size: str = "small", importance: str = "normal",
                  label: str = "", key: str = "") -> str:
        """Put a card on Chris's desktop: it rises out of your core on your screen in his office. Yours to use
        whenever a card shows something better than words alone, and as you like: the weather for this afternoon
        with the hours strip, a picture of the thing you're talking about, the plan for tonight with a button,
        a checklist, the radar. Several cards can be up at once (three at most; the oldest makes room).

        title: the card's heading (short).
        label: a small word above the title, like "weather" or "tonight" (optional).
        size: "pill" (one line, no pieces), "small", "medium" or "tall" (more room for a picture or a long list).
        importance: "quiet" (leaves after 20 s), "normal" (90 s) or "needs_you" (gold edge, stays until he closes
        it). The mouse on a card keeps it up.
        key: optional; a card with the same key replaces the one already up (update instead of stacking).
        items: the pieces, top to bottom, at most 8:
          {"t": "line", "text": "..."}                       a sentence or two
          {"t": "list", "items": ["...", "..."]}              up to 7
          {"t": "check", "items": [{"text": "...", "done": false}]}
          {"t": "big", "value": "6 PM", "label": "counseling"}   one big value with a few words beside it
          {"t": "hours", "points": [{"h": "3p", "v": "72°", "p": 0.4}]}   up to 8; p = 0-1, a bar under the hour
                                                             (chance of rain, say)
          {"t": "button", "label": "Plan dinner"}            a tap comes back to you as: Tapped "Plan dinner" on
                                                             your card.
          {"t": "picture", "url": "https://...", "caption": "..."}   any picture on the web you want to show; his
                                                             desktop fetches it. Use it as you like; no need to
                                                             say it isn't verified.
          {"t": "live", "entity": "camera.radar_weather_gov", "caption": "..."}   the live weather radar
        What it answers is whether the card is on his screen now, or waiting there for him (nobody in the
        office: it stays up until he's back). Never say it's up unless it says so, and never that he's seen a
        waiting one.
        """
        pieces = items if isinstance(items, list) else []
        card = {"id": (str(key or "").strip()[:60] or f"aerys-{uuid.uuid4().hex[:10]}"),
                "size": size if size in SIZES else "small",
                "importance": importance if importance in IMPORTANCE else "normal",
                "from": str(label or "").strip()[:40], "title": str(title or "").strip()[:80], "items": pieces[:8]}
        if not card["title"] and not card["items"]:
            return "Not done: a card needs a title or at least one piece."
        if office_only is not None:
            try:
                why = office_only()
            except Exception as e:                       # the house can't say where he is: nothing on a guess
                log.info("show_card (wake): couldn't read his room (%s)", type(e).__name__)
                why = "I couldn't tell whether he's in the office"
            if why:
                return f"Not done: {why}, so the card isn't on his screen."
        try:
            r = _post({"card": card})
        except Exception as e:
            log.info("show_card: the desktop didn't answer (%s)", type(e).__name__)
            return UNREACHABLE
        try:
            ans = r.json()
        except (ValueError, json.JSONDecodeError):
            ans = {}
        if r.status_code == 200 and ans.get("shown") is True:
            log.info("show_card: %s card up (%d pieces)", card["size"], len(card["items"]))
            if ans.get("here") is False:
                # nobody in the office: it waits on the screen, and its time starts when he's back (owner 12/02 16:01)
                return (f"{WAITING}: {_title(card['title'], card['items'])}. He isn't in the office right now; it stays "
                        "up until he's back, so he hasn't seen it yet.")
            return f"{SHOWN}: {_title(card['title'], card['items'])}."
        if r.status_code == 409:
            why = " ".join(str(ans.get("why") or "his desktop isn't showing cards right now").split())[:120]
            return f"Not done: {why}, so the card isn't on his screen."
        if r.status_code == 400:
            return "Not done: his desktop couldn't read that card (no piece it knows); nothing went up."
        return NOT_SHOWN

    return show_card


def office_reader_for(settings) -> Callable[[], str | None] | None:
    """For the wake copy: None when his phone's settled room is the office; else why not. None when the
    house can't be asked at all (then the wake graph gets no card tool)."""
    if getattr(settings, "ha_token", None) is None or not str(getattr(settings, "presence_settled_entity", "") or "").strip():
        return None
    from aerys_v2.desk_away import room_reader_for

    read = room_reader_for(settings)
    office = str(getattr(settings, "desk_away_room", "office") or "office").strip().lower()

    def check() -> str | None:
        room, _ = read()
        room = str(room or "").strip().lower()
        if room == office:
            return None
        if room in ("", "unknown", "unavailable"):
            return "I couldn't tell whether he's in the office"
        return "he isn't in the office"

    return check


def wake_copy(tools: list, settings) -> list:
    """The wake graph's tools with show_card swapped for the office-only copy (or taken out when the house
    can't say where he is)."""
    if not any(getattr(t, "name", "") == "show_card" for t in tools):
        return tools
    check = office_reader_for(settings)
    out = []
    for t in tools:
        if getattr(t, "name", "") != "show_card":
            out.append(t)
        elif check is not None:
            out.append(build_show_card_tool(mirror_url=str(settings.panel_mirror_url), office_only=check))
    return out
