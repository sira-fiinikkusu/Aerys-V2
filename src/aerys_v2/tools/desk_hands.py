"""desktop: her hands on his desktop (#270; owner 12/08 17:11 "yes to all 6", 17:16 gates).

A FIXED list of named actions, done by his desktop itself (her ear on it, aerysos-ear): open an app (on a named
screen), move or focus a window, media, screens off or on, lock. She sends names only; the desktop turns each name
into a command from its own table, so nothing here is ever a command, a path or an argument. "list" shows what's
there (his apps, the screen names, the media actions).

Who (17:16 "1. (a) only me"): his turns and the turns she starts herself, as her cards (owner_only.OWNER_ONLY).
After outside text in the same turn it goes straight through, as cards and home control do (17:16 "2. (a)").
His switch in her settings pane ("she can touch the desktop", on by default) is checked by the desktop itself on
every action; off, it answers NOT DONE and says so.

Honest by construction: DONE only with what the desktop read back after doing it; anything else is NOT DONE with
the reason. Never raises.
"""
from __future__ import annotations

import logging
from typing import Callable

import httpx
from langchain_core.tools import tool

log = logging.getLogger(__name__)

ACTIONS = ("list", "open_app", "move_window", "focus_window", "close_window", "media", "screens_off", "screens_on",
           "lock")         # close_window: his 12/08 19:00 "yeah she can close windows"
TIMEOUT_S = 15.0          # opening an app waits up to 8 s for its window; the lock up to 5 s
SWITCHED_OFF = ("NOT DONE: Chris has switched my desktop hands off in my settings pane, so I can't do that right "
                "now. He can switch them back on there.")


def _choices(answer: dict) -> str:
    parts = []
    for key, label in (("apps", "apps"), ("screens", "screens"), ("media", "media actions"),
                       ("windows", "open windows"), ("actions", "actions")):
        v = answer.get(key)
        if isinstance(v, dict) and v:
            parts.append(f"{label}: " + ", ".join(f"{k} ({n})" for k, n in sorted(v.items())))
        elif isinstance(v, list) and v:
            parts.append(f"{label}: " + ", ".join(str(x) for x in v))
    return (" " + "; ".join(parts) + ".") if parts else ""


def build_desk_hands_tool(*, mirror_url: str, key: str, post: Callable[..., httpx.Response] | None = None):
    """Close over her ear's address and her key; return the desktop tool."""

    def _post(body: dict) -> httpx.Response:
        if post is not None:
            return post(mirror_url, body, {"X-Aerys-Key": key})
        return httpx.post(mirror_url, json=body, headers={"X-Aerys-Key": key}, timeout=TIMEOUT_S)

    @tool
    def desktop(action: str, app: str = "", screen: str = "", do: str = "") -> str:
        """Do one named thing on Chris's desktop (Leviathan), the way he would with his hands, and say what happened.

        action: one of "list" (his apps, the screen names and the media actions), "open_app", "move_window",
          "focus_window", "close_window", "media", "screens_off", "screens_on", "lock".
        app: for open_app, the app's id from "list" (e.g. "firefox"); for move_window / focus_window / close_window, a
          word from the window's name (e.g. "firefox").
        screen: "left", "top", "bottom" or "right" (open_app and move_window; screens_off/on: one screen, or all
          when empty).
        do: for media, one of play, pause, toggle, next, previous, volume_up, volume_down, mute, unmute.

        Returns DONE with what the desktop saw after doing it, or NOT DONE with the reason (and the choices when a name
        wasn't on the list). Say what it says; never say it happened unless it says DONE. Lock never unlocks. A window
        asked to close that is still open (it may be asking to save) is NOT DONE: tell him.
        """
        act = (action or "").strip()
        if act not in ACTIONS:
            return f"NOT DONE: '{act}' isn't one of my desktop actions. They are: {', '.join(ACTIONS)}."
        body: dict = {"name": act}
        for k, v in (("app", app), ("screen", screen), ("do", do)):
            v = (v or "").strip()
            if v:
                body[k] = v
        try:
            r = _post({"act": body})
        except httpx.HTTPError as exc:
            log.warning("desktop: his desktop couldn't be reached (%s)", type(exc).__name__)
            return "NOT DONE: his desktop couldn't be reached (Leviathan may be off or asleep)."
        try:
            answer = r.json() if r.content else {}
        except ValueError:
            answer = None
        if not isinstance(answer, dict):           # Codex #270 r1 #3: checked where it enters, said, never raised
            log.warning("desktop: her ear answered HTTP %s with something that isn't an answer", r.status_code)
            return (f"NOT SURE: his desktop answered (HTTP {r.status_code}) but not in a way I can read, so I can't say "
                    "whether it happened. Ask him to look, or try again.")
        if r.status_code == 423:
            return SWITCHED_OFF
        if r.status_code == 403:
            log.warning("desktop: her ear refused the key")
            return "NOT DONE: his desktop didn't accept my key, so nothing was done."
        saw = answer.get("saw") if isinstance(answer.get("saw"), str) and answer.get("saw").strip() else ""
        if answer.get("unknown") is True:          # the desktop was asked, and couldn't read back what happened
            return f"NOT SURE: {str(answer.get('why') or 'his desktop could not read back what happened')[:300]}."
        if r.status_code == 200 and answer.get("done") is True:
            if act == "list":
                if isinstance(answer.get("apps"), dict):
                    return "DONE: what I can use on his desktop." + _choices(answer)
            elif saw:
                return f"DONE: {saw.strip()[:300]}."
            # Codex #270 r1 #1: "done" without what the desktop read back is never a DONE
            log.warning("desktop: her ear said done without a read-back (%s)", act)
            return ("NOT SURE: his desktop said it was done but didn't say what it saw afterwards, so I can't confirm "
                    "it. Ask him to look, or try again.")
        why = str(answer.get("why") or f"his desktop answered HTTP {r.status_code}")[:200]
        seen = f" It shows: {saw.strip()[:300]}." if saw else ""
        return f"NOT DONE: {why}.{seen}{_choices(answer)}"

    return desktop
