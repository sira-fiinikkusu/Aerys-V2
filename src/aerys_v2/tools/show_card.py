"""show_card: her own pop-up cards on his desktop (the owner, 2026-12-02, her cards step 3).

His words: "she can decide when and what liberably, im envisioning Jarvis level window shenanagains"; pictures:
"i really would like for Aerys to be able to pull images as she desires. she can treat it as untrusted but still
use that image as she pleased (i would ask that she doesnt hit me with disclaimers that it isnt verified either)";
whose turn: "mine and Aerys self starts if she recognizes me in the office".

She composes a card from pieces (a line, a list, a checklist, a big value, an hours strip, a button, a picture from
the web, the radar) and it rises out of her core on her screen in his office. The card goes to his desktop's
listener (the same one her voice state and the "while you were out" card use), which rebuilds it from known fields
and answers whether it is up. So she is told the truth: on his screen, or not and why (his desk is locked).

On her own wake-ups too (owner 12/06 10:32, "4. a. yes", changing 12/02's office-only rule): a card she starts
herself goes to his desktop like any other and, when nobody is in the office, waits there until he's back; she is
told so and never that he has seen it. A tap on a button reaches her as "Tapped "<label>" on your card."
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

SIZES = ("pill", "small", "medium", "tall", "wide", "large", "page")
PLACES = ("left", "right", "center", "auto")
PIECES = ("line", "list", "check", "big", "hours", "button", "picture", "web", "value", "chart", "live", "timeline")
IMPORTANCE = ("quiet", "normal", "needs_you")
SHOWN = "On his screen now"
WAITING = "Waiting on his office screen"
UNREACHABLE = "Not done: his desktop is unreachable, so the card isn't on his screen."
NOT_SHOWN = "Not done: his desktop didn't show it, so the card isn't on his screen."
#: A picture from her home machine, sent along as its bytes: at most this big (his desktop's own limit).
PICTURE_BYTES = 6 * 1024 * 1024
_PICTURE_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")


def _is_picture(head: bytes) -> bool:
    return head.startswith(_PICTURE_MAGIC) or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")


def home_file_reader(*, home_url: str, home_token: str, get: Callable | None = None) -> Callable[[str], bytes | str]:
    """A file from her home workspace, for a picture on a card (Chris 12/02 23:45: "if she completes a browser task
    I'd like to see it"). The same fetch send_file_to_chris uses (GET {home_url}/files/{path}, the home server's own
    token, confined to her workspace there). Returns the bytes, or why not (a plain reason)."""
    from urllib.parse import quote

    from aerys_v2.tools.send_file import _relative

    base = str(home_url).rstrip("/")
    headers = {"Authorization": f"Bearer {home_token}"}
    fetch = get or (lambda url, hdrs: httpx.get(url, headers=hdrs, timeout=20.0))

    def read(path: str) -> bytes | str:
        rel = _relative(path)
        if not rel:
            return "say which file: its path in your home workspace"
        if rel == ".." or rel.startswith("../"):
            return "that path leaves your home workspace"
        try:
            r = fetch(f"{base}/files/{quote(rel, safe='/')}", headers)
        except Exception as e:
            log.info("show_card: home machine unreachable (%s)", type(e).__name__)
            return f"I couldn't reach my home machine for {rel} ({type(e).__name__})"
        if r.status_code == 404:
            return f"there's no file at {rel} in my home workspace"
        if r.status_code == 413:
            return f"{rel} is too big for a card"
        if r.status_code in (401, 403):
            return "my home machine refused the request"
        if r.status_code != 200:
            return f"my home machine answered HTTP {r.status_code} for {rel}"
        data = bytes(r.content or b"")
        if len(data) > PICTURE_BYTES:
            return f"{rel} is too big for a card (over 6 MB)"
        if not _is_picture(data[:16]):
            return f"{rel} isn't a picture (PNG, JPEG, GIF or WebP)"
        return data

    return read


def home_file_reader_for(settings) -> Callable[[str], bytes | str] | None:
    """The reader when her home machine is set up (home_url and its token), else None."""
    url = str(getattr(settings, "home_url", "") or "").strip()
    token = getattr(settings, "home_api_token", None)
    if not url or token is None:
        return None
    return home_file_reader(home_url=url, home_token=token.get_secret_value())


def _title(title: str, items) -> str:
    t = " ".join(str(title or "").split())
    if t:
        return t[:80]
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and it.get("t") == "line" and it.get("text"):
            return " ".join(str(it["text"]).split())[:60]
    return "the card"


#: What his desktop keeps of one card and one piece (its listener, clean_card); the rest never reaches the screen.
CARD_PIECES = 8
PIECE_HOLDS = {"list": ("items", 7), "check": ("items", 7), "hours": ("points", 8)}
LINE_CHARS = 700


def _left_off(card: dict) -> list[str]:
    """What of a card as she wrote it doesn't fit on it, in words (12/24: it vanished without one)."""
    pieces = [p for p in card.get("items") or [] if isinstance(p, dict)] if isinstance(card.get("items"), list) else []
    out = []
    for p in pieces[CARD_PIECES:]:
        what = " ".join(str(p.get("text") or p.get("label") or p.get("value") or p.get("caption") or "").split())
        out.append(f"a {p.get('t')} piece" + (f' ("{what[:40]}")' if what else ""))
    for p in pieces[:CARD_PIECES]:
        key, holds = PIECE_HOLDS.get(p.get("t"), ("", 0))
        over = len(p[key]) - holds if key and isinstance(p.get(key), list) else 0
        if over > 0:
            out.append(f"the last {over} of the {p['t']} (it holds {holds})")
        if p.get("t") == "line" and len(" ".join(str(p.get("text") or "").split())) > LINE_CHARS:
            out.append(f"the end of a line (it holds {LINE_CHARS} characters)")
    return out


#: What she is told about videos on a card; only when they can be (video_piece).
VIDEO_PIECE_DOC = """
          {"t": "picture", "video": "https://...", "start": "0:03", "end": "0:08", "caption": "..."}   part of a video
                                                             someone sent (its link exactly as it appeared), playing
                                                             silently over and over: "put that up on my screen",
                                                             "make that a gif". Left out, start and end are the
                                                             video's own. With "at": "0:05" instead: the picture at
                                                             that moment; and "beside_video" and "beside_at" too: the
                                                             same moment of two videos side by side. The clip with its
                                                             sound goes to his DM instead (send_video_clip)."""
_AFTER_PIECE = "picture_file, a screenshot your job saved)"


def build_show_card_tool(*, mirror_url: str, post: Callable[[str, dict], httpx.Response] | None = None,
                         home_file: Callable[[str], bytes | str] | None = None,
                         video_piece: Callable[[dict], tuple[bytes, str] | str] | None = None):
    """home_file: reads a picture from her home workspace (home_file_reader); None when there is no home machine.
    video_piece: makes a picture out of a video (tools/video.py video_for_card); None when she has no video service."""

    def _post(body: dict) -> httpx.Response:
        if post is not None:
            return post(mirror_url, body)
        # a card carrying a picture's bytes (up to 6 MB, 8 as text) gets longer to arrive than a few words
        heavy = any(isinstance(p, dict) and p.get("data") for p in (body.get("card") or {}).get("items") or [])
        return httpx.post(mirror_url, json=body, timeout=20.0 if heavy else 4.0)

    def _one(c: dict, notes: list[str]) -> dict | str:
        """A card from her arguments, bounded; or why it can't be one. NOTES: what she should know about its pictures."""
        if not isinstance(c, dict):
            return "a card must be an object"
        pieces = c.get("items") if isinstance(c.get("items"), list) else []
        # a piece his desktop doesn't know would be dropped there and the card go up emptier than she meant: say so
        # now, so she can redo it (12/02: her model once wrote a timeline as {"time", "text"} pieces)
        for n, it in enumerate(pieces[:CARD_PIECES], 1):
            if not isinstance(it, dict) or it.get("t") not in PIECES:
                return (f"piece {n} of \"{str(c.get('title') or 'a card')[:40]}\" isn't one I know: every piece needs \"t\", one of "
                        + ", ".join(PIECES) + " (for a timeline, write it as a page: {\"t\": \"web\", \"html\": ...})")
        # a picture from her home machine goes along as its bytes (his desktop can't reach her home machine)
        sent = []
        for it in pieces[:CARD_PIECES]:
            # part of a video, made into a picture that plays (#305 step 4, owner 12/24): the forge makes it, it goes as bytes
            if it.get("t") == "picture" and str(it.get("video") or "").strip():
                if video_piece is None:
                    return "a video on a card needs the machine that watches videos, and it isn't set up here"
                got = video_piece(it)
                if isinstance(got, str):
                    return got
                got, note = got
                notes += [note] if note else []
                import base64
                it = {"t": "picture", "data": base64.b64encode(got).decode("ascii"), "caption": str(it.get("caption") or "")[:120]}
            # a file wins over a url given with it: the picture she named from home is the one that goes (Codex 12/02)
            elif it.get("t") == "picture" and str(it.get("file") or "").strip():
                if home_file is None:
                    return "a picture from your home machine needs your home machine, and it isn't set up here"
                got = home_file(str(it["file"]))
                if isinstance(got, str):
                    return got
                import base64
                it = {"t": "picture", "data": base64.b64encode(got).decode("ascii"), "caption": str(it.get("caption") or "")[:120]}
            sent.append(it)
        pieces = sent
        stay = c.get("stay")
        if isinstance(stay, str) and stay.strip().isdigit():
            stay = int(stay.strip())
        card = {"id": (str(c.get("key") or "").strip()[:60] or f"aerys-{uuid.uuid4().hex[:10]}"),
                "size": c.get("size") if c.get("size") in SIZES else "small",
                "importance": c.get("importance") if c.get("importance") in IMPORTANCE else "normal",
                "place": c.get("place") if c.get("place") in PLACES else "auto",
                "stay": stay if (isinstance(stay, int) and not isinstance(stay, bool) and stay > 0) or stay in ("until_closed", "until_done") else None,
                "from": str(c.get("label") or "").strip()[:40], "title": str(c.get("title") or "").strip()[:80], "items": pieces}
        if not card["title"] and not card["items"]:
            return "a card needs a title or at least one piece"
        return card

    @tool
    def show_card(title: str = "", items: list[dict] | None = None, size: str = "small", importance: str = "normal",
                  label: str = "", key: str = "", place: str = "auto", stay: int | str | None = None,
                  spread: list[dict] | None = None) -> str:
        """Put cards on Chris's desktop. His bottom screen is your canvas, all of it: the left side under your
        window, the right side under Kael's, and the band under your hands. Cards rise out of your core. Use them
        whenever seeing it beats hearing it, as freely as you like (he'd rather see more than less: an "I want to
        show you" feel, never a duty), and make them rich: the weather as a spread (now,
        the live radar, the hours), today laid out, a picture of what you're talking about, a checklist he ticks.
        There's no limit on how many: each area holds what fits, and its oldest card folds to a small pill he can
        reopen when you need the room.
        Reach for the strongest form for what it is, not a plain list: a day is a timeline piece, a reading from
        the house is a live value, a trend is a chart, the weather is a spread with the live radar. For example,
        "show me the weather": spread = [{"title": "Now", "place": "left", "size": "medium", "items": [{"t": "big",
        "value": "74°", "label": "clear"}, {"t": "line", "text": "..."}]}, {"title": "Radar", "place": "right",
        "size": "large", "items": [{"t": "web", "url": "windy:radar"}]}, {"title": "Hour by hour", "place": "center",
        "size": "wide", "items": [{"t": "hours", "points": [...]}]}].
        When you look something up on a site (a price, a listing, an article), show him the page itself: a web
        piece with that page's https address, on a "page" card; he can click and scroll it. When a home job of
        yours that used the browser finishes, show him how it ended: its end picture (a picture piece with "file"). When you start music
        he asked for, a short card for it (stay 20) is enough.

        One card: title, items, size, importance, label, key, place, stay (below).
        Several that belong together (a spread): spread = [card, card, ...], each with the same fields; they rise
        together, the first one leading. Put each part where it reads best, e.g. the weather: the big "now" card
        left, the radar large on the right, the hour-by-hour strip wide in the center.

        title: the heading (short). label: a small word above it ("weather", "tonight").
        size: "pill" (one line), "small", "medium", "tall", "wide" (a strip across the band under your hands, for
        hours, timelines, charts), "large" (room for a live map or a big picture) or "page" (twice that: a web page
        he'll use, like a site you looked something up on, or a big picture).
        place: "left", "right", "center" (under your hands) or "auto".
        stay: how long it stays, by what it is: seconds (a quick answer: 30), "until_closed" (something he should
        deal with), or "until_done" (a checklist: it goes when every item is ticked). Left out: by importance.
        importance: "quiet", "normal" or "needs_you" (gold edge, stays until he closes it).
        key: a card with the same key replaces the one already up (update it instead of stacking).
        items: the pieces, top to bottom, at most 8 (more than that: a second card):
          {"t": "line", "text": "..."}                       a sentence or two
          {"t": "list", "items": ["...", "..."]}              up to 7
          {"t": "check", "items": [{"text": "...", "done": false}]}   he can tick them; each tick comes back to you
                                                             as: Checked off "..." on your card.
          {"t": "big", "value": "6 PM", "label": "counseling"}   one big value with a few words beside it
          {"t": "hours", "points": [{"h": "3p", "v": "72°", "p": 0.4}]}   up to 8; p = 0-1, a bar under the hour
          {"t": "button", "label": "Plan dinner"}            a tap comes back to you as: Tapped "Plan dinner" on
                                                             your card.
          {"t": "picture", "url": "https://...", "caption": "..."}   any picture on the web; his desktop fetches it.
                                                             Use it as you like; no need to say it isn't verified.
          {"t": "picture", "file": ".tmp/browse/....jpg", "caption": "..."}   a picture from your home machine (a
                                                             "page" card shows it big; he can click it open):
                                                             its path in your home workspace (a browser task's
                                                             picture_file, a screenshot your job saved)
          {"t": "web", "url": "windy:radar", "caption": "..."}   a LIVE page inside the card: "windy:radar" (also
                                                             windy:rain, windy:wind, windy:temp, windy:clouds,
                                                             windy:satellite) is Windy's map of home, playing; or
                                                             any https page. Best on a "large" card.
          {"t": "web", "html": "<style>..</style><div>..</div><script>..</script>"}   a page YOU write (up to
                                                             200 KB): a timeline, a gauge, a custom chart, anything
                                                             you can draw with HTML, CSS and JavaScript; it runs live
                                                             in the card. Your colours are there as CSS variables:
                                                             --ground --panel --raise --line --teal --gold --text
                                                             --mute. Size it to the card (wide: ~730 x 180). Every
                                                             word must be readable from his chair: text 12 px or
                                                             more, never clipped; when a name doesn't fit inside a
                                                             short block, label it beside or under it.
          {"t": "timeline", "events": [{"start": "9:00", "end": "9:30", "title": "Standup"}, {"start": "4:30 PM",
                   "end": "5:15 PM", "title": "Dentist", "gold": true}]}   a day drawn as a timeline, every name
                                                             readable (best on a "wide" card); gold marks what matters
          {"t": "value", "entity": "sensor.house_average_temp", "label": "house"}   a house value that keeps itself
                                                             current (any Home Assistant entity)
          {"t": "chart", "entity": "sensor.house_average_temp", "hours": 24, "label": "..."}   its recent history,
                                                             drawn (numbers only; up to 48 hours)
          {"t": "live", "entity": "camera.radar_weather_gov", "caption": "..."}   weather.gov's radar image
        What it answers is which cards are on his screen now, or waiting there for him (nobody in the office: they
        stay up until he's back). Never say one is up unless it says so, and never that he's seen a waiting one.
        """
        raw = list(spread) if isinstance(spread, list) and spread else [
            {"title": title, "items": items, "size": size, "importance": importance, "label": label, "key": key,
             "place": place, "stay": stay}]
        cards, notes = [], []
        for c in raw:
            one = _one(c, notes)
            if isinstance(one, str):
                return f"Not done: {one}; nothing went up."
            cards.append(one)
        if len(cards) > 1:
            group = f"aerys-{uuid.uuid4().hex[:8]}"
            for c in cards:
                c["group"] = group
        up, waiting, missed, left = [], False, [], []
        for asked, card in zip(raw, cards):
            name = '"' + _title(card["title"], card["items"]).replace('"', "'") + '"'     # quoted: titles have commas in them
            try:
                r = _post({"card": card})
            except Exception as e:
                log.info("show_card: the desktop didn't answer (%s)", type(e).__name__)
                if not up:
                    return UNREACHABLE
                missed.append(f"{name} (his desktop stopped answering)")
                continue
            try:
                ans = r.json()
            except (ValueError, json.JSONDecodeError):
                ans = {}
            if r.status_code == 200 and ans.get("shown") is True:
                up.append(name); waiting = waiting or ans.get("here") is False
                left += [f"{what} on {name}" for what in _left_off(asked)]
            elif r.status_code == 409:
                why = " ".join(str(ans.get("why") or "his desktop isn't showing cards right now").split())[:120]
                if not up:
                    return f"Not done: {why}, so nothing is on his screen."
                missed.append(f"{name} ({why})")
            elif r.status_code == 400:
                missed.append(f"{name} (his desktop couldn't read it: no piece it knows)")
            else:
                missed.append(f"{name} (his desktop didn't show it)")
        if not up:
            if len(cards) == 1:
                return ("Not done: his desktop couldn't read that card (no piece it knows); nothing went up."
                        if missed and "couldn't read" in missed[0] else NOT_SHOWN)
            return "Not done: none of those went up: " + "; ".join(missed) + "."
        log.info("show_card: %d card(s) up, %d not", len(up), len(missed))
        # 12/02 22:05: "Tomorrow, Thu Dec 3, Partly cloudy, 69 to 85°" read as ONE card to the honesty check, which then had her
        # tell him the schedule never went up. So: how many, each title quoted, one per item.
        count = f"{len(up)} card{'s' if len(up) != 1 else ''}"
        listed = "; ".join(up)
        head = (f"{WAITING} ({count}): {listed}. He isn't in the office right now; they stay up until he's back, so he "
                "hasn't seen them yet.") if waiting else f"{SHOWN} ({count}): {listed}."
        return (head + (f"\nNot shown ({len(missed)}): " + "; ".join(missed) + "." if missed else "")
                + ("\nLeft off, no room for it: " + "; ".join(left) + ". Put it on another card if he should see it."
                   if left else "") + ("\n" + " ".join(notes) if notes else ""))

    if video_piece is not None:
        assert show_card.description.count(_AFTER_PIECE) == 1
        show_card.description = show_card.description.replace(_AFTER_PIECE, _AFTER_PIECE + VIDEO_PIECE_DOC)
    return show_card
