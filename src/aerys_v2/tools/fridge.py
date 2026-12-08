"""put_on_fridge: a photo someone sends her goes up on the hallway planner (#292).

Owner 12/07 20:43: "sending them to Aerys to upload them is neat, but also dropping them into the NAS ... would allow
bulk additions and allow for me to clean the folder out as needed" (the household contributes both ways).

The planner's photo spot shows the NAS folder "Fridge Photos", which Home Assistant mounts as media
(media-source://media_source/local/fridge_photos). She puts a photo there through Home Assistant's own media upload
(POST /api/media_source/local_source/upload with the house token she already has), so nothing new reaches her body.

The photo is one that was SENT to her: a Discord image link that appears in a person's message in this conversation
(Codex fridge r1 #2: a CDN-shaped link from anywhere else, a web page or a tool's answer, is never fetched), fetched
from Discord's CDN only, the way her eyes fetch; or, with no link, the Telegram photo in the message she is answering
(the gateway hands this turn's photos to the tool, never their URL). It goes up exactly as sent, as a photo dropped in the folder
does (the wall's browser turns it upright from its own EXIF); it must be a PNG, JPEG, GIF or WebP by its first bytes.
Its file name is the date and time, the words given for it, and the photo's own short fingerprint (Codex fridge r1 #1:
two different photos never share a name, so one never replaces another; the same photo twice lands on the same name).

Open to the household as the rest of the house is (wired beside the dinners tool). Honest by construction: ON THE
FRIDGE only after Home Assistant accepted the file; anything else is NOT DONE with the reason. Never raises.
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime
from typing import Callable
from zoneinfo import ZoneInfo

import httpx
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from aerys_v2.images import IMAGE_URL_RE, TURN_IMAGES, media_type_of

EXTENSION = {"image/jpeg": "jpg", "image/png": "png", "image/gif": "gif", "image/webp": "webp"}

log = logging.getLogger(__name__)

FETCH_TIMEOUT_S = 30.0
UPLOAD_TIMEOUT_S = 60.0
HOUSE = ZoneInfo("America/New_York")
NAME_MAX = 255                   # the file system's own limit on one file name, in bytes


def fetch_sent_photo(url: str) -> bytes | None:
    """The bytes of a photo sent on Discord (its CDN only), or None. No size cut: Discord's own attachment limit
    bounds it."""
    try:
        with httpx.Client(timeout=FETCH_TIMEOUT_S, follow_redirects=False) as client:
            r = client.get(url, headers={"User-Agent": "Mozilla/5.0 (aerys)"})
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        log.warning("fridge: the photo could not be fetched (%s)", type(exc).__name__)
        return None
    if r.status_code != 200:
        log.warning("fridge: the photo fetch answered HTTP %s", r.status_code)
        return None
    return r.content


def sent_links(state) -> set[str]:
    """Every Discord image link in a PERSON's message in this conversation: what was sent to her. Tool answers, web
    pages and her own words never count."""
    links = set()
    for m in (state or {}).get("messages", []) or []:
        if getattr(m, "type", None) != "human":
            continue
        content = m.content
        parts = [content] if isinstance(content, str) else [
            c if isinstance(c, str) else c.get("text", "") for c in content or [] if isinstance(c, (str, dict))]
        for text in parts:
            links.update(IMAGE_URL_RE.findall(text or ""))
    return links


def file_name(words: str, now: datetime, ext: str, digest: str) -> tuple[str, bool]:
    """('2026-12-08 141503 beach day 3f9a1c2e.jpg', shortened): the date and time, the words given (letters, digits,
    spaces, dashes), the photo's fingerprint. Only when the whole would pass the file system's own NAME_MAX are the words
    shortened, at a word, and SHORTENED says so (Codex fridge r1 #4: never cut silently)."""
    clean = re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9 \-]+", "", words or "")).strip()
    head, tail = f"{now:%Y-%m-%d %H%M%S}", f" {digest}.{ext}"
    room = NAME_MAX - len((head + " " + tail).encode())
    shortened = len(clean.encode()) > room
    if shortened:
        clean = clean[:room].rsplit(" ", 1)[0].strip() or clean[:room].strip()
    return head + (f" {clean}" if clean else "") + tail, shortened


def build_fridge_tool(*, base_url: str, token: str, album: str, client: httpx.Client | None = None,
                      fetch: Callable[[str], bytes | None] = fetch_sent_photo, now_fn: Callable[[], datetime] | None = None):
    """Close over Home Assistant's address, the house token and the album; return put_on_fridge."""
    upload_url = f"{base_url.rstrip('/')}/api/media_source/local_source/upload"
    headers = {"Authorization": f"Bearer {token}"}
    http = client or httpx.Client(timeout=UPLOAD_TIMEOUT_S)
    now = now_fn or (lambda: datetime.now(HOUSE))

    @tool
    def put_on_fridge(runtime: ToolRuntime, url: str = "", name: str = "") -> str:
        """Put a photo someone sent you on the hallway planner's photo spot (the "fridge"): it joins the pictures the
        wall shows, one every few minutes. Use it when the sender asks you to put a photo on the fridge, the wall or
        the planner.

        url: the Discord image link from their message EXACTLY as it appeared (every query parameter kept). Leave it
        empty for a photo sent on Telegram: the photo in the message you are answering is used.
        name: a few words for the photo (they become its file name), e.g. "beach day". Optional.

        Returns ON THE FRIDGE with the file's name, or NOT DONE with the reason. Say what it says; never say a photo
        is on the fridge unless it says ON THE FRIDGE.
        """
        link = (url or "").strip()
        if link:
            try:
                httpx.URL(link)
            except httpx.InvalidURL as exc:                          # Codex fridge r1 #3: said, never raised
                log.warning("fridge: a link that can't be read as a URL (%s)", type(exc).__name__)
                return "NOT DONE: that link can't be read as a URL. Ask them to send the photo again."
            if not IMAGE_URL_RE.fullmatch(link):
                return ("NOT DONE: that isn't a photo sent on Discord (a cdn.discordapp.com image attachment). Only "
                        "photos sent to you can go on the fridge; ask them to send it as an attachment.")
            if link not in sent_links(getattr(runtime, "state", None)):
                return ("NOT DONE: that photo link isn't in anyone's message to you in this conversation. Only a photo "
                        "someone sent you goes on the fridge: pass its link exactly as it appears in their message.")
            data = fetch(link)
            if data is None:
                return "NOT DONE: the photo didn't load from Discord (the link may have expired). Ask them to send it again."
        else:
            sent = [d for kind, d in TURN_IMAGES.get() if media_type_of(d) == kind]
            if not sent:
                return ("NOT DONE: there's no photo in the message you're answering. On Discord, pass its image link; "
                        "on Telegram, the photo has to be in this message.")
            data = sent[0]
        kind = media_type_of(data)
        if kind is None:
            return "NOT DONE: that file isn't a photo the wall can show (a JPEG, PNG, GIF or WebP)."
        name_on_disk, shortened = file_name(name, now(), EXTENSION[kind], hashlib.sha256(data).hexdigest()[:8])
        try:
            r = http.post(upload_url, headers=headers, data={"media_content_id": album},
                          files={"file": (name_on_disk, data, kind)})
        except httpx.HTTPError as exc:
            log.warning("fridge: the upload did not reach Home Assistant (%s)", type(exc).__name__)
            return "NOT DONE: Home Assistant couldn't be reached to store it. Try again in a bit."
        if r.status_code != 200:
            said = (r.text or "").strip()[:200]
            log.warning("fridge: Home Assistant refused the upload: HTTP %s %s", r.status_code, said)
            return f"NOT DONE: Home Assistant refused it (HTTP {r.status_code}{': ' + said if said else ''})."
        log.info("fridge: a photo went up (%d bytes, %s)", len(data), kind)
        note = " (the words were shortened to fit a file name)" if shortened else ""
        return (f"ON THE FRIDGE: '{name_on_disk}' is in the Fridge Photos folder{note}; the wall shows it within about "
                "ten minutes.")

    return put_on_fridge
