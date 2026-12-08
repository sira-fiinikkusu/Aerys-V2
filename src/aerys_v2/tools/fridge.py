"""put_on_fridge: a photo someone sends her goes up on the hallway planner (#292).

Owner 12/07 20:43: "sending them to Aerys to upload them is neat, but also dropping them into the NAS ... would allow
bulk additions and allow for me to clean the folder out as needed" (the household contributes both ways).

The planner's photo spot shows the NAS folder "Fridge Photos", which Home Assistant mounts as media
(media-source://media_source/local/fridge_photos). She puts a photo there through Home Assistant's own media upload
(POST /api/media_source/local_source/upload with the house token she already has), so nothing new reaches her body.

The photo is one that was SENT to her: a Discord image attachment link from the message (fetched the way her eyes
fetch it, from Discord's CDN only), or, with no link, the Telegram photo in the message she is answering (the gateway
hands this turn's photos to the tool, never their URL). It goes up exactly as sent, as a photo dropped in the folder
does (the wall's browser turns it upright from its own EXIF); it must be a PNG, JPEG, GIF or WebP by its first bytes.
Its file name is the date and time plus the words given for it.

Open to the household as the rest of the house is (wired beside the dinners tool). Honest by construction: ON THE
FRIDGE only after Home Assistant accepted the file; anything else is NOT DONE with the reason. Never raises.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Callable
from zoneinfo import ZoneInfo

import httpx
from langchain_core.tools import tool

from aerys_v2.images import IMAGE_URL_RE, TURN_IMAGES, media_type_of

EXTENSION = {"image/jpeg": "jpg", "image/png": "png", "image/gif": "gif", "image/webp": "webp"}

log = logging.getLogger(__name__)

FETCH_TIMEOUT_S = 30.0
UPLOAD_TIMEOUT_S = 60.0
HOUSE = ZoneInfo("America/New_York")


def fetch_sent_photo(url: str) -> bytes | None:
    """The bytes of a photo sent on Discord (its CDN only), or None. No size cut: Discord's own attachment limit
    bounds it."""
    try:
        with httpx.Client(timeout=FETCH_TIMEOUT_S, follow_redirects=False) as client:
            r = client.get(url, headers={"User-Agent": "Mozilla/5.0 (aerys)"})
    except httpx.HTTPError as exc:
        log.warning("fridge: the photo could not be fetched (%s)", type(exc).__name__)
        return None
    if r.status_code != 200:
        log.warning("fridge: the photo fetch answered HTTP %s", r.status_code)
        return None
    return r.content


def file_name(words: str, now: datetime, ext: str = "jpg") -> str:
    """'2026-12-08 141503 beach day.jpg': the date and time (so two photos never share a name), then the words given
    (letters, digits, spaces, dashes)."""
    clean = re.sub(r"[^A-Za-z0-9 \-]+", "", words or "").strip()
    clean = re.sub(r"\s+", " ", clean)[:60].strip()
    return f"{now:%Y-%m-%d %H%M%S}" + (f" {clean}" if clean else "") + "." + ext


def build_fridge_tool(*, base_url: str, token: str, album: str, client: httpx.Client | None = None,
                      fetch: Callable[[str], bytes | None] = fetch_sent_photo, now_fn: Callable[[], datetime] | None = None):
    """Close over Home Assistant's address, the house token and the album; return put_on_fridge."""
    upload_url = f"{base_url.rstrip('/')}/api/media_source/local_source/upload"
    headers = {"Authorization": f"Bearer {token}"}
    http = client or httpx.Client(timeout=UPLOAD_TIMEOUT_S)
    now = now_fn or (lambda: datetime.now(HOUSE))

    @tool
    def put_on_fridge(url: str = "", name: str = "") -> str:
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
            if not IMAGE_URL_RE.fullmatch(link):
                return ("NOT DONE: that isn't a photo sent on Discord (a cdn.discordapp.com image attachment). Only "
                        "photos sent to you can go on the fridge; ask them to send it as an attachment.")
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
        name_on_disk = file_name(name, now(), EXTENSION[kind])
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
        return f"ON THE FRIDGE: '{name_on_disk}' is in the Fridge Photos folder; the wall shows it within about ten minutes."

    return put_on_fridge
