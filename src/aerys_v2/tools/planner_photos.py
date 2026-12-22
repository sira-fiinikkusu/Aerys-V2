"""put_on_planner: a photo someone sends her goes up on the hallway planner (#292; named put_on_fridge until his 12/08
18:42 "the planner is in the hallway, not the fridge": "the fridge" is the e-ink sticky note's surface, sticky_note).

Owner 12/07 20:43: "sending them to Aerys to upload them is neat, but also dropping them into the NAS ... would allow
bulk additions and allow for me to clean the folder out as needed" (the household contributes both ways).

The planner's photo spot shows the NAS folder "Hallway Photos", which Home Assistant mounts as media
(media-source://media_source/local/hallway_photos). She puts a photo there through Home Assistant's own media upload
(POST /api/media_source/local_source/upload with the house token she already has), so nothing new reaches her body.

The photo is one that was SENT to her, and the tool picks it, never her (his 12/08 19:45, after she twice could not
pass a link: her prompt shows a Discord photo as "[image attached]", never its link, so a link parameter could only be
invented). It is the photo in the message she is answering when there is one (a Telegram photo, whose bytes the gateway
hands this turn's tools), otherwise the newest Discord photo a person sent on this thread, in this message or an
earlier one, as it stood when this turn entered (images.TURN_SENT_PHOTO; recorded where a person's turn comes in, images.note_sent_photos; Codex fridge r1 #2: a CDN-shaped link
that reached her any other way, a web page, a tool's answer, a note, a wake's seed, is never recorded, so never
fetched), fetched from Discord's CDN only, the way her eyes fetch. It goes up exactly as sent, as a photo dropped in the folder
does (the wall's browser turns it upright from its own EXIF); it must be a PNG, JPEG, GIF or WebP by its first bytes.
Its file name is the date and time, the words given for it, and the photo's own short fingerprint (Codex fridge r1 #1:
two different photos never share a name, so one never replaces another; the same photo twice lands on the same name).

Open to the household as the rest of the house is (wired beside the dinners tool). Honest by construction: ON THE
PLANNER only after Home Assistant accepted the file; anything else is NOT DONE with the reason. Never raises.
"""
from __future__ import annotations

import hashlib
import logging
import re
import time
from datetime import datetime
from typing import Callable
from zoneinfo import ZoneInfo

import httpx
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from aerys_v2.images import IMAGE_URL_RE, TURN_IMAGES, TURN_SENT_PHOTO, media_type_of

EXTENSION = {"image/jpeg": "jpg", "image/png": "png", "image/gif": "gif", "image/webp": "webp"}

log = logging.getLogger(__name__)

FETCH_TIMEOUT_S = 30.0
UPLOAD_TIMEOUT_S = 60.0
HOUSE = ZoneInfo("America/New_York")
NAME_MAX = 255                   # the file system's own limit on one file name, in bytes
# Chris 12/08 20:30 ("maybe a recency limit? like the last 5-10 minutes?"): a photo from an earlier message goes up only
# if it was sent in the last ten minutes, so a forgotten attachment never puts an older (or private) photo on the
# shared hallway wall. His limit; one number to change.
RECENT_S = 10 * 60


def fetch_sent_photo(url: str) -> bytes | None:
    """The bytes of a photo sent on Discord (its CDN only), or None. No size cut: Discord's own attachment limit
    bounds it."""
    try:
        with httpx.Client(timeout=FETCH_TIMEOUT_S, follow_redirects=False) as client:
            r = client.get(url, headers={"User-Agent": "Mozilla/5.0 (aerys)"})
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        log.warning("planner photos: the photo could not be fetched (%s)", type(exc).__name__)
        return None
    if r.status_code != 200:
        log.warning("planner photos: the photo fetch answered HTTP %s", r.status_code)
        return None
    return r.content


def file_name(words: str, now: datetime, ext: str, digest: str) -> tuple[str, bool, bool]:
    """('2026-12-08 141503 Café Montréal 3f9a1c2e.jpg', shortened, altered): the date and time, the words given (every
    letter and digit in any script, spaces, dashes), the photo's fingerprint. Characters a file name shouldn't hold
    (slashes, quotes, punctuation) are left out and ALTERED says so; only when the whole would pass the file system's
    own NAME_MAX, counted in UTF-8 bytes, are the words shortened, at a character and a word, and SHORTENED says so
    (Codex fridge r1 #4, r2b #1: never changed silently)."""
    said = re.sub(r"\s+", " ", words or "").strip()
    clean = re.sub(r"\s+", " ", "".join(ch for ch in said if ch.isalnum() or ch in " -")).strip()
    altered = clean != said
    head, tail = f"{now:%Y-%m-%d %H%M%S}", f" {digest}.{ext}"
    room = NAME_MAX - len((head + " " + tail).encode())
    shortened = len(clean.encode()) > room
    if shortened:
        cut = clean.encode()[:room].decode("utf-8", "ignore")             # never half a character
        clean = cut.rsplit(" ", 1)[0].strip() or cut.strip()
    return head + (f" {clean}" if clean else "") + tail, shortened, altered


def build_planner_photo_tool(*, base_url: str, token: str, album: str, client: httpx.Client | None = None,
                      fetch: Callable[[str], bytes | None] = fetch_sent_photo, now_fn: Callable[[], datetime] | None = None):
    """Close over Home Assistant's address, the house token and the album; return put_on_planner."""
    upload_url = f"{base_url.rstrip('/')}/api/media_source/local_source/upload"
    headers = {"Authorization": f"Bearer {token}"}
    http = client or httpx.Client(timeout=UPLOAD_TIMEOUT_S)
    now = now_fn or (lambda: datetime.now(HOUSE))

    @tool
    def put_on_planner(runtime: ToolRuntime, name: str = "") -> str:
        """Put a photo someone sent you on the hallway planner's photo spot: it joins the pictures the planner shows,
        one every few minutes. Use it when the sender asks you to put a photo on the planner, in the hallway, or on the
        wall, whether the photo came with this message or an earlier one. (Not "the fridge": that is the e-ink sticky
        note, sticky_note, which shows words, not photos.)

        The photo is picked for you: the one in the message you are answering, otherwise the newest photo someone sent
        you in this conversation in the last ten minutes. The answer says when that photo was sent, so you can tell them
        which one went up.

        name: a few words for the photo (they become its file name), e.g. "beach day". Optional.

        Returns ON THE PLANNER with the file's name, or NOT DONE with the reason. Say what it says; never say a photo
        is on the planner unless it says ON THE PLANNER.
        """
        sent = [d for kind, d in TURN_IMAGES.get() if media_type_of(d) == kind]
        if sent:
            data, which = sent[0], "the photo in this message"
        else:
            got = TURN_SENT_PHOTO.get()                              # fixed when this turn entered (Codex r1 of fce0ad8)
            if got is None:
                return ("NOT DONE: no one has sent you a photo in this conversation that can still be loaded (a "
                        "photo's link lasts about a day, and a restart of mine forgets them). Ask them to send it again.")
            link, sent_at, in_this_message = got
            if not in_this_message and time.time() - sent_at > RECENT_S:     # Codex r4: this message's photo never ages
                when = datetime.fromtimestamp(sent_at, HOUSE).strftime("%-I:%M %p")
                return (f"NOT DONE: the newest photo sent to you here is from {when}, more than ten minutes ago, so it "
                        "isn't put up on its own. Ask them to send the photo they mean again.")
            if not IMAGE_URL_RE.fullmatch(link):                     # only ever a Discord CDN photo (Codex fridge r1 #2)
                return "NOT DONE: the newest photo sent here isn't one I can load from Discord. Ask them to send it again."
            data = fetch(link)
            if data is None:
                return "NOT DONE: the photo didn't load from Discord (the link may have expired). Ask them to send it again."
            which = ("the newest photo sent to you here, at "
                     + datetime.fromtimestamp(sent_at, HOUSE).strftime("%-I:%M %p on %b %-d"))
        kind = media_type_of(data)
        if kind is None:
            return "NOT DONE: that file isn't a photo the wall can show (a JPEG, PNG, GIF or WebP)."
        name_on_disk, shortened, altered = file_name(name, now(), EXTENSION[kind], hashlib.sha256(data).hexdigest()[:8])
        try:
            r = http.post(upload_url, headers=headers, data={"media_content_id": album},
                          files={"file": (name_on_disk, data, kind)})
        except httpx.HTTPError as exc:
            log.warning("planner photos: the upload did not reach Home Assistant (%s)", type(exc).__name__)
            return "NOT DONE: Home Assistant couldn't be reached to store it. Try again in a bit."
        if r.status_code != 200:
            said = (r.text or "").strip()[:200]
            log.warning("planner photos: Home Assistant refused the upload: HTTP %s %s", r.status_code, said)
            return f"NOT DONE: Home Assistant refused it (HTTP {r.status_code}{': ' + said if said else ''})."
        log.info("planner photos: a photo went up (%d bytes, %s)", len(data), kind)
        notes = (["some characters a file name can't hold were left out"] if altered else []) + (
            ["the words were shortened to fit a file name"] if shortened else [])
        note = f" ({'; '.join(notes)})" if notes else ""
        return (f"ON THE PLANNER: {which}, as '{name_on_disk}', is in the Hallway Photos folder{note}; the hallway planner shows it "
                "within about ten minutes.")

    return put_on_planner
