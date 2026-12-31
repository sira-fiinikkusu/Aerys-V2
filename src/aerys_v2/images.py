"""Let her SEE an image in her own chat turn.

Before (found 2026-09-28): an image in a Discord message went down the action path,
where a separate vision tool (analyze_image, OpenRouter) described it and she relayed
the transcript -- Selyra's words to her came back as "That image reads: ...". Now the
chat node inlines the image itself, so the model answering him is the one looking.

The stored message is unchanged: its text still carries the signed CDN URL, as it
always has. Only the prompt for THIS call changes, at the model boundary:
- the LAST human message: each Discord CDN image URL is fetched and becomes a base64
  image block after the text (the CLI on the plan accepts base64 but cannot fetch URLs:
  measured on 9/28), and the URL in the text becomes "[image attached]";
- earlier human messages: a CDN image URL becomes "[an image shared earlier]" (the
  signed URL has expired by then anyway, and old images stay out of the prompt).
A fetch that fails becomes a note that the image didn't load, so she can say so or call
analyze_image with an EMPTY url: the link never reaches her prompt, so the tool picks the
photo itself from the ones people sent on the thread (TURN_SENT_PHOTOS, newest first; #311).
"""
from __future__ import annotations

import base64
import logging
import re
import threading
import time
from urllib.parse import urlsplit
from contextvars import ContextVar
from typing import Callable

import httpx
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

log = logging.getLogger(__name__)

#: Discord's CDN only: the fetch is ours, so it never follows a URL of anyone's choosing.
#: Only the path's last extension counts. Keep the whole signed link even for scan.jpg.png (#311).
IMAGE_URL_RE = re.compile(
    r"https://(?:cdn\.discordapp\.com|media\.discordapp\.net)/attachments/[^\s?#]+\.(?:png|jpe?g|gif|webp)(?:[?#]\S*)?(?![?#]|\.?[\w%-])",
    re.IGNORECASE,
)
MAX_IMAGES = 100                     # the API's own number for one request; it was 4, and she said the fifth "didn't load"
MAX_BYTES = 7 * 1024 * 1024          # the API takes 10 MB in base64, about 7.5 MB as a file
MAX_TOTAL_BYTES = 21 * 1024 * 1024   # one request takes 32 MB with everything in it: 21 MB of files is 28 in base64
FETCH_TIMEOUT_S = 10.0
ATTACHED = "[image attached]"
EARLIER = "[an image shared earlier]"
#: A Discord CDN VIDEO (12/06: his Christmas-lights clip). Nothing she has can watch a video, but its bare
#: link read to her as "something to look at": on an action turn she ran analyze_image on it, the vision call
#: refused it, and she took that failure for "I never saw your lights" and took back what she HAD seen in the
#: photo beside it. At the model boundary the link becomes a plain note (the stored message keeps the URL).
#: Any Discord CDN attachment link, whole (to its first whitespace). Whether it is a video is decided by its PATH's
#: final extension only (Codex 12/06: "photo.mp4.jpg" or "photo.png?name=x.mp4" are images).
CDN_URL_RE = re.compile(r"https://(?:cdn\.discordapp\.com|media\.discordapp\.net)/attachments/\S+", re.IGNORECASE)
VIDEO_EXTENSIONS = (".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi")


def is_video_url(url: str) -> bool:
    """True when URL's path (not its query or fragment) ends in a video extension.
    A URL that can't be parsed raises ValueError: callers decide out loud (Codex 12/06: never a silent "not a video")."""
    return urlsplit(url.strip()).path.lower().endswith(VIDEO_EXTENSIONS)


def _video_or_keep(link: str, note: str, watch: bool = False) -> str:
    """The boundary's decision for one CDN link: a video becomes NOTE (with watch_video, the current turn's note
    carries the link); an image stays; a link that can't be parsed stays as it is and is logged (the image path then
    fetches or marks it, as for any link)."""
    try:
        if not is_video_url(link):
            return link
        if note == VIDEO_NOTE:
            return video_note(link, watch)
        if watch:                  # the forge keeps a watched clip, so an earlier one can be looked at again
            return f"[a video shared earlier (watch_video can look at it again), link: {link} ]"
        return note
    except ValueError as e:
        log.warning("images: a CDN link could not be parsed, left as it is (%s): %.120s", e, link)
        return link


VIDEO_NOTE = ("[a video was attached: you can't watch videos and no tool of yours can open one. An image attached "
              "beside it that loaded is in front of you as usual]")
VIDEO_EARLIER = "[a video shared earlier]"
def video_note(link: str, watch: bool) -> str:
    """#305: with watch_video on her side (WATCH), the current turn's video link stays IN the note, for the tool (Codex
    12/06: the URL must reach the video tool), and the note says how to watch it."""
    if watch:
        return f"[a video was attached: watch it yourself with watch_video, link: {link} ]"
    return VIDEO_NOTE
NOT_LOADED = "[an image was attached but didn't load]"
#: 12/24: together too big for one request. She hasn't seen this one, and her image tool can open it.
DIDNT_FIT = "[an image was attached that you have NOT seen: together they were too big for one look. analyze_image can open it]"
#: A Telegram photo in the stored text (2026-09-29). Never its URL: a Telegram file URL
#: carries the bot token. The gateway downloads the bytes and hands them to THIS turn
#: through TURN_IMAGES, so the chat node can inline them like a Discord image.
PHOTO_MARKER = "[a photo]"
#: ((media_type, bytes), ...) for the current turn only (telegram_gateway sets it).
TURN_IMAGES: ContextVar[tuple] = ContextVar("aerys_turn_images", default=())


def has_photo(text: str) -> bool:
    """A Telegram photo: the gateway always puts PHOTO_MARKER FIRST, so the same words
    typed mid-message are just words (Gemini review, 2026-09-29)."""
    return text.lstrip().startswith(PHOTO_MARKER)


def carries_image(text: str) -> bool:
    """Does TEXT carry an image she can see (a Discord CDN image link or a Telegram photo)?"""
    return bool(IMAGE_URL_RE.search(text)) or has_photo(text)


def without_image_refs(text: str) -> str:
    """TEXT with its image links and its leading photo marker taken out (what his words say)."""
    text = IMAGE_URL_RE.sub(" ", text)
    return text.lstrip()[len(PHOTO_MARKER):] if has_photo(text) else text


def with_turn_images(images, fn, *args, **kwargs):
    """Run FN with IMAGES as this turn's images (a transport's executor thread)."""
    token = TURN_IMAGES.set(tuple(images))
    try:
        return fn(*args, **kwargs)
    finally:
        TURN_IMAGES.reset(token)
#: #292 (Codex fridge r1 #2, r2): the Discord photo links PEOPLE sent, by thread, so a tool can tell a photo sent to her
#: from a CDN-shaped link that reached her any other way (a web page, a tool's answer, a note, a wake's seed). Recorded
#: only by service.ask, the one door a person's turn comes in by; each link is kept until its own signed expiry (its
#: "ex" parameter, Discord's), so nothing here is a count or a size of ours. A restart forgets them: "send it again".
_SENT_LOCK = threading.Lock()
_SENT: dict[str, dict[str, tuple[float, float]]] = {}      # thread -> link -> (its expiry, when it was sent), oldest first


def _expiry_of(link: str) -> float:
    """The link's own expiry (Discord signs ex=<hex epoch>); a link without one is kept a day."""
    try:
        q = dict(p.split("=", 1) for p in urlsplit(link).query.split("&") if "=" in p)
        return float(int(q["ex"], 16))
    except (KeyError, ValueError):
        return time.time() + 86400.0


def note_sent_photos(thread_id: str, text: str) -> None:
    """A person's turn on THREAD_ID said TEXT: keep the Discord photo links in it (a link sent again becomes the newest)."""
    note_and_pick(thread_id, text)


def turn_photos(thread_id: str, text: str) -> tuple[tuple[str, float, bool] | None, tuple[tuple[str, float], ...]]:
    """Record the Discord photo links in a person's TEXT on THREAD_ID and read back, in ONE hold of the lock (Codex r2
    of 4c06bb0: a turn that went on without its thread's lock (voice) can never record between another turn's record
    and its read): the newest photo as (link, when it was sent, whether it came with TEXT itself), or None, and every
    unexpired photo sent on the thread as (link, when), newest first (#311: her image tool looks back by order)."""
    links = IMAGE_URL_RE.findall(text or "")
    now = time.time()
    with _SENT_LOCK:
        for tid in [t for t, kept in _SENT.items() if not any(exp > now for exp, _ in kept.values())]:
            del _SENT[tid]
        if links:
            kept = _SENT.setdefault(thread_id, {})
            for link in links:
                kept.pop(link, None)
                kept[link] = (_expiry_of(link), now)
        alive = tuple((link, sent_at) for link, (exp, sent_at) in reversed(list(_SENT.get(thread_id, {}).items()))
                      if exp > now)
    newest = (alive[0][0], alive[0][1], alive[0][0] in links) if alive else None
    return newest, alive


def note_and_pick(thread_id: str, text: str) -> tuple[str, float, bool] | None:
    """The newest photo from turn_photos: (link, when it was sent, whether it came with TEXT itself), or None."""
    return turn_photos(thread_id, text)[0]


def was_sent(thread_id: str, link: str) -> bool:
    """Did a person send LINK on THREAD_ID (and has it not expired)?"""
    with _SENT_LOCK:
        got = _SENT.get(thread_id, {}).get(link)
    return got is not None and got[0] > time.time()


#: #292 Codex r1 (fce0ad8): the photo THIS turn may put up, fixed when the turn enters (inside its thread's lock), so a
#: message still waiting its turn can never swap in its own photo. Unset outside a person's turn: no photo.
TURN_SENT_PHOTO: ContextVar[tuple | None] = ContextVar("aerys_turn_sent_photo", default=None)   # note_and_pick's answer
#: #311 (his 12/09 11:25 "your pick"): every photo sent on the thread as this turn entered, (link, when), newest first.
#: Her image tool looks back by order from it; fixed at entry for the same reason as TURN_SENT_PHOTO.
TURN_SENT_PHOTOS: ContextVar[tuple] = ContextVar("aerys_turn_sent_photos", default=())


def latest_sent(thread_id: str) -> tuple[str, float] | None:
    """#292 (his 12/08 19:45): the newest Discord photo a person sent on THREAD_ID that hasn't expired, as (link, when it
    was sent), or None. Her prompt never shows her a photo's link (it reads "[image attached]"), so a tool that needs a
    sent photo takes it from here, never from her: the last one in a message that carried several is the newest."""
    now = time.time()
    with _SENT_LOCK:
        for link, (exp, sent_at) in reversed(list(_SENT.get(thread_id, {}).items())):
            if exp > now:
                return link, sent_at
    return None


UNSEEN = "[an image was attached, but this model can't see it]"

_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


def media_type_of(data: bytes) -> str | None:
    """The image type from its first bytes (never from the URL or a header)."""
    for magic, kind in _MAGIC:
        if data.startswith(magic):
            return kind
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def fetch_image(url: str) -> tuple[str, bytes] | None:
    """(media_type, bytes), or None when it isn't a loadable image within the limits."""
    try:
        with httpx.Client(timeout=FETCH_TIMEOUT_S, follow_redirects=False) as client:
            with client.stream("GET", url, headers={"User-Agent": "Mozilla/5.0 (aerys)"}) as response:
                if response.status_code != 200:
                    log.warning("image fetch: HTTP %s", response.status_code)
                    return None
                data = b""
                for chunk in response.iter_bytes():
                    data += chunk
                    if len(data) > MAX_BYTES:
                        log.warning("image fetch: over %d bytes, skipped", MAX_BYTES)
                        return None
    except httpx.HTTPError as exc:
        log.warning("image fetch failed: %s", type(exc).__name__)
        return None
    kind = media_type_of(data)
    if kind is None:
        log.warning("image fetch: not a png/jpeg/gif/webp")
        return None
    return kind, data


def _swap_marker(content, replacement: str):
    """CONTENT with its leading PHOTO_MARKER replaced (a string, or its first text block)."""
    def swap(text):
        return text.replace(PHOTO_MARKER, replacement, 1) if has_photo(text) else text
    if isinstance(content, str):
        return swap(content)
    first = next((i for i, b in enumerate(content) if isinstance(b, dict) and b.get("type") == "text"), None)
    return [{**b, "text": swap(b.get("text", ""))} if i == first else b for i, b in enumerate(content)]


def _texts(content) -> list[str]:
    if isinstance(content, str):
        return [content]
    return [block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"]


def _replace_videos(content, note: str, watch: bool = False):
    """CONTENT with every CDN video link in its text replaced by NOTE (the whole link, query and fragment too);
    image links and other blocks untouched."""
    def sub(text):
        return CDN_URL_RE.sub(lambda m: _video_or_keep(m.group(0), note, watch), text)
    if isinstance(content, str):
        return sub(content)
    return [
        {**block, "text": sub(block.get("text", ""))}
        if isinstance(block, dict) and block.get("type") == "text" else block
        for block in content
    ]


def _replace_urls(content, replacement: Callable[[re.Match], str]):
    """CONTENT with every CDN image URL in its text replaced; other blocks untouched."""
    if isinstance(content, str):
        return IMAGE_URL_RE.sub(replacement, content)
    return [
        {**block, "text": IMAGE_URL_RE.sub(replacement, block.get("text", ""))}
        if isinstance(block, dict) and block.get("type") == "text" else block
        for block in content
    ]


def inline_current_images(prompt: list[BaseMessage], *, fetch: Callable[[str], tuple[str, bytes] | None] = fetch_image,
                          watch: bool = False) -> list[BaseMessage]:
    """The prompt for this call, with the last human message's images inlined (see the
    module docstring). Returns the prompt unchanged when there is nothing to do."""
    from aerys_v2.history import is_his

    # HIS last message: the honesty gate's correction is a human message too, and it used to take his photo away (12/24).
    last = max((i for i, m in enumerate(prompt) if is_his(m)), default=None)
    if last is None:
        last = max((i for i, m in enumerate(prompt) if isinstance(m, HumanMessage)), default=None)
    if last is None:
        return prompt
    out = list(prompt)
    for i in range(last + 1):          # videos first: a plain note, never a link to "look at" (see VIDEO_NOTE)
        if isinstance(out[i], HumanMessage) and any(CDN_URL_RE.search(t) for t in _texts(out[i].content)):
            out[i] = out[i].model_copy(update={"content": _replace_videos(out[i].content, VIDEO_NOTE if i == last else VIDEO_EARLIER, watch)})
    for i in range(last):
        if isinstance(out[i], HumanMessage) and any(carries_image(t) for t in _texts(out[i].content)):
            content = _replace_urls(out[i].content, lambda _m: EARLIER)
            out[i] = out[i].model_copy(update={"content": _swap_marker(content, EARLIER)})
    urls = [m.group(0) for t in _texts(out[last].content) for m in IMAGE_URL_RE.finditer(t)][:MAX_IMAGES]
    photo = any(has_photo(t) for t in _texts(out[last].content)[:1])
    if not urls and not photo:
        return out
    images, loaded, too_big, room = [], set(), set(), MAX_TOTAL_BYTES
    if photo:
        # A Telegram photo: its bytes came with this turn (never a URL). Missing bytes
        # (a failed download) say so, like a Discord image that didn't load.
        sent = [(kind, data) for kind, data in TURN_IMAGES.get() if media_type_of(data) == kind][:MAX_IMAGES]
        for kind, data in sent:
            if len(data) > room:
                continue
            room -= len(data)
            images.append({"type": "image", "source": {"type": "base64", "media_type": kind,
                                                       "data": base64.b64encode(data).decode("ascii")}})
        unseen = len(sent) - len(images)
        said = (ATTACHED if sent else NOT_LOADED) + (
            f" [{unseen} more came with it that you have NOT seen: together too big for one look]" if unseen else "")
        out[last] = out[last].model_copy(update={"content": _swap_marker(out[last].content, said)})
        urls = urls[:max(0, MAX_IMAGES - len(images))]
    if len(urls) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=6) as side_by_side:
            fetched = list(side_by_side.map(fetch, urls))
    else:
        fetched = [fetch(url) for url in urls]
    for url, got in zip(urls, fetched):
        if got is None:
            continue
        kind, data = got
        if len(data) > room:
            too_big.add(url)
            continue
        room -= len(data)
        images.append({"type": "image", "source": {"type": "base64", "media_type": kind,
                                                   "data": base64.b64encode(data).decode("ascii")}})
        loaded.add(url)
    content = _replace_urls(out[last].content, lambda m: (
        ATTACHED if m.group(0) in loaded else DIDNT_FIT if m.group(0) in too_big else NOT_LOADED))
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
    out[last] = out[last].model_copy(update={"content": [*blocks, *images]})
    return out


#: Lines in a tool result that speak of having looked at its pictures (watch_video's last line): taken out when the
#: pictures are, so a text-only model is never told it saw them.
_UNLOOKED = re.compile(r"[^\n]*\bThe pictures below are what you looked at\.[^\n]*")


def without_images(messages: list[BaseMessage]) -> list[BaseMessage]:
    """MESSAGES with the inlined image blocks taken out and their "[image attached]"
    marker saying the image can't be seen: for the local lifeboat (a text model that
    errors on an image), so a failed image turn still gets an honest answer instead
    of the error apology."""
    out = []
    for m in messages:
        if isinstance(m, ToolMessage) and isinstance(m.content, list) and any(
                isinstance(b, dict) and b.get("type") == "image" for b in m.content):
            # #305: a tool's pictures (watch_video's frames) are dropped the same way, and the text says so
            n = sum(isinstance(b, dict) and b.get("type") == "image" for b in m.content)
            kept = [{**b, "text": _UNLOOKED.sub("", b.get("text", ""))} if isinstance(b, dict) and b.get("type") == "text" else b
                    for b in m.content if not (isinstance(b, dict) and b.get("type") == "image")]
            # first, so it is read before the text that speaks of the pictures (Codex 12/06)
            kept.insert(0, {"type": "text", "text": f"[{n} pictures came with this result, but this model can't see them: "
                                                     "you have NOT seen them. Only the times and words below are real.]"})
            m = m.model_copy(update={"content": kept})
        elif isinstance(m, HumanMessage) and isinstance(m.content, list) and any(
                isinstance(b, dict) and b.get("type") == "image" for b in m.content):
            kept = [{**b, "text": b.get("text", "").replace(ATTACHED, UNSEEN)}
                    if isinstance(b, dict) and b.get("type") == "text" else b
                    for b in m.content if not (isinstance(b, dict) and b.get("type") == "image")]
            m = m.model_copy(update={"content": kept})
        out.append(m)
    return out
