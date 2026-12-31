"""media — the MEDIA TOOLS: vision, document reading, YouTube summaries.

n8n mapping: this file replaces the whole 06-05 media stack — the `Tool: Image`
httpRequestTool node (vision via OpenRouter) plus the three extractor
sub-workflows: YouTube (HE7zmxKeWoxjvM9L), PDF (yuHzxHqqWz93xwYj) and DOCX
(tJwLt494G1VugToU). The pure logic already lives in channels/media_detect.py and
channels/vision_ladder.py; this module is the LIVE half — the builders close
over config and an injectable httpx.Client (the home_control seam philosophy)
and return LangChain tools the action/chat graphs can bind.

Contracts every tool here obeys (same as tools/home_control.py):

1. READ-ONLY — nothing in this file changes any external state. No outbox
   needed: there is no write to audit.
2. HONEST FAILURE — every error path returns a plain string the model must
   relay. NEVER raise out of a tool: an exception inside a ToolNode kills the
   whole turn (the V1 failed-webhook-kills-execution outage mode).
3. URL SANCTITY — signed Discord CDN URLs (`?ex=&is=&hm=`) pass through
   VERBATIM to the vision API and to fetches. Never `split('?')[0]`, never
   download-and-re-encode for vision (the proven V1 pattern is handing the
   signed URL straight to the API; the n8n sandbox couldn't even read binary).
4. THE FILE SAYS WHAT IT IS — read_document opens the file and goes by its
   content type and first bytes (12/24: going by the name refused notes.md, a
   .csv and any link without an extension). Only a picture's or a video's own
   extension is turned away before the fetch.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import Callable

import httpx
from datetime import datetime
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo
from typing import Annotated

from pydantic import BeforeValidator
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from aerys_v2.channels.media_detect import IMAGE_EXT_RE, filename_from_url, find_youtube_id
from aerys_v2.images import is_video_url
from aerys_v2.channels.vision_ladder import (
    VISION_MODEL,
    build_auth_headers,
    build_vision_body,
    detect_media_kind,
    explain_image_fetch_failure,
    explain_vision_http_error,
    image_fetch_status,
    extract_description,
    looks_like_signed_discord_url,
)

log = logging.getLogger(__name__)

# Default OpenAI-compatible host. The live wiring passes Settings values instead:
# embeddings_api_key + embeddings_base_url — the SAME OpenRouter key/base the
# memory embedder uses (one credential, two OpenAI-compatible endpoints), exactly
# like n8n credential gvgPllzFhLSds5Qv served both jobs.
OPENROUTER_BASE = "https://openrouter.ai/api/v1"

#: The largest document she opens: it is held in memory while it is read (Chris 12/23 13:48, "yeah that works for me").
DOC_MAX_BYTES = 100_000_000

# Document text cap — a tool message rides inside the model's context window, so
# a 300-page PDF must not blow the turn. Truncation says so honestly (contract 2).
DOC_MAX_CHARS = 8_000

# How much of a transcript the summarising model gets at once: about two hours of English speech, and within its
# context even where a character is a token. A longer one is summarised in parts, then the parts together (12/24:
# it was cut at 12,000 characters, about 13 minutes, and the summary read as the whole video).
TRANSCRIPT_PART_CHARS = 120_000

# Summaries run on the same model as vision (one constant, no ladder — the
# vision_ladder module docstring explains why tier fallback lives in the router,
# never here). Undated slug: OpenRouter rejects the dated ID format.
SUMMARY_MODEL = VISION_MODEL
SUMMARY_MAX_TOKENS = 4096

#: youtube-transcript-api's own errors that are about the video, not about reaching YouTube (by name: the library is
#: imported only when it is used).
NO_CAPTIONS = frozenset({"TranscriptsDisabled", "NoTranscriptFound", "VideoUnavailable", "VideoUnplayable",
                         "AgeRestricted", "InvalidVideoId"})

# The transcript seam: video_id -> plain transcript text. Injectable like the
# httpx.Client — tests pass a lambda, prod uses _default_transcript_fetcher
# (youtube-transcript-api: caption download only, no yt-dlp, no video bytes).
TranscriptFetcher = Callable[[str], str]


def _default_transcript_fetcher(video_id: str) -> str:
    """Fetch the caption transcript via youtube-transcript-api (no downloads).

    n8n mapping: the YouTube extractor sub-workflow's transcript HTTP call. The
    import is deferred so tests (which always inject a fake) never need the
    package's network-touching machinery loaded.
    """
    from youtube_transcript_api import YouTubeTranscriptApi

    found = list(YouTubeTranscriptApi().list(video_id))      # hand-made captions first, then YouTube's own
    if not found:
        raise ValueError("the video has no captions")
    # English if there is any (en, en-US...), else the language spoken (YouTube's own captions are in it), else the
    # first there is (12/24: fetch() asks for "en" alone).
    spoken = next((t.language_code for t in found if t.is_generated), "")
    best = next((t for t in found if t.language_code.split("-")[0] == "en"),
                next((t for t in found if t.language_code == spoken), found[0]))
    return " ".join(snippet.text for snippet in best.fetch())


# ---------------------------------------------------------------------------
# analyze_image — the Tool: Image node, live.
# ---------------------------------------------------------------------------


def _not_true_or_false(v):
    """#311 Codex r1: photos_back is a count. A number given as text ("1") or as 1.0 means that count and is kept;
    true/false would quietly become 1/0 (a photo she didn't mean), so it is refused with a reason she can read."""
    if isinstance(v, bool):
        raise ValueError("photos_back is a count (0 = the newest photo, 1 = the one before it), not true/false")
    return v


PhotosBack = Annotated[int, BeforeValidator(_not_true_or_false)]


def build_analyze_image_tool(
    *,
    api_key: str,
    base_url: str = OPENROUTER_BASE,
    client: httpx.Client | None = None,
    watch_video: bool = False,
):
    """Close over the OpenRouter config and return the vision tool.

    Everything injectable, same seam as build_home_control_tool: tests pass an
    httpx.Client on a MockTransport; the factory passes Settings values. The
    tool NEVER reads Settings — construction knows config, behavior doesn't.
    """
    chat_url = f"{base_url.rstrip('/')}/chat/completions"
    headers = build_auth_headers(api_key)  # raises at CONSTRUCTION on a blank key
    http = client or httpx.Client(timeout=60.0)

    @tool
    def analyze_image(url: str = "", question: str = "", photos_back: PhotosBack = 0) -> str:
        """Look closely at an image.

        The images in his current message are already attached to your turn: you can see
        them yourself, without this tool (since 2026-09-28). Use this for a second, closer
        reading, for a photo sent in an earlier message, or for a web image.

        A photo someone SENT you shows in your conversation as "[image attached]" or
        "[an image shared earlier]", never as a link. For those, leave url EMPTY: the tool
        picks the photo itself. photos_back=0 is the newest photo sent to you in this
        conversation (this message's, if it had one), 1 the one before it, and so on.
        url is only for a web image whose link you can actually read in the conversation;
        copy it EXACTLY, every query parameter kept.

        If this tool fails, say what failed; never say you can't see an image that is
        attached to your turn. Describe what you see in it.

        question: what to find out about the image; empty means "describe it".

        Returns: which photo it looked at (for one sent to you), then a description and analysis.
        """
        target = url.strip() if isinstance(url, str) else ""
        which = ""
        if not target:
            # #311 (his 12/09 11:25 "your pick"): her prompt never shows a sent photo's link, so the tool picks it
            # from the photos people sent on this thread, fixed when this turn entered (images.TURN_SENT_PHOTOS).
            from aerys_v2.images import TURN_SENT_PHOTOS
            sent = TURN_SENT_PHOTOS.get()
            if not sent:
                return ("No photo has been sent to you in this conversation that can still be loaded, so there is "
                        "nothing to look at (a photo's link lasts about a day, and a restart of mine forgets them). "
                        "Ask them to send it again.")
            k = photos_back if isinstance(photos_back, int) and not isinstance(photos_back, bool) else -1   # direct calls
            if not 0 <= k < len(sent):
                return (f"There {'is only 1 photo' if len(sent) == 1 else f'are {len(sent)} photos'} sent here that "
                        f"I can still load: photos_back can be 0 (the newest)"
                        + (f" to {len(sent) - 1}." if len(sent) > 1 else "."))
            target, sent_at = sent[k]
            when = datetime.fromtimestamp(sent_at, ZoneInfo("America/New_York")).strftime("%-I:%M %p on %b %-d")
            which = (f"(The photo sent at {when}, "
                     + ("the newest sent here" if k == 0 else f"{k} before the newest") + ".) ")
        try:
            video = is_video_url(target)
        except ValueError as e:
            # Codex 12/06: a link that can't be parsed is said so, never sent on as if it were an image
            return f"That link can't be read as a URL ({e}), so there is nothing to look at. Ask him to send it again."
        if video:
            # 12/06: a vision call on his video clip came back 400, and she read that as "I never saw your
            # lights", taking back what she HAD seen in the photo beside it. Say what it is instead.
            if watch_video:      # #305: she can watch it herself
                return ("That link is a video, not an image: watch it with watch_video (same link). This says nothing "
                        "about images that loaded with his message: what you saw in those stands.")
            return ("That link is a video, not an image: you can't watch videos and no tool of yours can. "
                    "This says nothing about images that loaded with his message: what you saw in those stands. "
                    "Tell him you can't watch the video, and answer about what you can actually see.")

        # build_vision_body passes the URL through VERBATIM (contract 3) and
        # promotes an empty question to the default describe prompt.
        body = build_vision_body(target, question)
        try:
            r = http.post(chat_url, headers=headers, json=body)
        except httpx.HTTPError as e:
            return f"The vision service is unreachable right now ({e})."
        if r.status_code >= 400:
            # 403/404 on a signed CDN URL gets the expired-signature explanation
            # instead of a bare status the model would just retry into.
            # The provider fetches the image itself: when THAT fetch failed, its 400 hides the
            # real reason inside the message. Say that reason (her gap #195).
            try:
                fetch_status = image_fetch_status(r.json())
            except ValueError:
                fetch_status = None
            if fetch_status is not None:
                return explain_image_fetch_failure(fetch_status, target)
            return explain_vision_http_error(r.status_code, target)
        try:
            return which + extract_description(r.json())
        except ValueError as e:
            # extract_description fails LOUDLY on malformed payloads — but a
            # tool must relay, not raise (contract 2).
            return f"The vision call came back malformed: {e}"

    return analyze_image


# ---------------------------------------------------------------------------
# read_document — the PDF / DOCX / TXT extractor sub-workflows, live.
# ---------------------------------------------------------------------------


def _pdf_text(data: bytes) -> str:
    """Extract text from PDF bytes — the PDF extractor sub-workflow's job."""
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _docx_text(data: bytes) -> str:
    """Extract text from DOCX bytes.

    n8n mapping: the @mazix converter community node, whose output hid at
    `$json.files[0].text` (CLAUDE.md quirk). python-docx replaces it: paragraphs
    and tables in the order they stand (12/24: tables were left out), a table's
    row as one line, its cells between bars.
    """
    from docx import Document
    from docx.table import Table

    def lines(container):
        for block in container.iter_inner_content():
            if not isinstance(block, Table):
                yield block.text
                continue
            for row in block.rows:
                cells, last = [], None
                for cell in row.cells:
                    if cell._tc is not last:            # a merged cell is listed once for each column it spans
                        cells.append(" ".join(" ".join(lines(cell)).split()))
                    last = cell._tc
                yield " | ".join(cells)

    return "\n".join(lines(Document(BytesIO(data))))


def _file_kind(url: str, content_type: str, data: bytes) -> str:
    """What the fetched file is: pdf, docx, image, html, text, or other. Its first bytes decide, then its name or
    content type (detect_media_kind), then whether it reads as text."""
    head, mime = data[:1024], content_type.split(";")[0].strip().lower()
    if b"%PDF-" in head:
        return "pdf"
    if head.startswith((b"\x89PNG", b"\xff\xd8\xff", b"GIF8")) or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"):
        return "image"
    if head.startswith(b"PK\x03\x04"):
        import zipfile

        try:
            if "word/document.xml" in zipfile.ZipFile(BytesIO(data)).namelist():
                return "docx"
        except zipfile.BadZipFile:
            pass
    named = detect_media_kind(url, content_type or None)
    if named in ("pdf", "docx"):
        return named
    if _plain_text(data, content_type) is None:
        return "image" if mime.startswith("image/") else "other"
    if mime == "text/html" or head.lstrip().lower().startswith((b"<!doctype html", b"<html")):
        return "html"
    return "text"


def _plain_text(data: bytes, content_type: str) -> str | None:
    """The bytes as text, or None when they are not text (a zip, a recording...)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    # An older file in its own alphabet: the one it names, else Windows'. Control characters mean it is no text.
    said = re.search(r"charset=[\"']?([\w.:-]+)", content_type, re.I)
    try:
        text = data.decode(said.group(1) if said else "cp1252", errors="replace")
    except LookupError:
        text = data.decode("cp1252", errors="replace")
    odd = sum(1 for c in text if (ord(c) < 32 and c not in "\t\n\r\f") or c == "\ufffd")
    return text if odd <= len(text) // 100 else None


def build_read_document_tool(*, client: httpx.Client | None = None):
    """Return the document-reading tool. No credentials — it only fetches URLs, public ones (#349)."""
    from aerys_v2.public_fetch import NotPublic, TooBig, get_public

    http = client or httpx.Client(timeout=30.0, trust_env=False)

    from aerys_v2.tools.kept_text import KeptTexts, whose

    kept = KeptTexts()

    @tool
    def read_document(url: str, config: RunnableConfig, start: int = 0) -> str:
        """Read the text out of a file: a PDF, a Word file (.docx, its tables too), or any
        text file (.txt, .md, .csv, .json, .log, code...).

        CALL THIS TOOL IMMEDIATELY when a link to such a file
        appears in the conversation (including Discord CDN attachment URLs like
        https://cdn.discordapp.com/attachments/...file.pdf?ex=... or .../notes.md?ex=...).
        You cannot read file contents without this tool.

        url: the document URL EXACTLY as it appeared — keep every query
        parameter (Discord CDN URLs are signed; trimming them breaks the link).

        start: where to read from, in characters. A long document comes a part at a time; when it
        says the document continues, call again with the start it gives to read on.

        Returns: the document's extracted text, a part at a time when it is long.
        """
        target = url.strip() if isinstance(url, str) else ""
        if not target:
            return "read_document needs a document URL — there is nothing to read."

        # Routing honesty: YouTube links, pictures and videos have their own tools.
        # Anything else is opened first; the file itself says what it is (contract 4).
        try:
            youtube, path = find_youtube_id(target), urlsplit(target).path
            video = is_video_url(target)
        except ValueError:
            return "Couldn't open that link: it is not a valid link."
        if youtube:
            return (
                "That is a YouTube link, not a document — call the "
                "youtube_summary tool instead."
            )
        picture = (f"{filename_from_url(target, 'That URL')} is a picture, not a "
                   "document — call the analyze_image tool instead.")
        if IMAGE_EXT_RE.search(path):
            return picture
        if video:
            return f"{filename_from_url(target, 'That URL')} is a video, not a document: this tool can't read it."

        def part_of(filename: str, text: str) -> str:
            # 12/14 (#324 answer 1): she can read on past the first part.
            at = max(0, start)          # the tool's schema has already made it a whole number
            whole = len(text)
            if at >= whole:
                return f"{filename} is {whole} characters long; there is nothing at start={at}."
            part = text[at:at + DOC_MAX_CHARS]
            left = whole - (at + DOC_MAX_CHARS)
            if left > 0:
                part += (f"\n\n[the document continues: {left} more characters. To read on, call again with "
                         f"start={at + DOC_MAX_CHARS}]")
            head = f"Contents of {filename}" + (f" (from character {at} of {whole})" if at else "")
            return f"{head}:\n\n{part}"

        key = (*whose(config), target)
        opened = kept.get(key) if start > 0 else None          # reading on in what this person opened here minutes ago
        if opened is not None:
            return part_of(*opened)
        kept.drop(key)

        # The fetch uses the FULL URL, signature params intact (contract 3).
        try:
            r = get_public(http, target, max_bytes=DOC_MAX_BYTES)
        except TooBig:
            return (f"That document is over {DOC_MAX_BYTES // 1_000_000} MB, the most this tool opens, so none of it was read. "
                    "Say so; a smaller copy or the part that matters would work.")
        except NotPublic as e:
            return f"Couldn't open that link: {e}. This tool reads documents on the public internet only."
        except ValueError:
            return "Couldn't open that link: it is not a valid link, or it leads to one that isn't."
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            return f"Couldn't fetch the document ({e})."
        if r.status_code >= 400:
            if r.status_code in (403, 404) and looks_like_signed_discord_url(target):
                return (
                    f"Fetching the document failed with HTTP {r.status_code}: the "
                    "Discord CDN signature on this attachment URL has likely "
                    "expired (signed URLs carry ?ex=&is=&hm= params with a short "
                    "lifetime). Re-fetch the attachment to get a fresh URL — and "
                    "never strip the query string."
                )
            return f"Fetching the document failed with HTTP {r.status_code}."

        filename = filename_from_url(target, "document")
        try:
            kind = _file_kind(target, r.content_type, r.content)
            if kind == "image":
                return picture
            if kind == "other":
                return (f"Couldn't read {filename}: it is not a PDF, a Word file or text"
                        + (f" (it says it is {r.content_type})" if r.content_type else "") + ", so nothing of it was read.")
            if kind == "pdf":
                text = _pdf_text(r.content)
            elif kind == "docx":
                text = _docx_text(r.content)
            else:
                text = _plain_text(r.content, r.content_type) or ""
                if kind == "html":
                    from aerys_v2.tools.gmail_drafts import html_text

                    text = html_text(text)
        except Exception as e:
            # Corrupt files must come back as words, not a raise (contract 2).
            log.warning("document extraction failed for %s", filename, exc_info=True)
            return f"Fetched {filename} but couldn't extract its text ({e})."

        text = text.strip()
        if not text:
            return (
                f"Fetched {filename} fine, but it contained no extractable text "
                "(it may be a scanned/image-only file)."
            )
        if len(text) > DOC_MAX_CHARS:
            kept.put(key, filename, text)
        return part_of(filename, text)

    return read_document


# ---------------------------------------------------------------------------
# youtube_summary — the YouTube extractor sub-workflow, live.
# ---------------------------------------------------------------------------


SUMMARY_ASK = ("Summarize this YouTube video transcript in English. Cover the main points, any conclusions, and anything "
               "actionable. Be concise.")

#: How many parts of one very long video are summarized at the same time (one after another until 12/29).
PARTS_AT_ONCE = 3


def _in_parts(text: str, most: int) -> list[str]:
    """TEXT in as few equal parts of about MOST characters as it takes, each cut moved back to a space near it."""
    count, at, parts = -(-len(text) // most), 0, []
    for i in range(1, count + 1):
        end = len(text) * i // count
        if i < count:
            end = (text.rfind(" ", end - 200, end) + 1) or end
        parts.append(text[at:end])
        at = end
    return parts


#: What her YouTube tool says when she can only read a video's words, and when she can also watch it (the forge).
_ONLY_WORDS = """CALL THIS TOOL IMMEDIATELY when a youtube.com (watch, shorts, live) or youtu.be
        link appears in the conversation. You cannot watch videos — this tool reads
        the video's whole caption transcript and summarizes it for you."""
_OR_WATCH = """The quick way to know what is SAID in a youtube.com (watch, shorts, live) or youtu.be video: it reads the
        whole caption transcript and summarizes it, in seconds. It sees nothing. When what matters is how it looks or what
        happens in it, when someone asks what you think of a video, or when it has no captions, watch it yourself instead:
        watch_video takes the same link."""


def build_youtube_summary_tool(
    *,
    api_key: str,
    base_url: str = OPENROUTER_BASE,
    client: httpx.Client | None = None,
    transcript_fetcher: TranscriptFetcher | None = None,
    can_watch: bool = False,
):
    """Return the YouTube summary tool: caption transcript -> LLM summary.

    Transcript only — no yt-dlp, no video downloads (the V1 extractor made the
    same choice: captions are kilobytes, videos are gigabytes). The summarize
    call rides the SAME OpenRouter client/credential as the vision tool.
    """
    chat_url = f"{base_url.rstrip('/')}/chat/completions"
    headers = build_auth_headers(api_key)
    http = client or httpx.Client(timeout=60.0)
    fetch_transcript = transcript_fetcher or _default_transcript_fetcher

    def _ask(prompt: str) -> tuple[str | None, str]:
        """(the model's words, ''), or (None, what went wrong in plain words)."""
        body = {"model": SUMMARY_MODEL, "max_tokens": SUMMARY_MAX_TOKENS,
                "messages": [{"role": "user", "content": prompt}]}
        try:
            r = http.post(chat_url, headers=headers, json=body)
        except httpx.HTTPError as e:
            return None, f"The summarization service is unreachable right now ({e})."
        if r.status_code >= 400:
            return None, f"Summarizing the transcript failed with HTTP {r.status_code}."
        try:
            payload = r.json()
            words = extract_description(payload)
        except (ValueError, AttributeError) as e:
            return None, f"The summarization call came back malformed: {e}"
        if payload["choices"][0].get("finish_reason") == "length":
            words = words.rsplit("\n[", 1)[0] + "\n[This summary was cut off here.]"
        return words, ""

    @tool
    def youtube_summary(url: str) -> str:
        """Summarize a YouTube video from its transcript.

        CALL THIS TOOL IMMEDIATELY when a youtube.com (watch, shorts, live) or youtu.be
        link appears in the conversation. You cannot watch videos — this tool reads
        the video's whole caption transcript and summarizes it for you.

        url: the YouTube URL as shared (any form works).

        Returns: a summary of what the video covers. If part of the video could not be
        summarized it says which part: tell them.
        """
        video_id = find_youtube_id(url.strip() if isinstance(url, str) else "")
        if not video_id:
            return (
                "That doesn't look like a YouTube link — I need a "
                "youtube.com/watch?v=..., /shorts/, /live/ or youtu.be/... URL."
            )

        # The fetcher raises on missing/disabled captions — relay, never raise
        # (contract 2). Broad catch on purpose: youtube-transcript-api throws a
        # zoo of exception types (TranscriptsDisabled, NoTranscriptFound, ...).
        try:
            transcript = fetch_transcript(video_id)
        except Exception as e:
            why = " ".join(str(getattr(e, "cause", "") or e).split())
            if type(e).__name__ in NO_CAPTIONS:
                return f"Couldn't summarize video {video_id}: it has no captions to read ({why})."
            log.warning("youtube_summary: no transcript (%s)", type(e).__name__)
            return (
                f"Couldn't get a transcript for video {video_id} ({why}). "
                "I can't summarize it without one."
            )
        transcript = (transcript or "").strip()
        if not transcript:
            return f"Video {video_id} has an empty transcript — nothing to summarize."

        parts = _in_parts(transcript, TRANSCRIPT_PART_CHARS)
        told, missing = [], []

        def _one_part(i: int, part: str) -> tuple[str | None, str]:
            of = f" This is part {i} of {len(parts)} of the video, in order." if len(parts) > 1 else ""
            return _ask(f"{SUMMARY_ASK}{of}\n\nTranscript:\n{part}")

        with ThreadPoolExecutor(PARTS_AT_ONCE, thread_name_prefix="video-parts") as pool:
            answers = list(pool.map(_one_part, range(1, len(parts) + 1), parts))
        for i, (words, problem) in enumerate(answers, 1):
            if words is None:
                missing.append((i, problem))
            else:
                told.append((i, words))
        if not told:
            return missing[0][1]
        gap = ""
        if missing:
            gap = (f"\n\n[Not the whole video: it was read in {len(parts)} parts of equal length, and this leaves out part "
                   + ", ".join(str(i) for i, _ in missing) + f" ({missing[0][1].rstrip('.')}). Say so.]")
        if len(parts) == 1:
            return told[0][1]
        joined = "\n\n".join(f"Part {i} of {len(parts)}:\n{words}" for i, words in told)
        whole, _problem = _ask("These are summaries of the parts of one YouTube video, in order. Write one summary of the "
                               "whole video in English: the main points, any conclusions, and anything actionable. "
                               f"Be concise.\n\n{joined}")
        return (whole if whole is not None else joined) + gap        # the parts themselves, if putting them together fails

    if can_watch:
        assert youtube_summary.description.count(_ONLY_WORDS) == 1
        youtube_summary.description = youtube_summary.description.replace(_ONLY_WORDS, _OR_WATCH)
    return youtube_summary


# ---------------------------------------------------------------------------
# Aggregate builder — what the factory registers.
# ---------------------------------------------------------------------------


def build_media_tools(
    *,
    api_key: str,
    base_url: str = OPENROUTER_BASE,
    watch_video: bool = False,
    vision_client: httpx.Client | None = None,
    doc_client: httpx.Client | None = None,
    transcript_fetcher: TranscriptFetcher | None = None,
) -> list:
    """All three media tools, wired from one OpenRouter credential.

    Factory wiring (the arming pattern): api_key comes from
    settings.embeddings_api_key.get_secret_value() and base_url from
    settings.embeddings_base_url — the memory embedder's OpenRouter credential,
    reused for chat completions. embeddings_api_key None = media tools simply
    don't exist, same as ha_token gating the home_control stack.
    """
    return [
        build_analyze_image_tool(api_key=api_key, base_url=base_url, client=vision_client, watch_video=watch_video),
        build_read_document_tool(client=doc_client),
        build_youtube_summary_tool(
            api_key=api_key,
            base_url=base_url,
            client=vision_client,
            transcript_fetcher=transcript_fetcher,
            can_watch=watch_video,
        ),
    ]
