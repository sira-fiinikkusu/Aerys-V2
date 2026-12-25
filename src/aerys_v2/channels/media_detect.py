"""What a link points at: a YouTube video, a picture's name, the name to show for a file.

n8n mapping: what is left of the "Detect Media Type" Code node (05-01 Media Agent, nqTeANyy5jlZgWJI). Its classifier
was ported here too and never used: her tools open the file and go by what it is (tools/media.py). It went on 12/24.

NEVER strip query params from media URLs. Discord CDN URLs carry `?ex=&is=&hm=` signature params, and the download
404s without them; `split('?')[0]` is for the NAME shown, never for the URL.
"""

import re

# The 11-char YouTube video ID, from any link form: watch?v=<id> (v= anywhere in the query: "?app=desktop&v="),
# /shorts/<id>, /live/<id>, /embed/<id> and youtu.be/<id> (12/24: only the first and last were known).
YOUTUBE_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?(?:[^\s#]*[&;])?v=|shorts/|live/|embed/)|youtu\.be/)([a-zA-Z0-9_-]{11})")

# A picture, by its file name.
IMAGE_EXT_RE = re.compile(r"\.(jpg|jpeg|png|webp|gif)$", re.IGNORECASE)


def find_youtube_id(text: str) -> str | None:
    """Extract an 11-char YouTube video ID from free text, or None.

    Handles watch?v=, shorts, live and embed links and youtu.be/<id> short links.
    """
    match = YOUTUBE_RE.search(text or "")
    return match.group(1) if match else None


def filename_from_url(url: str, default: str) -> str:
    """Derive a display filename from a URL's last path segment.

    n8n mapping: `(mediaUrl.split('/').pop() || 'document').split('?')[0]`. This is the
    ONE place `split('?')` is allowed — it trims signature params off the display NAME,
    never off the URL we fetch with (signed Discord links 404 without them).
    """
    return (url.split("/")[-1] or default).split("?")[0]
