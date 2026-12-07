"""watch_video: she watches a video herself (#305; owner 12/06 20:46-20:55: parity with Kael, built in-house, no
small frame cap, a suite for who she becomes). The heavy work runs on the forge (aerys-eyes); this tool asks it for
a look and hands her the frames as pictures in the tool result, with a timeline of what is said and heard.

One look = frames across a window (the whole clip by default), the time burned into each, the speech and quiet
stretches in that window, and what of the clip she has not seen yet. She zooms by calling again with start/end, and
asks for more or bigger frames with frames/size. The only hard ceilings are the model's own (100 pictures per look,
2,000 px), enforced on the forge; everything else is a default she can change.
"""
from __future__ import annotations

import logging
import re

import httpx
from langchain_core.tools import tool

log = logging.getLogger(__name__)

TOOL_NAME = "watch_video"
_TIME = re.compile(r"^\s*(?:(\d+):)?(\d+(?:\.\d+)?)\s*$")


def parse_time(text: str | float | int | None) -> float | None:
    """'1:23', '83', '1:23.5' or a number -> seconds; '' or None -> None. Anything else raises ValueError."""
    if text is None or (isinstance(text, str) and not text.strip()):
        return None
    if isinstance(text, (int, float)):
        return float(text)
    m = _TIME.match(str(text))
    if not m:
        raise ValueError(f"'{text}' isn't a time (use 1:23 or seconds)")
    return int(m.group(1) or 0) * 60 + float(m.group(2))


def _mmss(t: float, fine: bool) -> str:
    t = max(0.0, float(t))
    if fine:
        m, s = divmod(round(t, 1), 60)
        return f"{int(m)}:{s:04.1f}"
    m, s = divmod(int(round(t)), 60)
    return f"{m}:{s:02d}"


def timeline(look: dict) -> str:
    """The look as text she reads in time order: frames, speech, quiet stretches and cuts, interleaved."""
    s, e = look["window"]
    dur = look["duration"]
    fine = (e - s) <= 120
    frames = look.get("frames", [])
    w, h = (look.get("size") or [0, 0])[:2]
    whole = s <= 0.05 and e >= dur - 0.05
    head = [f"Watching a {_mmss(dur, dur <= 120)} video ({w}x{h}): "
            + ("the whole clip" if whole else f"{_mmss(s, fine)} to {_mmss(e, fine)}")
            + f". {len(frames)} frames below, in order, each with its time in the corner"
            + (f" ({look['near_duplicates_dropped']} near-identical frames skipped: the picture held)" if look.get("near_duplicates_dropped") else "")
            + "."]
    if not look.get("audio"):
        head.append("The clip has no sound track.")
    elif look.get("nearly_silent"):
        head.append("The clip is nearly silent: no speech, only faint background sound.")
    elif look.get("speech_error"):
        head.append(f"No transcript: {look['speech_error']}.")
    elif not look.get("speech"):
        head.append("No speech heard in this part.")
    elif look.get("language"):
        head.append(f"Speech is in {look['language']}.")
    events = []
    for i, f in enumerate(frames, 1):
        held = f" (the picture holds to {f['same_until']})" if f.get("same_until") else ""
        events.append((f["t"], 0, f"[{f['at']}] frame {i}{held}"))
    for x in look.get("speech", []):
        events.append((x["start"], 1, f"[{_mmss(x['start'], fine)}-{_mmss(x['end'], fine)}] said: \"{x['text']}\""))
    for x in look.get("sounds", []):
        events.append((x["start"], 2, f"[{_mmss(x['start'], fine)}-{_mmss(x['end'], fine)}] {x.get('what', 'quiet')}"))
    for t in look.get("scene_changes", []):
        events.append((t, -1, f"[{_mmss(t, fine)}] the picture cuts to something new"))
    lines = head + [""] + [text for _, _, text in sorted(events, key=lambda x: (x[0], x[1]))]
    unseen = look.get("not_seen_yet") or []
    lines.append("")
    lines.append(("Not seen yet: " + ", ".join(unseen) + ".") if unseen else "You have now seen the whole clip.")
    lines.append("To look closer, call watch_video again with start and end (frames and size too, if you want more or "
                 "bigger pictures). These frames are what you saw: describe them as yours.")
    return "\n".join(lines)


def build_watch_video_tool(*, base_url: str, token: str, client: httpx.Client | None = None):
    """The tool, closed over the forge's address and key (the factory passes Settings values)."""
    if not base_url or not token:
        raise ValueError("watch_video needs the forge's address and key")
    root = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}"}
    http = client or httpx.Client(timeout=httpx.Timeout(900.0, connect=10.0))

    @tool(TOOL_NAME)
    def watch_video(url: str, start: str = "", end: str = "", frames: int = 0, size: int = 0) -> list | str:
        """Watch a video yourself: frames across it as pictures, what is said, the quiet stretches, its cuts.

        CALL THIS for a video link in the conversation (a Discord attachment ending .mp4, .mov, .webm, .mkv, .m4v
        or .avi). The first call looks over the whole clip; then zoom into any moment by calling again with start
        and end (like "1:05" and "1:20", or seconds). frames = how many pictures you want in this look (0 = a
        sensible default for its length; up to 100), size = their long edge in pixels (0 = default; up to 2000).
        Short windows read best for motion; bigger pictures for small text.

        url: the video link EXACTLY as it appeared (keep every query parameter; Discord links are signed).
        """
        target = url.strip() if isinstance(url, str) else ""
        if not target:
            return "watch_video needs the video's link."
        try:
            s, e = parse_time(start), parse_time(end)
        except ValueError as err:
            return f"I couldn't read that time: {err}."
        try:
            r = http.post(f"{root}/clips", headers=headers, json={"url": target})
            if r.status_code != 200:
                return f"The video couldn't be prepared: {r.json().get('error', r.status_code)}."
            cid = r.json()["id"]
            body = {k: v for k, v in (("start", s), ("end", e), ("frames", frames or None), ("size", size or None))
                    if v is not None}
            r = http.post(f"{root}/clips/{cid}/look", headers=headers, json=body)
            if r.status_code != 200:
                return f"The look didn't work: {r.json().get('error', r.status_code)}."
            look = r.json()
        except httpx.HTTPError as err:
            return f"The forge (where videos are watched) didn't answer: {err}."
        except (ValueError, KeyError) as err:
            return f"The forge's answer came back malformed: {err}."
        blocks: list = [{"type": "text", "text": timeline(look)}]
        for f in look.get("frames", []):
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": f["jpeg"]}})
        log.info("watch_video: %s %s-%s, %d frames", cid, look["window"][0], look["window"][1], len(look.get("frames", [])))
        return blocks

    return watch_video
