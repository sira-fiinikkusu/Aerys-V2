"""watch_video: she watches a video herself (#305; owner 12/06 20:46-20:55: parity with Kael, built in-house, no
small frame cap, a suite for who she becomes). The heavy work runs on the forge (aerys-eyes); this tool asks it for
a look and hands her the frames as pictures in the tool result, with a timeline of what is said and heard.

One look = frames across a window (the whole clip by default), each labelled with the time of the frame actually
decoded, the speech (unsure lines kept and marked) and quiet stretches in that window, and the gaps this look left
between its frames. She zooms by calling again with start/end, and asks for more or bigger frames with frames/size.
The only ceilings are the model's own: a request carries at most 100 pictures in all (oauth_model enforces it across
the whole request) and a picture's long edge at most 2,000 px (the forge refuses more, with the reason).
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
    past = " (you asked past the end: the clip ends there)" if look.get("window_ran_past_the_end") else ""
    head = [f"Watching a {_mmss(dur, dur <= 120)} video ({w}x{h}): "
            + ("the whole clip" if whole else f"{_mmss(s, fine)} to {_mmss(e, fine)}") + past
            + f". {len(frames)} frames below, in order, each with its time in the corner"
            + (f" ({look['near_duplicates_folded']} more samples looked the same as the frame before them)" if look.get("near_duplicates_folded") else "")
            + "."]
    sure = [x for x in look.get("speech", []) if x.get("sure", True)]
    if not look.get("audio"):
        head.append("The clip has no sound track.")
    elif look.get("speech_error"):
        head.append(f"No transcript: {look['speech_error']}.")
    elif look.get("nearly_silent") and not sure:
        head.append("The clip is nearly silent: no clear speech, only faint background sound.")
    elif not sure:
        head.append("No clear speech in this part.")
    elif look.get("language"):
        head.append(f"Speech is in {look['language']}.")
    for key, what in (("scenes_error", "cuts"), ("sounds_error", "quiet stretches")):
        if look.get(key):
            head.append(f"The {what} aren't marked: {look[key]}.")
    events = []
    for i, f in enumerate(frames, 1):
        held = f" (samples up to {f['alike_to']} looked the same)" if f.get("alike_to") else ""
        events.append((f["t"], 0, f"[{f['at']}] frame {i}{held}"))
    for x in look.get("speech", []):
        when = f"[{_mmss(x['start'], fine)}-{_mmss(x['end'], fine)}]"
        if x.get("sure", True):
            events.append((x["start"], 1, f"{when} said: \"{x['text']}\""))
        else:          # kept, never erased (Codex 12/06): she weighs it
            events.append((x["start"], 1, f"{when} maybe said, unsure ({x.get('why', 'low confidence')}): \"{x['text']}\""))
    for x in look.get("sounds", []):
        events.append((x["start"], 2, f"[{_mmss(x['start'], fine)}-{_mmss(x['end'], fine)}] {x.get('what', 'quiet')}"))
    for t in look.get("scene_changes", []):
        events.append((t, -1, f"[{_mmss(t, fine)}] the picture cuts to something new"))
    if not frames:
        # Codex 12/06 r3: no frame came back from this look; that says nothing about the window's contents
        head.append("This look returned no frames, so you haven't seen this window at all: try a wider window or ask again.")
    lines = head + [""] + [text for _, _, text in sorted(events, key=lambda x: (x[0], x[1]))]
    gaps = look.get("gaps_between_samples") or []
    lines.append("")
    every = look.get("sampled_every_s")
    if not frames:
        lines.append("Nothing in this window was checked.")
    else:
        lines.append((f"This look checked the picture about every {every} s" if every else "This look checked the picture")
                     + (f"; it did not check between {', '.join(gaps)}." if gaps else " with no wide gaps."))
    lines.append("To look closer, call watch_video again with start and end (frames and size too, if you want more or "
                 "bigger pictures). The pictures below are what you looked at.")
    return "\n".join(lines)


def _err(r: httpx.Response) -> str:
    try:
        return str(r.json().get("error") or r.status_code)
    except ValueError:
        return f"HTTP {r.status_code}"


def _caller() -> str:
    """Who this turn is for (the library is kept per person, like her memory); '' outside a run."""
    try:
        from langgraph.config import get_config

        from aerys_v2.state import identity_from_config

        return str(identity_from_config(get_config()).get("user_id") or "")
    except RuntimeError:
        return ""


def build_watch_video_tool(*, base_url: str, token: str, client: httpx.Client | None = None, library=None):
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
            return "Couldn't watch: no link was given."
        try:
            s, e = parse_time(start), parse_time(end)
        except ValueError as err:
            return f"Couldn't watch: that time can't be read ({err})."
        try:
            r = http.post(f"{root}/clips", headers=headers, json={"url": target})
            if r.status_code != 200:
                return f"Couldn't prepare the video: {_err(r)}."
            cid = r.json()["id"]
            body = {k: v for k, v in (("start", s), ("end", e), ("frames", frames or None), ("size", size or None))
                    if v is not None}
            r = http.post(f"{root}/clips/{cid}/look", headers=headers, json=body)
            if r.status_code != 200:
                return f"Couldn't look at the video: {_err(r)}."
            look = r.json()
        except httpx.HTTPError as err:
            return f"Couldn't reach the forge, where videos are watched: {err}."
        except (ValueError, KeyError) as err:
            return f"Couldn't read the forge's answer: {err}."
        text = timeline(look)
        whole = s is None and e is None
        if library is not None and whole:
            # #305 step 2: every video she looks over goes into her library (her timeline, who sent it, when)
            who = _caller()
            if who:
                try:
                    from aerys_v2.video_library import record_watch
                    record_watch(library, video_id=cid, person_id=who, source="discord", link=target,
                                 duration=float(look.get("duration") or 0), timeline=text)
                    text += "\n(Kept in your video library: grab_still keeps a frame, recall_video brings it back later.)"
                except Exception:
                    log.warning("watch_video: the library entry couldn't be written", exc_info=True)
                    text += "\n(Your video library couldn't be written just now, so this video isn't kept there.)"
        blocks: list = [{"type": "text", "text": text}]
        for f in look.get("frames", []):
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": f["jpeg"]}})
        log.info("watch_video: %s %s-%s, %d frames", cid, look["window"][0], look["window"][1], len(look.get("frames", [])))
        return blocks

    return watch_video


def build_grab_still_tool(*, base_url: str, token: str, library, client: httpx.Client | None = None):
    """grab_still (#305 step 2, Grab first: owner 12/06 23:01): one frame of a video she watched, full size, kept in her
    library with her caption, and shown to her. The kept still is what her cards and messages can use."""
    root = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}"}
    http = client or httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0))

    @tool("grab_still")
    def grab_still(url: str, at: str, caption: str = "") -> list | str:
        """Keep one frame of a video you watched: a full-size still at a moment ("0:05", or seconds), with a short
        caption of what it shows. It goes into your video library with the video, so you can see it again later
        (recall_video), and you get it back here to look at. url: the video link exactly as it appeared."""
        target = url.strip() if isinstance(url, str) else ""
        if not target:
            return "Couldn't keep a still: no link was given."
        try:
            t = parse_time(at)
        except ValueError as err:
            return f"Couldn't keep a still: that time can't be read ({err})."
        if t is None:
            return "Couldn't keep a still: say which moment (like 0:05)."
        who = _caller()
        if not who:
            return "Couldn't keep a still: this turn has no one to keep it for."
        try:
            r = http.post(f"{root}/clips", headers=headers, json={"url": target})
            if r.status_code != 200:
                return f"Couldn't prepare the video: {_err(r)}."
            cid = r.json()["id"]
            r = http.post(f"{root}/clips/{cid}/still", headers=headers, json={"at": t})
            if r.status_code != 200:
                return f"Couldn't take the still: {_err(r)}."
            got = r.json()
            import base64 as b64
            jpeg = b64.b64decode(got["jpeg"])
        except httpx.HTTPError as err:
            return f"Couldn't reach the forge, where videos are watched: {err}."
        except (ValueError, KeyError) as err:
            return f"Couldn't read the forge's answer: {err}."
        from aerys_v2.video_library import keep_still
        try:
            n = keep_still(library, video_id=cid, person_id=who, at_s=float(got["t"]),
                           caption=str(caption or "")[:300], jpeg=jpeg)
        except Exception:
            log.warning("grab_still: the still couldn't be kept", exc_info=True)
            return "Couldn't keep the still: your video library couldn't be written just now."
        if n is None:
            return ("Couldn't keep the still: this video has no entry in your library for this person yet. Watch the "
                    "whole video first (watch_video with no start or end), then keep the still.")
        text = (f"Kept still #{n} from {got['at']} (the frame actually at that moment), full size {got.get('px')} px, in "
                f"your video library" + (f": \"{caption}\"" if caption else "") + ". It's below.")
        return [{"type": "text", "text": text},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": got["jpeg"]}}]

    return grab_still


def build_recall_video_tool(*, library):
    """recall_video (#305 step 2): her library, searched by words; each match comes back with her timeline and the
    stills she kept, as pictures, so she sees them again. Only the caller's own videos (kept per person, like memory)."""

    @tool("recall_video")
    def recall_video(words: str) -> list | str:
        """Bring back a video you watched before: a few words about it ("christmas lights", "the dog"). You get its
        timeline and the stills you kept, to look at again. Only videos this person sent you."""
        who = _caller()
        if not who:
            return "Couldn't search your video library: this turn has no one to search it for."
        from aerys_v2.video_library import recall
        try:
            found = recall(library, person_id=who, words=str(words or ""))
        except Exception:
            log.warning("recall_video failed", exc_info=True)
            return "Couldn't search your video library just now."
        if not found:
            return "No video in your library matches those words."
        import base64 as b64
        blocks: list = []
        for v in found:
            day = v["first_seen"].strftime("%Y-%m-%d") if hasattr(v["first_seen"], "strftime") else str(v["first_seen"])[:10]
            head = f"Video first watched {day} ({v['duration']:.0f} s)" + (f": {v['summary']}" if v["summary"] else "")
            stills = v["stills"]
            blocks.append({"type": "text", "text": head + "\n" + v["timeline"]
                           + (f"\n{len(stills)} kept still(s) below." if stills else "\nNo stills kept from it.")})
            for st in stills:
                blocks.append({"type": "text", "text": f"Still from {_mmss(st['at_s'], True)}" + (f": {st['caption']}" if st["caption"] else "")})
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                           "data": b64.b64encode(st["jpeg"]).decode("ascii")}})
        return blocks

    return recall_video
