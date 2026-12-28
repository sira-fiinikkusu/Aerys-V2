"""compare_videos (#305, the last part of the suite; design with the owner 12/24): two videos, or two parts of one, at the
same moments. The forge puts each pair into ONE picture (first left or on top, second right or below) and measures what
can be measured; what is said in both comes along. She sees moments, not motion, and is told so: comparing leans on
small details, which is where a look is most easily wrong (measured 12/07)."""
from __future__ import annotations

import contextvars
import logging
import threading

import httpx
from langchain_core.tools import tool

from aerys_v2.tools.video import (FORGE_WAIT_S, _caller, _err, _mmss, _one, _prepared, _whose, covers_whole, says_its_copy,
                                  keep_whole_look, parse_time)

log = logging.getLogger(__name__)

TOOL_NAME = "compare_videos"
#: Below these a difference is not worth a word: a decibel is about the least anyone hears; the picture's fine detail and
#: its brightness (0-255) wander this much between two takes of the same thing.
LOUDER_DB, SHARPER, BRIGHTER = 1.0, 1.25, 10.0


def _side(name: str, x: dict) -> str:
    s, e = x["window"]
    fine = x["duration"] <= 120
    whole = s <= 0.05 and e >= x["duration"] - 0.05
    part = "all of it" if whole else f"{_mmss(s, fine)} to {_mmss(e, fine)} of it"
    past = " (you asked past its end: it ends there)" if x.get("window_ran_past_the_end") else ""
    return (f"{name}: a {_mmss(x['duration'], fine)} video ({x['size'][0]}x{x['size'][1]}{', HDR' if x.get('hdr') else ''}), "
            f"{part}{past}." + (f" {_whose(x)}" if _whose(x) else ""))


def _measured(a: dict, b: dict, error: str) -> list[str]:
    out = []
    if error:
        out.append(f"Which one is louder couldn't be measured ({_one(error)}).")
    elif a.get("loudness") is None or b.get("loudness") is None:
        silent = [n for n, x in (("the first", a), ("the second", b)) if x.get("loudness") is None]
        out.append(f"Loudness: nothing to measure in {' and '.join(silent)} (no sound track, silence, or too short).")
    else:
        d = b["loudness"] - a["loudness"]
        out.append("Loudness: about the same." if abs(d) < LOUDER_DB else
                   f"Loudness: the {'second' if d > 0 else 'first'} is {abs(d):.0f} dB louder"
                   + (" (10 dB sounds about twice as loud)." if abs(d) >= 5 else "."))
    lo, hi = sorted((a["detail"], b["detail"]))
    if hi >= SHARPER * max(lo, 0.01):
        out.append(f"Fine detail: {hi / max(lo, 0.01):.1f} times as much in the {'second' if b['detail'] > a['detail'] else 'first'}. "
                   "If both show the same scene, that one is sharper; if not, this says nothing.")
    if bool(a.get("hdr")) != bool(b.get("hdr")):
        out.append("Color and brightness: don't judge them. One is an HDR phone video and the other isn't, and turning it "
                   "into normal color changes both.")
    elif abs(b["brightness"] - a["brightness"]) >= BRIGHTER:
        out.append(f"Brightness: the {'second' if b['brightness'] > a['brightness'] else 'first'} is brighter overall "
                   f"(on average {a['brightness']:.0f} in the first and {b['brightness']:.0f} in the second, of 255).")
    return out


def _said(name: str, x: dict) -> list[str]:
    fine = x["window"][1] - x["window"][0] <= 120
    if not x.get("audio"):
        return [f"{name} has no sound track."]
    if x.get("speech_error"):
        return [f"No transcript of {name.lower()}: {_one(x['speech_error'])}."]
    if not x.get("speech"):
        return [f"No speech was heard in {name.lower()}."]
    lines = [f"What is said in {name.lower()}:"]
    for w in x["speech"]:
        when = f"[{_mmss(w['start'], fine)}-{_mmss(w['end'], fine)}]"
        sure = "" if w.get("sure", True) else f"maybe, unsure ({_one(w.get('why', 'low confidence'))}): "
        lines.append(f"{when} {sure}\"{_one(w['text'])}\"")
    return lines


def comparison(got: dict, *, keeps: bool = False) -> str:
    """The forge's answer as text, above its pictures. KEEPS: both videos go into her library by themselves."""
    a, b, pairs = got["first"], got["second"], got["pairs"]
    shift = got.get("same_words_later_in_first_s") or 0.0
    late, other = ("first", "second") if shift > 0 else ("second", "first")
    how = {"time": "the same number of seconds after each start",
           "share": "equally far along in each (their lengths differ)",
           "speech": f"lined up by what is said, because the {late} takes {abs(shift):g} s longer to get to the same words"}[got["matched_by"]]
    head = ["Two videos side by side." if a["id"] != b["id"] else "Two parts of one video side by side.",
            _side("The first", a), _side("The second", b),
            f"{len(pairs)} pictures below, each holding BOTH at one moment: {how}. The first is on the left or on top, the "
            "second on the right or below, each with its own time in the corner."]
    if len(pairs) < got.get("moments_asked", 0):
        head.append(f"({got['moments_asked']} moments were asked for; the rest showed the very same pictures.)")
    if got["matched_by"] != "share" and len(pairs) > 1:
        for name, x in (("first", a), ("second", b)):
            for part, rest in (("first", pairs[0][name] - x["window"][0]), ("last", x["window"][1] - pairs[-1][name])):
                if rest >= 1.0:
                    head.append(f"The {part} {rest:.1f} s of the {name} has no partner and isn't shown.")
    if got["matched_by"] != "speech" and abs(shift) >= 0.4:
        x = a if shift > 0 else b
        to = _mmss(x["window"][0] + abs(shift), True)
        head.append(f"They are out of step: the same words come {abs(shift):g} s later in the {late}. To line them up, compare "
                    f"again with the {late} starting at {to} and the {other} as it is now.")
    body = ["", *_measured(a, b, got.get("loudness_error", "")), "", *_said("The first", a), *_said("The second", b), ""]
    step = max((q[k] - p[k] for p, q in zip(pairs, pairs[1:]) for k in ("first", "second")), default=0)
    tail = [("You saw single moments" + (f", up to {_mmss(step, True)} apart" if step else "") + ": not the motion between them, "
             "and no music or tone of voice. Small differences are easy to get wrong: before you name one, look again with "
             "start and end around it, or a bigger size.")]
    tail.append("Answer like a friend who watched both: which one you'd pick and what makes the difference, not a list of "
                "everything, unless they ask for one. How you compared them is for you. "
                + ("Both videos go into your video library by themselves, like any you watch." if keeps else
                   "This look isn't kept in your video library; watching one whole is."))
    return "\n".join(head + body + tail)


_keeping: set[tuple[str, str]] = set()          # (person, clip) being kept right now: she often compares twice in a row
_keeping_lock = threading.Lock()


def _remember(http, root: str, headers: dict, library, clips: list[tuple[str, str]]) -> None:
    """Whole videos she has just compared count as watched ("what she watches goes into her memory on its own", owner 12/06
    23:01): each one this person's library doesn't have yet is looked over once and kept, after her answer."""
    from aerys_v2.video_library import entry_for

    who = _caller()
    for cid, link in clips:
        with _keeping_lock:
            if (who, cid) in _keeping:
                continue
            _keeping.add((who, cid))
        try:
            if entry_for(library, person_id=who, clip_id=cid) is not None:
                continue
            r = http.post(f"{root}/clips/{cid}/look", headers=headers, json={})
            look = r.json() if r.status_code == 200 else {}
            if covers_whole(look):
                keep_whole_look(library, look, cid=cid, link=link, only_new=True)
            else:
                log.warning("compare_videos: %s couldn't be looked over whole (HTTP %d); not kept", cid, r.status_code)
        except Exception:
            log.warning("compare_videos: %s couldn't be kept in her library", cid, exc_info=True)
        finally:
            with _keeping_lock:
                _keeping.discard((who, cid))


def build_compare_videos_tool(*, base_url: str, token: str, client: httpx.Client | None = None, library=None):
    root = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}"}
    http = client or httpx.Client(timeout=httpx.Timeout(FORGE_WAIT_S, connect=10.0))

    @tool(TOOL_NAME)
    def compare_videos(url: str, other_url: str = "", start: str = "", end: str = "", other_start: str = "",
                       other_end: str = "", moments: int = 0, size: int = 0, match: str = "") -> list | str:
        """Compare two videos, or two parts of one: the same moments of both side by side in one picture each, what is
        said in both, and which is louder, sharper or brighter.

        CALL THIS when someone sends two videos and asks which is better, what changed or whether they say the same
        thing ("which looks better, last night or tonight?", "did i say the same in both?"), or asks about two parts of
        one ("what's different between the start and the end"). For one video on its own use watch_video.

        url: the first video's link EXACTLY as it appeared. other_url: the second one's; leave it out for two parts of
        the same video, and give start/end and other_start/other_end.
        start, end: the part of the first to compare ("1:05", or seconds); other_start, other_end: of the second. Left
        out: the whole video. If one takes longer to get going, whole videos are lined up by what is said when the same
        words are in both; otherwise set the starts so they line up.
        moments: how many (0 = 8). size: each picture's long edge in pixels (0 = 768; bigger shows small details).
        match: "time" = the same second of both, "share" = equally far along; left out, it picks what fits.
        """
        try:
            times = {k: parse_time(v) for k, v in (("start", start), ("end", end), ("with_start", other_start),
                                                   ("with_end", other_end))}
        except ValueError as err:
            return f"Couldn't compare: that time can't be read ({err})."
        how = str(match or "").strip().lower()
        if how not in ("", "time", "share"):
            return "Couldn't compare: match is \"time\" or \"share\"."
        same = not str(other_url or "").strip() or str(other_url).strip() == str(url or "").strip()
        if same and (times["start"], times["end"]) == (times["with_start"], times["with_end"]):
            return ("Couldn't compare: that's one video against itself. Give the second video's link (other_url), or two "
                    "parts of this one (start/end and other_start/other_end).")
        first, bad = _prepared(http, root, headers, url)
        if bad:
            return bad if same else f"The first video: {bad}"
        second, bad = (first, None) if same else _prepared(http, root, headers, other_url)
        if bad:
            return f"The second video: {bad}"
        body = {"with": second, "wait_s": FORGE_WAIT_S} | {k: v for k, v in times.items() if v is not None}
        body |= {k: v for k, v in (("moments", moments), ("size", size), ("match", how)) if v}
        try:
            r = http.post(f"{root}/clips/{first}/compare", headers=headers, json=body)
            if r.status_code != 200:
                return f"Couldn't compare the videos: {_one(_err(r))}."
            got = r.json()
            keeps = bool(library is not None and _caller() and first != second
                         and all(covers_whole(got[k]) for k in ("first", "second")))
            blocks: list = [{"type": "text", "text": comparison(got, keeps=keeps)}]
            for p in got["pairs"]:
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": p["jpeg"]}})
        except httpx.HTTPError as err:
            return f"Couldn't reach the forge, where videos are watched: {err}."
        except (ValueError, KeyError, TypeError, IndexError) as err:
            return f"Couldn't read the forge's answer: {type(err).__name__} {err}."
        if keeps:
            clips = [(first, str(url).strip()), (second, str(other_url).strip())]
            threading.Thread(target=contextvars.copy_context().run, args=(_remember, http, root, headers, library, clips),
                             name="video-compare-keep", daemon=True).start()
        return blocks

    return says_its_copy(compare_videos)
