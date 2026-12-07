"""A video she watched, kept in her ambient memory (#305; owner 12/07 09:42: "All that matters is that she can recall
that with and without me reminding her explicitly (should be a ambient awareness like her other memory features
are...)"; 09:59: a guardian judge must check a new statement before it replaces the old).

The forge's timeline has no words for what a video SHOWS (frames are pictures; the text is speech, sounds and cuts), so
the only words for it are hers: her reply after the watch. After a one-loop turn whose whole watch was kept in her
library, this module, off the turn's thread:
  1. refuses her reply outright when it holds a secret, a place (under the turn's own location context, carried into
     the worker) or a claim that she can't do something (D97 I3): nothing is stored, the refusal is logged without
     the text;
  2. asks Jev (video_judge.py), with the frames she saw and the timeline, whether her reply really describes the
     video and is accurate; on a later look, also whether it is more accurate and at least as detailed as what she
     said before. Only a clear yes changes anything; Jev down or unsure changes nothing;
  3. then writes her words as the library entry's summary (recall_video finds the video by what she saw) and one
     memory of hers through the remember writer: key aerys.watched.video_<clip>, "Aerys watched ...", trust
     assistant, the turn's privacy, origin video_library, superseding only that key's earlier video_library row.

Ordering: one lock and a revision per (person, clip) in this process, so an older worker never overwrites a newer
look; the writer also takes a database advisory lock per (person, key) for its retire-and-insert. Each half (library,
memory) is logged on its own; nothing here can change or delay the turn.
"""
from __future__ import annotations

import contextvars
import itertools
import logging
import re
import threading

log = logging.getLogger(__name__)

from aerys_v2.tools.remember import FACT_LIMIT  # noqa: E402  -- the store's own limit, not ours

_state: dict = {"library": None, "writer": None, "judge": None}
_seq = itertools.count(1)
_locks: dict = {}
_applied: dict = {}
_guard = threading.Lock()

#: Words that end with a period without ending a sentence ("Dr. Lee", "St. Louis", "e.g. the hedge").
_ABBREV = frozenset({"mr.", "mrs.", "ms.", "dr.", "st.", "jr.", "sr.", "vol.", "no.", "feat.", "ft.", "vs.", "pt.",
                     "op.", "e.g.", "i.e.", "approx.", "mt.", "ave.", "fig.", "inc.", "co.", "ltd."})


def configure(*, library, memory_writer, judge=None) -> None:
    """The factory arms this when the library tools are built (owner-side, with her database and memory)."""
    _state["library"], _state["writer"], _state["judge"] = library, memory_writer, judge


def _sentences(text: str) -> list[str]:
    """Sentences, never split after an abbreviation or an initial ("Dr. Lee", "U.S. flag")."""
    out: list[str] = []
    for piece in re.split(r"(?<=[.!?])\s+", text):
        if not piece.strip():
            continue
        last = out[-1].split()[-1].lower() if out else ""
        if out and (last in _ABBREV or re.fullmatch(r"(?:\w\.)+", last)):
            out[-1] += " " + piece
        else:
            out.append(piece)
    return out


def memory_fact(*, name: str, when, duration: float, reply: str) -> str | None:
    """Her memory of the video, under FACT_LIMIT: her words whole when they fit; else her opening WHOLE sentences,
    marked as continuing, with the rest pointed to in her library. None when not even her first sentence fits."""
    words = " ".join(str(reply or "").split())
    if not words:
        return None
    day = when.strftime("%b %d, %Y").replace(" 0", " ") if hasattr(when, "strftime") else str(when)[:10]
    secs = f"{duration:.0f}-second" if duration < 120 else f"{duration / 60:.0f}-minute"
    head = f"Aerys watched a {secs} video {name or 'someone'} sent her on {day}; what she said about it: \""
    whole = head + words + "\" It's in her video library (recall_video brings it back, with any stills she kept)."
    if len(whole) <= FACT_LIMIT:
        return whole
    tail = " ...\" (her full description is in her video library; recall_video brings it back)."
    taken = ""
    for s in _sentences(words):
        cand = (taken + " " + s).strip()
        if len(head + cand + tail) > FACT_LIMIT:
            break
        taken = cand
    return head + taken + tail if taken else None


def refusal(reply: str) -> str | None:
    """Why her reply can't be stored at all (checked on the WHOLE reply, before either write), or None."""
    from aerys_v2.services.location_guard import location_memory_blocked
    from aerys_v2.services.secret_guard import memory_secret_kind
    from aerys_v2.workers.extraction import _HER_CANT

    kind = memory_secret_kind(reply)
    if kind:
        return f"secret-shaped ({kind})"
    if location_memory_blocked(reply):
        return "a place"
    if _HER_CANT.search(reply):
        return "a claim that she can't do something (D97 I3)"
    return None


def looks_in(messages: list) -> list[dict]:
    """The whole watches this turn KEPT in her library: [{clip_id, url, timeline, frames}], from the tool's own
    messages. Kept is decided by the one-loop receipt (the answer's exact last line), and the clip's id is read from
    that same line: the clip the watch kept, never looked up again by its link (Codex vmem r2 #3)."""
    from langchain_core.messages import AIMessage

    from aerys_v2.service import ONE_LOOP_READ_AND_KEEP, _one_loop_receipts, _one_loop_text

    asked = {}
    for m in messages:
        for tc in (getattr(m, "tool_calls", None) or []):
            if isinstance(tc, dict) and tc.get("id"):
                asked[tc["id"]] = tc
    out, seen = [], set()
    for m in messages:
        if getattr(m, "type", "") != "tool" or getattr(m, "name", None) != "watch_video":
            continue
        tc = asked.get(getattr(m, "tool_call_id", None)) or {}
        url = str((tc.get("args") or {}).get("url") or "").strip()
        if not url or url in seen:
            continue
        call = AIMessage(content="", tool_calls=[{"id": m.tool_call_id, "name": "watch_video", "args": {"url": url}}])
        receipts = _one_loop_receipts([call, m])
        if not receipts or "record" not in set(receipts[0].get("done") or ()):
            continue
        lines = [ln for ln in _one_loop_text(m.content).splitlines() if ln.strip()]
        cid = re.fullmatch(ONE_LOOP_READ_AND_KEEP["watch_video"], lines[-1].strip()) if lines else None
        if cid is None:
            continue
        blocks = m.content if isinstance(m.content, list) else []
        timeline = next((b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"), "")
        frames = [b["source"]["data"] for b in blocks if isinstance(b, dict) and b.get("type") == "image"
                  and isinstance(b.get("source"), dict) and b["source"].get("data")]
        seen.add(url)
        out.append({"clip_id": cid.group(1), "url": url, "timeline": timeline, "frames": frames})
    return out


def after_turn(messages: list, reply: str, identity: dict, *, wait: bool = False) -> threading.Thread | None:
    """Called with a finished one-loop turn's messages and her final reply. Does nothing unless a whole watch was kept.
    The worker runs in a COPY of the turn's context (the location guard reads it). wait=True joins (tests)."""
    if _state["library"] is None or not str(reply or "").strip():
        return None
    looks = looks_in(messages)
    if not looks:
        return None
    seq = next(_seq)
    ctx = contextvars.copy_context()
    t = threading.Thread(target=ctx.run, args=(_keep, looks, str(reply), dict(identity or {}), seq),
                         name="video-memory", daemon=True)
    t.start()
    if wait:
        t.join()
    return t


#: When Jev was unavailable (down, slow, a bad answer): look again after these many seconds, with the same frames,
#: words and revision (side note 12/07: a first watch must not be lost to one outage). A "no" is never retried: the
#: same words would get the same answer. A restart forgets pending retries (logged when they were scheduled).
RETRY_AFTER_S = (120, 900, 3600)


def _retry(look, reply, identity, seq, attempt) -> None:
    ctx = contextvars.copy_context()
    t = threading.Timer(RETRY_AFTER_S[attempt - 1], ctx.run, args=(_keep, [look], reply, identity, seq, attempt))
    t.daemon = True
    t.start()


def _keep(looks, reply, identity, seq, attempt: int = 0) -> None:
    from aerys_v2 import video_library

    library, writer, judge = _state["library"], _state["writer"], _state["judge"]
    who = str(identity.get("user_id") or "")
    if not who:
        log.warning("video memory: NOT KEPT: no caller on the turn; nothing kept")
        return
    why = refusal(reply)
    if why:
        log.warning("video memory: NOT KEPT: her reply was not stored (%s)", why)
        return
    if judge is None:
        log.warning("video memory: NOT KEPT: no judge armed (no TypeSafe key); nothing kept")
        return
    for look in looks:
        cid = look["clip_id"]
        with _guard:
            lock = _locks.setdefault((who, cid), threading.Lock())
        with lock:
            if _applied.get((who, cid), 0) > seq:
                log.info("video memory: %s a newer look was already kept; this older one is dropped", cid)
                continue
            try:     # read under the lock: a look that finished while this one waited may have changed it
                entry = video_library.entry_for(library, person_id=who, clip_id=cid)
            except Exception:
                log.warning("video memory: NOT KEPT: %s couldn't read the entry; nothing changes", cid, exc_info=True)
                continue
            if entry is None:
                log.warning("video memory: NOT KEPT: %s no library entry for this person and clip; nothing kept", cid)
                continue
            earlier = entry["summary"] or None
            verdict = judge(look["frames"], look["timeline"], reply, earlier)
            if verdict is None:
                if attempt < len(RETRY_AFTER_S):
                    log.warning("video memory: %s the judge was unavailable; trying again in %d s (try %d of %d)",
                                cid, RETRY_AFTER_S[attempt], attempt + 2, len(RETRY_AFTER_S) + 1)
                    _retry(look, reply, identity, seq, attempt + 1)
                else:
                    log.warning("video memory: NOT KEPT: %s the judge was unavailable %d times; nothing changes",
                                cid, attempt + 1)
                continue
            if not verdict.keep:
                log.warning("video memory: NOT KEPT: %s the judge kept %s (%s)", cid,
                         "her earlier words" if earlier else "this take out",
                         ", ".join(f"{k}={v:.2f}" for k, v in verdict.scores.items()))
                continue
            try:
                video_library.describe(library, person_id=who, clip_id=cid, summary=reply)
                log.info("video memory: %s her words kept in the library (%d chars)", cid, len(reply))
            except Exception:
                log.warning("video memory: NOT KEPT: %s the library couldn't be written; memory left as it was", cid,
                            exc_info=True)
                continue
            _applied[(who, cid)] = seq
            if writer is None:
                log.warning("video memory: NOT KEPT: %s no memory writer armed (memories or embeddings off); not in memory", cid)
                continue
            _remember(library, writer, who, cid, entry, reply, identity)


def _remember(library, writer, who, cid, entry, reply, identity) -> None:
    from aerys_v2 import video_library
    from aerys_v2.services.location_guard import LOCATION_REFUSAL
    from aerys_v2.state import is_desk_surface

    fact = memory_fact(name=str(identity.get("display_name") or ""), when=entry["first_seen"],
                       duration=entry["duration"], reply=reply)
    if fact is None:
        log.warning("video memory: NOT KEPT: %s her first sentence alone is over %d characters (in memory); the library holds her words, "
                    "no memory written", cid, FACT_LIMIT)
        return
    record = {
        "person_id": who, "fact": fact, "key_label": f"aerys.watched.video_{cid}",
        "privacy_level": "private" if identity.get("privacy_context") == "private" else "public",
        "trust": "assistant", "read": [], "origin": "video_library", "owner_asked": False, "supersede_key": True,
        "source_platform": str(identity.get("platform") or ("desk" if is_desk_surface(identity) else "unknown")),
        "channel": identity.get("channel_id"),
    }
    try:
        action = writer(record)
    except Exception:
        log.warning("video memory: NOT KEPT: %s the memory writer failed; not in memory", cid, exc_info=True)
        return
    if action == LOCATION_REFUSAL:
        log.warning("video memory: NOT KEPT: %s refused by the location guard; not in memory", cid)
        return
    if action in ("skipped", "held"):
        log.warning("video memory: NOT KEPT: %s not kept by the memory checks (%s)", cid, action)
        return
    try:
        video_library.mark_memory_kept(library, person_id=who, clip_id=cid)
    except Exception:
        log.warning("video memory: %s memory written (%s) but not marked in the library", cid, action, exc_info=True)
        return
    log.info("video memory: %s kept in memory (%s)", cid, action)
