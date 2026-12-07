"""A video she watched, kept in her ambient memory (#305 step 2; owner 12/07 09:42: "All that matters is that she can
recall that with and without me reminding her explicitly (should be a ambient awareness like her other memory features
are...)").

The forge's timeline has no words for what a video SHOWS (frames are pictures, the text is speech, sounds and cuts), so
the only words for it are hers: her reply after the watch. After a turn in which a whole watch was kept in her library,
this module (1) stores that reply as the entry's summary, so recall_video finds the video by what she saw, and (2)
writes ONE memory per person and video through the same writer her remember tool uses (embedding, dedup, provenance,
the location guard), so her per-turn recall can bring the video up with no prompting. The key is fixed per video, and the
record asks the writer to supersede it (aerys.* keys otherwise add up): so a later whole look REPLACES her earlier
words. That is the correction path for a video she got wrong: she looks again (or is asked to),
and the memory follows what she says then (side note 12/07: a wrong first description must not stick). The memory is hers:
key aerys.watched.video_<clip id>, content "Aerys watched ...", trust assistant, the turn's privacy, origin video_library.

Two databases, no shared transaction: each half is idempotent (the summary is a plain overwrite; the memory is one row
per fixed key, superseded by the writer on each write; memory_kept_at records the last write) and each reports on its own in
the log. Nothing here can
change the turn: it runs after the reply, off the turn's thread, and a failure is logged, never raised.
"""
from __future__ import annotations

import logging
import re
import threading

log = logging.getLogger(__name__)

#: The memory store's own limit (tools/remember.FACT_LIMIT: the portable embedder's window). Not ours to raise.
from aerys_v2.tools.remember import FACT_LIMIT  # noqa: E402

_state: dict = {"library": None, "writer": None}


def configure(*, library, memory_writer) -> None:
    """The factory arms this when the library tools are built (owner-side, with her database and memory)."""
    _state["library"], _state["writer"] = library, memory_writer


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def memory_fact(*, name: str, when, duration: float, reply: str) -> str | None:
    """Her memory of the video, under FACT_LIMIT: her words whole when they fit; else her opening WHOLE sentences,
    marked as continuing, with the rest pointed to in her library (never cut mid-sentence, never silently).
    None when not even her first sentence fits (then the library entry alone holds her words)."""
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


def after_turn(receipts: list[dict], reply: str, identity: dict, *, wait: bool = False) -> threading.Thread | None:
    """Called with a finished turn's receipts and her final reply. Does nothing unless a watch_video call completed
    its record half (the entry was written). Runs on its own thread (wait=True joins it, for tests)."""
    library, writer = _state["library"], _state["writer"]
    links = [str((r.get("args") or {}).get("url") or "").strip() for r in receipts
             if r.get("name") == "watch_video" and "record" in set(r.get("done") or ())]
    links = [u for u in dict.fromkeys(links) if u]
    if library is None or not links or not str(reply or "").strip():
        return None
    t = threading.Thread(target=_keep, args=(library, writer, links, str(reply), dict(identity or {})),
                         name="video-memory", daemon=True)
    t.start()
    if wait:
        t.join()
    return t


def _keep(library, writer, links, reply, identity) -> None:
    from aerys_v2 import video_library

    who = str(identity.get("user_id") or "")
    if not who:
        log.warning("video memory: no caller on the turn; nothing kept")
        return
    for link in links:
        try:
            entry = video_library.entry_for_link(library, person_id=who, link=link)
        except Exception:
            log.warning("video memory: couldn't read the library entry", exc_info=True)
            continue
        if entry is None:
            log.warning("video memory: no library entry for this person's watched link; nothing kept")
            continue
        cid = entry["clip_id"]
        try:
            video_library.describe(library, person_id=who, clip_id=cid, summary=reply)
            log.info("video memory: %s summary kept (%d chars)", cid, len(reply))
        except Exception:
            log.warning("video memory: %s summary couldn't be written", cid, exc_info=True)
        if writer is None:
            log.warning("video memory: %s no memory writer armed (memories or embeddings off); not in memory", cid)
            continue
        _remember(library, writer, who, cid, entry, reply, identity)


def _remember(library, writer, who, cid, entry, reply, identity) -> None:
    from aerys_v2 import video_library
    from aerys_v2.services.location_guard import LOCATION_REFUSAL
    from aerys_v2.services.secret_guard import memory_secret_kind
    from aerys_v2.state import is_desk_surface

    fact = memory_fact(name=str(identity.get("display_name") or ""), when=entry["first_seen"],
                       duration=entry["duration"], reply=reply)
    if fact is None:
        log.warning("video memory: %s her first sentence alone is over %d characters; the library holds her words, "
                    "no memory written", cid, FACT_LIMIT)
        return
    kind = memory_secret_kind(fact)
    if kind:
        log.warning("video memory: %s refused, secret-shaped (%s); not in memory", cid, kind)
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
        log.warning("video memory: %s the memory writer failed; not in memory", cid, exc_info=True)
        return
    if action == LOCATION_REFUSAL:
        log.warning("video memory: %s refused by the location guard; not in memory", cid)
        return
    if action in ("skipped", "held"):
        log.warning("video memory: %s not kept by the memory checks (%s)", cid, action)
        return
    try:
        video_library.mark_memory_kept(library, person_id=who, clip_id=cid)
    except Exception:
        log.warning("video memory: %s memory written (%s) but couldn't be marked; a rewatch may try again "
                    "(dedup catches it)", cid, action, exc_info=True)
        return
    log.info("video memory: %s kept in memory (%s)", cid, action)
