"""A video she watched, kept in her ambient memory (#305; owner 12/07 09:42: recall "with and without me reminding her
explicitly (should be a ambient awareness like her other memory features are...)"; 09:59: a guardian judge before her
words are set or replaced; 10:59: "maybe she narrates what she sees internally and that is captured for the memory
logging, while to me she is like you 'seen it Chris, the lights look great etc'").

The forge's timeline has no words for what a video SHOWS (frames are pictures), so right after a whole watch was kept
in her library, watch_video hands the look here (after_watch: clip id, frames, timeline, who) and, off the turn's
thread, this module:
  1. has her own model write a private note of what the video shows (video_note.py), from the same frames;
  2. refuses the note outright when it holds a secret, a place (under the turn's own location context, carried into
     the worker) or a claim that she can't do something (D97 I3): nothing stored, logged without the text;
  3. asks Jev (video_judge.py), shown every frame she saw and the timeline, whether the note describes the video and
     is accurate; on a later look, also whether it is more accurate and at least as detailed than the earlier note (an
     earlier note in the old one-block format, with no gist line, is judged as a first look instead).
     Only a clear yes changes anything;
  4. writes the note as the library entry's summary (recall_video finds the video by what she saw) and one memory of
     hers through the remember writer: key aerys.watched.video_<clip> (reserved for the library in triage_memory),
     "Aerys watched ...", trust assistant, the turn's privacy, origin video_library, superseding only that key.
What she says to him is not stored here: it stays free to be a reaction. It doesn't depend on which turn path ran.

Her model or the judge unavailable: tried again after RETRY_AFTER_S with the same frames; a "no" is never retried;
every miss logs "video memory: NOT KEPT: ...". Ordering: one lock and a revision per (person, clip) in the process,
plus the writer's database advisory lock per (person, key). Nothing here can change or delay the turn.
"""
from __future__ import annotations

import contextvars
import itertools
import logging
import threading

log = logging.getLogger(__name__)

from aerys_v2.tools.remember import FACT_LIMIT  # noqa: E402  -- the store's own limit, not ours
from aerys_v2 import video_judge  # noqa: E402  -- TooLong: Jev's own limit

_state: dict = {"library": None, "writer": None, "judge": None, "narrator": None, "owner": None}
_seq = itertools.count(1)
_locks: dict = {}
_applied: dict = {}
_guard = threading.Lock()

def configure(*, library, memory_writer, judge=None, narrator=None, owner=None) -> None:
    """The factory arms this when the library tools are built (owner-side, with her database and memory). owner:
    owner_person_id (12/14, item 23: a place in a video Chris sent is his to keep; anyone else's stays out)."""
    _state.update(library=library, writer=memory_writer, judge=judge, narrator=narrator, owner=owner)


def _his_own(identity: dict, thread: str, said: str | None) -> bool:
    """The remember tool's test (tools.remember.is_his_own_turn), decided in the turn that watched the video."""
    from aerys_v2.services.household import current
    from aerys_v2.tools.remember import is_his_own_turn

    # Her note on a friend's video is not that friend telling her a place (12/28): his and his household's only, as before.
    who = str((identity or {}).get("user_id") or "")
    if who != str(_state.get("owner") or "") and not current().is_member(who):
        return False
    return is_his_own_turn(identity, _state.get("owner"), thread=thread, said=said)


def memory_fact(*, name: str, when, duration: float, note: str) -> str | None:
    """Her memory of the video: ONLY her note's first LINE, the gist she writes there on its own (12/07 calibration:
    Jev catches a wrong gist or an invented thing, not one small wrong detail, so details never enter the memory that
    comes back on its own; they stay in her library). The gist is a line, never a parsed sentence (Codex vmem r10: a
    quote or an abbreviation could carry a detail across a sentence split). A note without a separate gist line gets
    no memory (None); the library still holds it."""
    lines = [line.strip() for line in str(note or "").splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    day = when.strftime("%b %d, %Y").replace(" 0", " ") if hasattr(when, "strftime") else str(when)[:10]
    secs = f"{duration:.0f}-second" if duration < 120 else f"{duration / 60:.0f}-minute"
    fact = (f"Aerys watched a {secs} video {name or 'someone'} sent her on {day}: \"{lines[0]}\" Her fuller note "
            "and any stills she kept are in her video library (recall_video brings it back).")
    return fact if len(fact) <= FACT_LIMIT else None


def refusal(note: str, *, his_own: bool = False) -> str | None:
    """Why her note can't be stored at all (checked on the WHOLE note, before either write), or None. his_own: the
    video is Chris's own (he sent it, verified), so a place in it may be kept unless it is visibly someone else's."""
    from aerys_v2.services.location_guard import location_memory_blocked
    from aerys_v2.services.secret_guard import memory_secret_kind
    from aerys_v2.workers.extraction import _HER_CANT

    kind = memory_secret_kind(note)
    if kind:
        return f"secret-shaped ({kind})"
    if location_memory_blocked(note, his_own=his_own):
        return "a place"
    if _HER_CANT.search(note):
        return "a claim that she can't do something (D97 I3)"
    return None


def after_watch(*, clip_id: str, frames: list[str], timeline: str, identity: dict, thread: str = "",
                said: str = "", wait: bool = False) -> threading.Thread | None:
    """watch_video calls this right after a whole look was kept in her library. Runs off the turn, in a COPY of the
    turn's context (the location guard reads it). thread and said: the turn's thread id and his words in it, for
    is_his_own_turn (12/14); a caller that leaves them out gets the old place block. wait=True joins (tests)."""
    if _state["library"] is None:
        return None
    seq = next(_seq)
    look = {"clip_id": clip_id, "frames": list(frames), "timeline": str(timeline or ""),
            # 12/14 (item 23): whose turn watched it, decided now, in the turn (retries carry the answer)
            "his_own": _his_own(dict(identity or {}), thread, said)}
    ctx = contextvars.copy_context()
    t = threading.Thread(target=ctx.run, args=(_keep, look, dict(identity or {}), seq), name="video-memory",
                         daemon=True)
    t.start()
    if wait:
        t.join()
    return t


#: When her model or Jev was unavailable (down, slow, a bad answer): try again after these many seconds, with the same
#: frames and revision (a first watch must not be lost to one outage). A "no" is never retried: the same note gets the
#: same answer. A restart forgets pending retries (logged when they were scheduled).
RETRY_AFTER_S = (120, 900, 3600)
#: Fresh notes written at once for a FIRST look when Jev turns one down (12/07, real Jev on his clip: correct notes'
#: accuracy varies run to run, 0.48-0.81, so one refusal is often just that note). Each is new words, judged on its
#: own. If those are turned down too, she writes a fresh one again on the RETRY_AFTER_S schedule (owner 12/07 19:45,
#: "7. ah, still approved": retry rather than give up after two; every kept note still passes the judge). A later look
#: never rewrites (her earlier note stays unless the new one is judged better), except an earlier note in the old
#: one-block format (no gist line), which is judged as a first look (12/07).
FIRST_NOTE_TRIES = 2


def _retry(look, identity, seq, attempt, note, tries) -> None:
    ctx = contextvars.copy_context()
    t = threading.Timer(RETRY_AFTER_S[attempt - 1], ctx.run, args=(_keep, look, identity, seq, attempt, note, tries))
    t.daemon = True
    t.start()


def _unavailable(what, look, identity, seq, attempt, note, tries=1) -> None:
    cid = look["clip_id"]
    if attempt < len(RETRY_AFTER_S):
        log.warning("video memory: %s %s was unavailable; trying again in %d s (try %d of %d)", cid, what,
                    RETRY_AFTER_S[attempt], attempt + 2, len(RETRY_AFTER_S) + 1)
        _retry(look, identity, seq, attempt + 1, note, tries)
    else:
        # the steps are shared with turned-down notes (owner 12/07, 7), so no count of outages is claimed (vmem57 #3)
        log.warning("video memory: NOT KEPT: %s %s was unavailable and the %d retry steps are used up; nothing changes",
                    cid, what, len(RETRY_AFTER_S))


def _keep(look, identity, seq, attempt: int = 0, note: str | None = None, tries: int = 1) -> None:
    """tries = how many notes this look has written so far (carried through outage retries: Codex vmem r9 #1)."""
    from aerys_v2 import video_library

    library, writer, judge, narrator = (_state[k] for k in ("library", "writer", "judge", "narrator"))
    cid = look["clip_id"]
    who = str(identity.get("user_id") or "")
    if not who:
        log.warning("video memory: NOT KEPT: %s no caller on the turn", cid)
        return
    if judge is None or narrator is None:
        log.warning("video memory: NOT KEPT: %s no %s armed", cid, "judge (no TypeSafe key)" if judge is None
                    else "note writer (no chat model)")
        return
    if note is None:
        note = narrator(look["frames"], look["timeline"])
        if note is None:
            _unavailable("her note-writing model", look, identity, seq, attempt, None, tries)   # the count carries (vmem57 #1)
            return
    why = refusal(note, his_own=look.get("his_own") is True)
    if why:
        log.warning("video memory: NOT KEPT: %s her note was not stored (%s)", cid, why)
        return
    with _guard:
        lock = _locks.setdefault((who, cid), threading.Lock())
    with lock:
        if _applied.get((who, cid), 0) > seq:
            log.info("video memory: %s a newer look was already kept; this older one is dropped", cid)
            return
        try:
            entry = video_library.entry_for(library, person_id=who, clip_id=cid)
        except Exception:
            log.warning("video memory: NOT KEPT: %s couldn't read the entry", cid, exc_info=True)
            return
        if entry is None:
            log.warning("video memory: NOT KEPT: %s no library entry for this person and clip", cid)
            return
        earlier = entry["summary"] or None
        if earlier and len([ln for ln in earlier.splitlines() if ln.strip()]) < 2:
            # 12/07: a note from before the gist format (one block, no gist line). Measured: a short gist-first note
            # can never beat a long old note on "at least as detailed" (0.36-0.5), so that old note, and the memory
            # holding its first sentence, could never be replaced. It is judged like a first look instead.
            log.info("video memory: %s the earlier note predates the gist format; judged as a first look", cid)
            earlier = None
        try:
            verdict = judge(look["frames"], look["timeline"], note, earlier)
        except video_judge.TooLong:
            log.warning("video memory: NOT KEPT: %s the video's timeline and frames are more than Jev reads in one look "
                        "(its own limit); her library entry stays", cid)
            return
        while verdict is not None and not verdict.keep and earlier is None and tries < FIRST_NOTE_TRIES:
            log.info("video memory: %s the judge turned down note %d (%s); writing a fresh one", cid, tries,
                     ", ".join(f"{k}={v:.2f}" for k, v in verdict.scores.items()))
            fresh = narrator(look["frames"], look["timeline"])
            tries += 1
            if fresh is None:
                # 12/24: the same outage on her first note is retried; here it used to end the video's memory for good.
                _unavailable("her note-writing model", look, identity, seq, attempt, None, tries)
                return
            why = refusal(fresh, his_own=look.get("his_own") is True)
            if why:
                log.warning("video memory: NOT KEPT: %s the fresh note was not stored (%s)", cid, why)
                return
            note = fresh
            try:
                verdict = judge(look["frames"], look["timeline"], note, earlier)
            except video_judge.TooLong:
                log.warning("video memory: NOT KEPT: %s the timeline is longer than Jev reads in one look", cid)
                return
        if verdict is None:
            _unavailable("the judge", look, identity, seq, attempt, note, tries)
            return
        if not verdict.keep:
            scores = ", ".join(f"{k}={v:.2f}" for k, v in verdict.scores.items())
            if earlier is None and attempt < len(RETRY_AFTER_S):
                log.info("video memory: %s the judge turned down note %d (%s); a fresh note in %d s (retry %d of %d)",
                         cid, tries, scores, RETRY_AFTER_S[attempt], attempt + 1, len(RETRY_AFTER_S))
                _retry(look, identity, seq, attempt + 1, None, tries + 1)    # the next note's number
                return
            log.warning("video memory: NOT KEPT: %s the judge kept %s (%s)", cid,
                        "her earlier note" if earlier else f"all {tries} of her notes out", scores)
            return
        try:
            video_library.describe(library, person_id=who, clip_id=cid, summary=note)
            log.info("video memory: %s her note kept in the library (%d chars)", cid, len(note))
        except Exception:
            log.warning("video memory: NOT KEPT: %s the library couldn't be written; memory left as it was", cid,
                        exc_info=True)
            return
        _applied[(who, cid)] = seq
        if writer is None:
            log.warning("video memory: NOT KEPT: %s no memory writer armed (memories or embeddings off)", cid)
            return
        _remember(library, writer, who, cid, entry, note, identity, his_own=look.get("his_own") is True)


def _remember(library, writer, who, cid, entry, note, identity, *, his_own: bool = False) -> None:
    from aerys_v2 import video_library
    from aerys_v2.services.location_guard import LOCATION_REFUSAL
    from aerys_v2.state import is_desk_surface

    fact = memory_fact(name=str(identity.get("display_name") or ""), when=entry["first_seen"],
                       duration=entry["duration"], note=note)
    if fact is None:
        log.warning("video memory: NOT KEPT: %s no separate gist line within %d characters (in memory); the library holds her note, "
                    "no memory written", cid, FACT_LIMIT)
        return
    record = {
        "person_id": who, "fact": fact, "key_label": f"aerys.watched.video_{cid}",
        # A sealed room is private by membership (as remember and the extractor's seal_rows say).
        # #343: a video watched for a shared place in the house is still house voice, never public-by-origin.
        "privacy_level": "private" if (identity.get("privacy_context") == "private"
                                       or identity.get("sealed_room")
                                       or identity.get("house_place") == "shared") else "public",
        "trust": "assistant", "read": [], "origin": "video_library", "owner_asked": False, "supersede_key": True,
        "his_own": his_own,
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
