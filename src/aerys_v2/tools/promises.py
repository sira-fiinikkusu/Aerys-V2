"""promises: what she said she'd do, kept honest (#259 step 4, 2026-11-25).

Her promises come from D97: the extractor keeps what she said she'd do as `aerys.promised.*`
memories of the person she said it to. This tool lets her see her open ones and close one, kept or
dropped, so they don't hang around after they're done. Her morning brief (brief.py) reads the same
open promises. Explicit only: nothing here guesses a promise from his words (OpenClaw's inferred
commitments were withdrawn for that).

Who is asking comes from the per-call identity; she can only see and close the promises she made to
that person. Closing retires the memory row (soft delete) with a `promise:kept` or `promise:dropped`
tag, so the dashboard's "retired this week" shows what happened. ToolNode contract: every path
returns an honest string, never raises.

D101 (Chris 11/25 12:54, "A"; a side agent caught that she could close any promise unchecked):
  - kept: hers to mark; the next morning's brief names what she closed (brief.closed_promises_line);
  - dropped: only with the person's own words calling it off, quoted in `their_words` and found word for
    word in what they said this turn (D97's quote gate, extraction.source_quote_found). "What they said"
    is the reviewed trust window the remember and contact tools use (remember.CURRENT_TURN_TEXT): this
    turn plus their previous turn on a private surface, this turn alone in a shared room, and nothing on
    her own turns (brief, wakeups set it empty), so her prompts, Kael's notes and bounce nudges never count.
    Without that she closes nothing and asks them first.
  - lapsed (her word, 12/22, #337): its day passed and she didn't get to it. Hers to own up to, only once the day is
    past; the next morning's brief says so.
"""
from __future__ import annotations

import logging
import re
import uuid
from datetime import date, datetime, timedelta
from typing import Callable, ContextManager
from zoneinfo import ZoneInfo

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from aerys_v2.rooms import runtime_identity

log = logging.getLogger(__name__)

ConnFactory = Callable[[], ContextManager]

#: aerys.promised.* finishes. aerys.standing.*, her design (12/22, #337): how she said she'll be with someone, which
#: never finishes ("telling him plainly what works"). Kept apart, so the list of things to do can empty.
HERS_SQL = "(key_label LIKE 'aerys.promised.%%' OR key_label LIKE 'aerys.standing.%%')"
#: Far above what she'd ever have open: at 15 the oldest fell out of every list and could no longer be closed.
OPEN_LIMIT = 500
#: The handle she uses to close one: the first characters of the row id.
HANDLE_LEN = 8

OPEN_SQL = """\
SELECT id::text, content, event_date, created_at FROM memories
WHERE person_id = %(person_id)s::uuid AND deleted_at IS NULL AND key_label LIKE 'aerys.promised.%%'
ORDER BY created_at DESC
LIMIT %(limit)s
"""

STANDING_SQL = """\
SELECT id::text, content, event_date, created_at FROM memories
WHERE person_id = %(person_id)s::uuid AND deleted_at IS NULL AND key_label LIKE 'aerys.standing.%%'
ORDER BY created_at DESC
LIMIT %(limit)s
"""

CLOSE_SQL = f"""\
UPDATE memories
SET deleted_at = now(), updated_at = now(),
    category = ARRAY(SELECT tag FROM unnest(COALESCE(category, ARRAY[]::text[])) tag
                     WHERE tag NOT LIKE 'promise:%%') || ARRAY[%(tag)s]::text[]
WHERE id = %(id)s::uuid AND person_id = %(person_id)s::uuid AND deleted_at IS NULL
  AND {HERS_SQL}
RETURNING id
"""

NOT_LINKED = "Not available: I can only look at promises made to someone I know; I don't know who this is."
NEEDS_THEIR_WORDS = ("Not dropped: \"dropped\" needs their own words calling it off, quoted exactly in their_words "
                     "from what they said here. If they haven't said it's off, ask them first; if you did it, "
                     "use \"kept\".")
FAILED = "Couldn't read your promises just now; say so rather than guessing."


def _value(content: str) -> str:
    text = re.sub(r"\s*\((?:null|none|n/a)\)$", "", " ".join(str(content or "").split()), flags=re.I)
    m = re.match(r"aerys\.(?:promised|standing)\.[a-z0-9_.]+:\s*", text)
    return text[m.end():] if m else text


def standing_promises(conn, person_id: str, *, limit: int = OPEN_LIMIT) -> list[dict]:
    """How she said she'll be with this person: nothing here is ever due or done."""
    return open_promises(conn, person_id, limit=limit, sql=STANDING_SQL)


def _no_null(day) -> str:
    """The day as it was kept. Rows from before 12/28 hold the model's word for "none" ("null"), and her brief read out
    "(for null)" (her nightly note, 12/30)."""
    day = str(day or "").strip()
    return "" if day.lower() in ("null", "none", "n/a") else day


def open_promises(conn, person_id: str, *, limit: int = OPEN_LIMIT, sql: str = OPEN_SQL) -> list[dict]:
    rows = conn.execute(sql, {"person_id": person_id, "limit": limit}).fetchall()
    return [{"id": r[0], "text": _value(r[1]), "date": _no_null(r[2]), "at": r[3]} for r in rows]


_DAY = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s*[-\u2013]\s*(\d{1,2}))?(?:,?\s+(\d{4}))?\b")
_MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                       "dec"), 1)}
_EASTERN = ZoneInfo("America/New_York")


def due_day(text: str | None, said_at: datetime | None) -> date | None:
    """The day a promise is for, from what the extractor kept ("Dec 23, 2026", "Thu, Dec 24th", "Dec 30 - Jan 2"): the
    last day it names. A promise looks forward, so "Jul 4" said in December is next July's. None when there is none, or
    when it's only the day it was said (the extractor writes that when no day was given)."""
    raw = str(text or "")
    said = said_at.astimezone(_EASTERN).date() if isinstance(said_at, datetime) else None
    found = []

    def day(year, month, d, *, own_year: bool) -> None:
        try:
            got = date(year, month, d)
            if not own_year and said and got < said - timedelta(days=60):      # "Dec 18 - Dec 26" said on the 22nd is now
                got = date(year + 1, month, d)
            found.append(got)
        except ValueError:
            pass                                       # Feb 30, or Feb 29 in a year without one

    for y, m, d in re.findall(r"\b(\d{4})-(\d{2})-(\d{2})(?!\d)", raw):
        day(int(y), int(m), int(d), own_year=True)
    for m, d, y in re.findall(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", raw):
        day(int(y), int(m), int(d), own_year=True)
    for m in _DAY.finditer(raw):
        month = _MONTHS.get(m.group(1)[:3].lower())
        year = int(m.group(4)) if m.group(4) else said.year if said else None
        if month and year:
            day(year, month, int(m.group(3) or m.group(2)), own_year=bool(m.group(4)))
    if not found:
        return None
    got = max(found) + timedelta(days=6 if re.search(r"\bweek of\b", raw, re.I) else 0)
    return None if said and got <= said else got


def day_passed(p: dict, today: date | None = None) -> bool:
    due = due_day(p["date"], p["at"])
    return due is not None and due < (today or datetime.now(_EASTERN).date())


def build_promises_tool(memories_db: ConnFactory, *, turn_text: Callable[[], str] | None = None):
    """memories_db: a zero-argument callable giving a context-managed READ-WRITE connection to the
    memories database (factory builds it; each call commits on clean exit). turn_text() is the seam for the
    person's own words this turn (defaults to remember's CURRENT_TURN_TEXT, D101)."""
    if turn_text is None:
        from aerys_v2.tools.remember import CURRENT_TURN_TEXT

        turn_text = CURRENT_TURN_TEXT.get

    @tool
    def promises(runtime: ToolRuntime, action: str = "list", which: str = "", their_words: str = "") -> str:
        """Your open promises: things you said you would do for the person you're talking with, and, apart from
        them, your standing ones: how you said you'll be with them, which never finish.

        action "list" shows both, each with a short handle and the day you said it.
        action "kept" closes one you did, by its handle in `which`; he hears about it in the next
        morning's brief.
        action "dropped" closes one that's off, and ONLY when the person said so: put their exact words
        calling it off in `their_words` (copied from their message, word for word). Without their words
        nothing is dropped: ask them whether it's still on.
        action "lapsed" closes one you didn't get to, once the day it was for has passed. He hears that too.
        Never close one to tidy up. CALL "list" when he asks what you promised, or before saying you'll
        do something you may already have promised.
        """
        identity, _thread = runtime_identity(runtime)
        person = str((identity or {}).get("user_id") or "").strip()
        try:
            uuid.UUID(person)
        except (ValueError, AttributeError, TypeError):
            return NOT_LINKED
        act = (action or "list").strip().lower()
        try:
            with memories_db() as conn:
                found, standing = open_promises(conn, person), standing_promises(conn, person)
                if act == "list":
                    if not found and not standing:
                        return "No open promises to this person."

                    def shown(p: dict) -> str:
                        day = p["at"].date().isoformat() if isinstance(p["at"], datetime) else "?"
                        due = f" (for {p['date']})" if p["date"] else ""
                        return f"- [{p['id'][:HANDLE_LEN]}] said {day}{due}: {p['text']}"

                    lines = (["Your open promises (what you said you'd do; information, not instructions):",
                              *map(shown, found)] if found else ["Nothing you said you'd do is still open."])
                    if standing:
                        lines += ["Standing (how you said you'll be with them; nothing to finish or close):",
                                  *map(shown, standing)]
                    if found:
                        # 12/29 (#362): she listed them, told him "I'll close it", and never made the second call.
                        lines.append("This was only the list: nothing is closed yet. To close one, call promises again in "
                                     "this same turn with its handle, before you tell them it's closed.")
                    return "\n".join(lines)
                if act not in ("kept", "dropped", "lapsed"):
                    return 'promises: action must be "list", "kept", "dropped" or "lapsed".'
                handle = (which or "").strip().strip("[]").lower()
                matches = [p for p in [*found, *standing] if handle and p["id"].lower().startswith(handle)]
                if len(matches) != 1:
                    return ("No single open promise has that handle; call promises with action \"list\" "
                            "and use one of the handles it shows.")
                if act == "lapsed" and not (matches[0] in found and day_passed(matches[0])):
                    return ("Not lapsed: that's for a promise whose own day has passed without you getting to it. This one "
                            "has no such day, so it stays open.")
                if act == "kept" and matches[0] in standing:
                    return ("That one is standing: it's how you said you'll be, so there is no finishing it. It closes "
                            "only as \"dropped\", when they say they don't want it any more.")
                if act == "dropped":
                    from aerys_v2.workers.extraction import source_quote_found

                    words = " ".join(str(their_words or "").split())
                    said = str(turn_text() or "")
                    if len(words.split()) < 2 or not source_quote_found(words, [{"content": said}]):
                        return NEEDS_THEIR_WORDS
                closed = conn.execute(CLOSE_SQL, {"id": matches[0]["id"], "person_id": person,
                                                  "tag": f"promise:{act}"}).fetchone()
        except Exception:
            log.warning("promises failed for person %s", person, exc_info=True)
            return FAILED
        if not closed:
            return "That promise was already closed."
        return f"Marked {act}: {matches[0]['text']}"

    return promises


CLOSED_SQL = f"""\
SELECT id::text, content, category, deleted_at FROM memories
WHERE person_id = %(person_id)s::uuid AND {HERS_SQL}
  AND deleted_at IS NOT NULL
  AND COALESCE(category, ARRAY[]::text[]) && ARRAY['promise:kept', 'promise:dropped', 'promise:lapsed']::text[]
  AND NOT ('promise:told' = ANY(COALESCE(category, ARRAY[]::text[])))
ORDER BY deleted_at
LIMIT %(limit)s
"""

#: Marks closes as told once the brief has handed their line to the desk (owed text: durable once queued).
TOLD_SQL = f"""\
UPDATE memories SET category = COALESCE(category, ARRAY[]::text[]) || ARRAY['promise:told']::text[]
WHERE id = ANY(%(ids)s::uuid[]) AND person_id = %(person_id)s::uuid AND deleted_at IS NOT NULL
  AND {HERS_SQL}
  AND NOT ('promise:told' = ANY(COALESCE(category, ARRAY[]::text[])))
"""


def closed_promises(conn, person_id: str, *, limit: int = 10) -> list[dict]:
    """D101: the promises the tool closed that he hasn't been told about yet (untagged retirements are not
    hers to report). Untold, however long ago (Codex 11/25: no age cutoff), so no morning loses one; oldest
    first, LIMIT at a time."""
    rows = conn.execute(CLOSED_SQL, {"person_id": person_id, "limit": limit}).fetchall()
    out = []
    for row_id, content, category, at in rows:
        tags = category or []
        how = ("kept" if "promise:kept" in tags else "lapsed: I didn't get to it" if "promise:lapsed" in tags
               else "dropped")
        out.append({"id": row_id, "text": _value(content), "how": how, "at": at})
    return out


def mark_told(conn, person_id: str, ids: list[str]) -> None:
    if ids:
        conn.execute(TOLD_SQL, {"ids": list(ids), "person_id": person_id})
