"""What he and she said lately, for the turns of hers that start from a blank page (owner 1/1).

Her morning brief, the evening heads-up, the welcome home and the morning note are turns on a clean thread: the calendar, the weather
and what came in, and nothing of their conversation. On 12/31 at 19:39 she told him she'd leave two work meetings out of his day off; at
11:12 the next morning the brief named them ("something tells me this morning note isnt exactly in her control"). It wasn't.

Only his own private turns with her (voice, Discord, Telegram), since noon of the day before, newest kept, each side cut short. It is
there so that what they agreed counts, not to be told again.

python -m aerys_v2.recent_talk     prints it (the morning note's script puts it under its words)."""
from __future__ import annotations

import logging
import threading
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")
#: The newest FULL turns at full length, the older ones of the window as their gist: a chatty evening must not push out what was
#: settled before it.
TURNS, FULL, HIS, HERS, GIST, ALL = 90, 30, 300, 260, 110, 16000
BUDGET_S = 6.0                   # he may be standing in the room; a connection that dies in the middle must not hold her
SQL = """SELECT created_at, input_text, emitted_reply, raw_reply, channel, classifier_intent, degraded FROM v2_turns
WHERE person_id = %(owner)s AND thread_id = %(thread)s AND channel = ANY(%(channels)s) AND sealed_room IS NULL
  AND created_at > %(since)s AND created_at <= %(now)s AND guard_verdict IS DISTINCT FROM 'portable_untrusted'
  AND NOT COALESCE(degraded, '[]'::jsonb) @> '["voice_owner_assumed"]'::jsonb
  AND NOT COALESCE(degraded, '[]'::jsonb) @> '["voice_unplaced"]'::jsonb
  AND NOT COALESCE(degraded, '[]'::jsonb) @> '["dropped_unaddressed"]'::jsonb
  AND input_text IS NOT NULL AND btrim(input_text) <> ''
ORDER BY created_at DESC LIMIT %(most)s"""
#: Stands ABOVE the facts: what follows them is marked as information that is never an instruction.
LEAD = ("At the very end stands what he and you said to each other since yesterday. It is there so that what you two settled counts: "
        "leave out what he told you he isn't doing or doesn't want to hear, go by a change he told you of even when the calendar "
        "still shows the old state, and keep what you said you'd do. It isn't news: don't retell it, and say nothing private from it.")
HEAD = "What he and you said since yesterday, oldest first:"


def since(now: datetime) -> datetime:
    """Noon of the day before, in the house's time."""
    day = now.astimezone(EASTERN).date() - timedelta(days=1)
    return datetime.combine(day, time(12), tzinfo=EASTERN).astimezone(timezone.utc)


def _short(text, most: int) -> str:
    out = " ".join(str(text or "").split())
    return out if len(out) <= most else out[:most].rsplit(" ", 1)[0] + "…"


def told(rows, now: datetime) -> str:
    """ROWS newest first: (when, his words, hers). The newest are kept when it gets long."""
    from aerys_v2.channels.own_words import own_words

    lines, used, today = [], 0, now.astimezone(EASTERN).date()
    for n, (when, his, hers) in enumerate(rows):
        his = own_words(his).strip()                 # his own words, not what he forwarded or quoted
        if not his:
            continue
        at = when.astimezone(EASTERN)
        stamp = at.strftime("%I:%M %p").lstrip("0") + ("" if at.date() == today else " yesterday")
        part = f"- {stamp}, he: {_short(his, HIS if n < FULL else GIST)}"
        if str(hers or "").strip():
            part += f"\n  you: {_short(hers, HERS if n < FULL else GIST)}"
        if used + len(part) > ALL:
            break
        lines.append(part)
        used += len(part)
    return "\n".join([HEAD, *reversed(lines)]) if lines else ""


def recent_talk(settings, now: datetime | None = None) -> str:
    """The block, or "" when there is nothing or it can't be read in time: the brief then goes as it always did."""
    now, url, owner = now or datetime.now(timezone.utc), getattr(settings, "database_url", None), getattr(settings, "owner_person_id", None)
    if not url or owner is None:
        return ""
    box: dict = {}

    def work() -> None:
        try:
            import psycopg

            from aerys_v2.welcome import TOLD_CHANNELS, how_it_ended

            with psycopg.connect(url, connect_timeout=5, options="-c statement_timeout=5000") as conn:
                conn.read_only = True
                rows = conn.execute(SQL, {"owner": str(owner), "thread": f"person:{owner}", "channels": list(TOLD_CHANNELS),
                                          "since": since(now), "now": now, "most": TURNS}).fetchall()
            # how_it_ended: by voice her first line is often only "One second"; the promise is in the answer after it
            box["text"] = told([(when, his, how_it_ended(*hers)) for when, his, *hers in rows], now)
        except Exception as e:  # noqa: BLE001
            box["err"] = type(e).__name__

    worker = threading.Thread(target=work, daemon=True, name="recent-talk")
    worker.start()
    worker.join(BUDGET_S)
    if "text" not in box:
        log.warning("recent talk: couldn't be read (%s); going without it", box.get("err") or "took too long")
    return box.get("text", "")


if __name__ == "__main__":
    from aerys_v2.config import Settings

    print(recent_talk(Settings()))
