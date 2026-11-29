"""While he was out: what her desktop may show when someone sits down at his desk again.

Her desktop knows the office was empty and is occupied again (the room's own sensor: it cannot tell who
walked in). So what this hands over is only what was already said ALOUD in the house while the room was
empty, and plain counts:

    lines       what she said aloud on her own since then (a finished job, a check she set herself, a
                follow-up, a note from Kael, a storm heads-up), newest first: the words the room heard,
                clipped. Never the text that followed them, never anything that went to him as text only,
                never a greeting.
    waiting     how many things she still has to tell him (held for the night, a meeting, company)
    approvals   how many approval buttons wait for his tap (the count, never what they are for)

Nothing is shown while he has company set. Read-only: nothing here changes when or whether anything is
delivered. The list is the house's, labelled as that on the desktop; none of it is written by her for
this card (the owner, 2026-11-29: "I want to talk to her, not a sub routine").
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")
#: What she says aloud on her own that belongs on the card, and what the card calls each.
SHOWN = {"home-job": "job", "wakeup": "check", "follow-up": "follow-up", "check-in": "follow-up",
         "kael_note": "Kael", "storm_watch": "weather"}
MAX_LINES = 5
LINE_CHARS = 160
#: However long the desktop says the room was empty, nothing older than this is looked at.
MAX_AWAY = timedelta(hours=24)
EMPTY = {"lines": [], "waiting": 0, "approvals": 0, "away_s": 0}


def clip_line(text, limit: int = LINE_CHARS) -> str:
    flat = " ".join(str(text or "").split())
    if len(flat) <= limit:
        return flat
    cut = flat.rfind(" ", 0, limit)
    return flat[: cut if cut > limit // 2 else limit].rstrip(" ,;:") + "…"


def since_from(seconds_ago, now: datetime) -> datetime:
    """When the room emptied, from what the desktop says (seconds ago), never further back than MAX_AWAY
    and never in the future. Anything unreadable is "just now": nothing is shown."""
    try:
        ago = float(seconds_ago)
    except (TypeError, ValueError):
        return now
    if not (ago == ago) or ago <= 0:                 # NaN or not in the past
        return now
    return now - min(timedelta(seconds=ago), MAX_AWAY)


def summary(rows, waiting: int, approvals: int, company: bool, since: datetime, now: datetime) -> dict:
    """The card's contents from what was read. rows: (source, headline, when it was said aloud)."""
    if company:
        return dict(EMPTY)
    lines = []
    for source, headline, said_at in sorted(rows, key=lambda r: r[2], reverse=True):
        kind, text = SHOWN.get(str(source)), clip_line(headline)
        if kind is None or not text or said_at is None or said_at < since:
            continue
        lines.append({"kind": kind, "at": said_at.astimezone(EASTERN).strftime("%-I:%M %p"), "text": text})
        if len(lines) == MAX_LINES:
            break
    return {"lines": lines, "waiting": max(0, int(waiting)), "approvals": max(0, int(approvals)),
            "away_s": max(0, int((now - since).total_seconds()))}


class PostgresAwaySource:
    """Reads the reach-out desk's record, his delivery settings and the approvals. One short connection."""

    def __init__(self, database_url: str, approver: Callable[[], int | None] | None = None, connect=None):
        self.database_url, self.approver, self._connect_with = database_url, approver, connect

    def _connect(self):
        if self._connect_with is not None:
            return self._connect_with()
        import psycopg

        return psycopg.connect(self.database_url, connect_timeout=5, options="-c statement_timeout=5000")

    def read(self, since: datetime, now: datetime) -> dict:
        approver = ""
        if self.approver is not None:
            try:
                approver = str(self.approver() or "")
            except Exception:
                approver = ""
        with self._connect() as conn:
            prefs = conn.execute("SELECT company_until FROM v2_reach_prefs ORDER BY updated_at DESC LIMIT 1").fetchone()
            company = bool(prefs and prefs[0] is not None and prefs[0] > now)
            if company:
                return summary([], 0, 0, True, since, now)
            # Said ALOUD (spoken_at), on her own, since the room emptied. A row that went as text only has no
            # spoken_at; text_only is checked too, so nothing meant for his eyes alone can reach a monitor.
            rows = conn.execute(
                "SELECT source, headline, spoken_at FROM v2_reachouts WHERE status = 'sent' AND spoken_at >= %s "
                "AND NOT text_only AND source = ANY(%s) ORDER BY spoken_at DESC LIMIT %s",
                (since, sorted(SHOWN), MAX_LINES * 2)).fetchall()
            waiting = conn.execute(
                "SELECT count(*) FROM v2_reachouts WHERE status = 'queued' "
                "AND (expires_at IS NULL OR expires_at > %s)", (now,)).fetchone()[0]
            approvals = conn.execute(
                "SELECT count(*) FROM v2_approvals WHERE status = 'pending' AND expires_at > %s "
                "AND (approvers IS NULL OR %s = ANY(approvers))", (now, approver)).fetchone()[0]
        return summary(rows, waiting, approvals, False, since, now)


def away_for(settings, *, clock: Callable[[], datetime] | None = None) -> Callable[[object], dict] | None:
    """What the desk door's /desk/away answers with: fn(seconds_ago) -> the card's contents. None without
    a database. It never raises: anything that goes wrong is an empty card."""
    if not getattr(settings, "database_url", None):
        return None
    from aerys_v2.approvals import owner_id_for

    source = PostgresAwaySource(settings.database_url, approver=owner_id_for(settings))
    clock = clock or (lambda: datetime.now(timezone.utc))

    def away(seconds_ago) -> dict:
        now = clock()
        try:
            return source.read(since_from(seconds_ago, now), now)
        except Exception as e:
            log.warning("desk away: couldn't read what happened (%s); an empty card", type(e).__name__)
            return dict(EMPTY)

    return away
