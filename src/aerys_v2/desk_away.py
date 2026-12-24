"""While he was out: what her desktop shows when he is back at his desk.

Who is back is decided here, in her brain, not on the desktop (the owner, 2026-11-29: "why not just make
it follow the same welcome home that she's been doing over voice? she see's my phone's presence in the
office"). The office's motion sensor cannot tell him from a cat; his phone's settled room can. So a small
watcher reads that room (presence_settled_entity, the signal his welcome home uses), and when it comes
back to the office after long enough elsewhere, it sends the card to the desktop's listener itself, as
the job lights are sent. The desktop asks for nothing and its key reads nothing.

The card is still on a monitor others can see, so it holds only what was already said ALOUD in the house
while he was elsewhere, and plain counts:

    lines       what she said aloud on her own since then (a finished job, a check she set herself, a
                follow-up, a note from Kael, a storm heads-up, her evening heads-up (the owner 2026-12-02:
                "could this potentially be included on the catch up while you were gone")), newest first: the words the room heard,
                clipped. Never the text that followed them, never anything that went to him as text only,
                never a greeting.
    waiting     how many things she still has to tell him (held for the night, a meeting, company), never
                her welcome-home hello, which is about to be said
    approvals   how many approval buttons wait for his tap (the count, never what they are for)

Nothing is shown while he has company set. Read-only: nothing here changes when or whether anything is
delivered. The list is the house's, labelled as that on the desktop; none of it is written by her for
this card (the owner, 2026-11-29: "I want to talk to her, not a sub routine").
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")
#: What she says aloud on her own that belongs on the card, and what the card calls each.
SHOWN = {"home-job": "job", "wakeup": "check", "follow-up": "follow-up", "check-in": "follow-up",
         "kael_note": "Kael", "storm_watch": "weather", "evening": "heads-up"}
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


def summary(rows, waiting: int, approvals: int, company: bool, since: datetime, now: datetime) -> dict:
    """The card's contents from what was read. rows: (source, headline, when it was said aloud)."""
    if company:
        return dict(EMPTY)
    from aerys_v2.service import strip_emotion_tags
    from aerys_v2.spoken import spoken

    lines = []
    said = [r for r in rows if r[2] is not None]
    for source, headline, said_at in sorted(said, key=lambda r: r[2], reverse=True):
        # What the room HEARD: her words as the speaker said them (a link's address is never spoken).
        kind, text = SHOWN.get(str(source)), clip_line(strip_emotion_tags(spoken(str(headline or ""))))   # voice tags never reach a screen
        if kind is None or not text or said_at < since:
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
            prefs = conn.execute("SELECT company_until FROM v2_reach_prefs WHERE id = 1").fetchone()
            company = bool(prefs and prefs[0] is not None and prefs[0] > now)
            if company:
                return summary([], 0, 0, True, since, now)
            # Said ALOUD on a speaker in a ROOM of the house, on her own, since he left his desk. The desk also
            # counts a line "spoken" when it went to his phone or a note display (surface 'device:...'): the
            # house did not hear those, so only 'room:' rows are read. text_only is checked too, so nothing
            # meant for his eyes alone can reach a monitor.
            rows = conn.execute(
                "SELECT source, headline, spoken_at FROM v2_reachouts WHERE status = 'sent' AND spoken_at >= %s "
                "AND surface LIKE 'room:%%' AND NOT text_only AND source = ANY(%s) ORDER BY spoken_at DESC LIMIT %s",
                (since, sorted(SHOWN), MAX_LINES * 2)).fetchall()
            # Her welcome-home hello is queued for the seconds before she says it, just as this is read
            # (12/12 13:41: the card said one thing was held, and nothing was).
            waiting = conn.execute(
                "SELECT count(*) FROM v2_reachouts WHERE status = 'queued' AND source <> 'welcome' "
                "AND (expires_at IS NULL OR expires_at > %s)", (now,)).fetchone()[0]
            approvals = conn.execute(
                "SELECT count(*) FROM v2_approvals WHERE status = 'pending' AND expires_at > %s "
                "AND (approvers IS NULL OR %s = ANY(approvers))", (now, approver)).fetchone()[0]
        return summary(rows, waiting, approvals, False, since, now)


class DeskReturn:
    """tick() reads which room his phone has settled in and, when that is the desk's room again after at
    least `away` elsewhere, reads what happened since he left it and posts the card. Nothing is posted
    for a card with nothing on it. A read or a post that fails changes nothing and is tried next tick.

    When he left is the moment the settled room stopped being the desk's room: seen happen, or, when
    this process started with him already elsewhere, Home Assistant's own time of that change. A short
    trip (shorter than `away`) is no absence and is forgotten when he is back."""

    def __init__(self, url: str, room_reader: Callable[[], tuple], summary_reader: Callable[[datetime, datetime], dict], *,
                 room: str = "office", away: timedelta = timedelta(minutes=15),
                 post: Callable[[str, dict], None] | None = None, clock: Callable[[], datetime] | None = None,
                 tick_s: float = 15.0):
        self.url, self.read_room, self.read_summary = url, room_reader, summary_reader
        self.room, self.away, self.tick_s = str(room).strip().lower(), away, tick_s
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._post = post or self._http_post
        self._client = None
        self.left_at: datetime | None = None        # when he left the desk's room; None = he is there, or unknown
        self._owed: tuple | None = None             # (since, card) read but not yet taken by the desktop
        self._stop = threading.Event()

    def _http_post(self, url: str, body: dict) -> None:
        if self._client is None:
            import httpx

            self._client = httpx.Client(timeout=2.0)
        self._client.post(url, json=body).raise_for_status()

    def tick(self) -> str:
        """"there", "away", "back: nothing to show", "back: sent" or "failed"."""
        now = self.clock()
        try:
            room, changed = self.read_room()
        except Exception as e:
            log.debug("desk return: couldn't read his room (%s)", type(e).__name__)
            return "failed"
        room = str(room or "").strip().lower()
        if room in ("", "unknown", "unavailable"):
            return "failed"                         # the house doesn't know: nothing is decided on a guess
        if room != self.room:
            if self.left_at is None:
                # Seen leaving just now, or already elsewhere when this started: then the house's own
                # time of the change, never later than now.
                self.left_at = min(changed, now) if isinstance(changed, datetime) else now
            self._owed = None
            return "away"
        if self.left_at is None and self._owed is None:
            return "there"
        if self._owed is None:
            since, self.left_at = self.left_at, None
            if now - since < self.away:
                return "there"                      # a short trip is no absence
            try:
                card = self.read_summary(max(since, now - MAX_AWAY), now)
            except Exception as e:
                log.warning("desk return: couldn't read what happened (%s); tried again next tick", type(e).__name__)
                self.left_at = since
                return "failed"
            if not (card.get("lines") or card.get("waiting") or card.get("approvals")):
                # Said in the log, because a card that stays down looks the same as one that broke (11/29).
                log.info("desk return: back after %d min, nothing to show", int((now - since).total_seconds() // 60))
                return "back: nothing to show"
            self._owed = (since, card)
        try:
            self._post(self.url, {"away": self._owed[1]})
        except Exception as e:
            log.debug("desk return: the desktop didn't take the card (%s); tried again next tick", type(e).__name__)
            return "failed"
        log.info("desk return: card sent (%d lines, %d held, %d approvals)", len(self._owed[1].get("lines") or []),
                 self._owed[1].get("waiting", 0), self._owed[1].get("approvals", 0))
        self._owed = None
        return "back: sent"

    def run_forever(self) -> None:  # pragma: no cover - thin loop over tick
        log.info("desk return armed | his room is %s, away is %d min or more | every %ss", self.room,
                 int(self.away.total_seconds() // 60), self.tick_s)
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                log.warning("desk return tick failed", exc_info=True)
            self._stop.wait(self.tick_s)

    def start(self) -> threading.Thread:  # pragma: no cover - live only
        t = threading.Thread(target=self.run_forever, name="desk-return", daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        self._stop.set()


def room_reader_for(settings, *, post=None) -> Callable[[], tuple]:
    """One Home Assistant template call: the room his phone has settled in, and when that last changed."""
    import json

    settled = str(getattr(settings, "presence_settled_entity", "") or "").strip()
    template = ("{{ {'room': states(" + repr(settled) + "), 'changed': (expand(" + repr(settled)
                + ") | map(attribute='last_changed') | map('string') | list)} | to_json }}")
    base = str(settings.ha_base_url).rstrip("/")
    headers = {"Authorization": f"Bearer {settings.ha_token.get_secret_value()}"}

    def read() -> tuple:
        if post is not None:
            r = post(f"{base}/api/template", headers, {"template": template})
        else:
            import httpx

            r = httpx.post(f"{base}/api/template", headers=headers, json={"template": template}, timeout=5.0)
        r.raise_for_status()
        data = json.loads(r.text)
        changed = None
        for raw in data.get("changed") or []:
            try:
                changed = datetime.fromisoformat(str(raw))
                if changed.tzinfo is None:
                    changed = changed.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
        return str(data.get("room") or ""), changed

    return read


def desk_return_for(settings) -> DeskReturn | None:
    """None unless armed: desk_away on, the mirror listener's address, Home Assistant, his settled-room
    sensor and a database."""
    if (not getattr(settings, "desk_away", True) or not getattr(settings, "panel_mirror_url", None)
            or getattr(settings, "ha_token", None) is None or not getattr(settings, "database_url", None)
            or not str(getattr(settings, "presence_settled_entity", "") or "").strip()):
        return None
    from aerys_v2.approvals import owner_id_for

    source = PostgresAwaySource(settings.database_url, approver=owner_id_for(settings))
    return DeskReturn(str(settings.panel_mirror_url), room_reader_for(settings), source.read,
                      room=str(getattr(settings, "desk_away_room", "office") or "office"),
                      away=timedelta(minutes=max(1, int(getattr(settings, "desk_away_minutes", 15) or 15))))
