"""calendar_edit: she adds events to his calendar and changes them (fence audit item 4, owner 12/14).

Kael's item 4 on the list of her limits: "Her calendar tool is read-only ... Give her add and change.
Removing an event of yours comes through you, as with your other things." The owner, 12/14: "1 through
12 is a yes your I'd do options are good."

So this tool adds and changes, and there is no remove. A request to remove, delete or cancel an event
is answered as what it is: not something she does to his calendar.

Where it can write: the calendars named in HA_CALENDAR_WRITE_ENTITIES, and only those that are also in
the read allowlist (HA_CALENDAR_ENTITIES). Nothing in Home Assistant tells his own calendar from a shared
one he can write to, so the list is named, as the read list is. Empty = the tool doesn't exist.

Who: the owner, and nobody when no owner is configured or the caller has no id (fail closed, as wake_me).
The read is open to the household (11/29), but an event written here lands on HIS calendar, so the write
is his alone (owner_only.OWNER_ONLY; the tool asks the same questions itself, the unsure voice included).
A run he isn't in (a wake-up, a job's return, her own brief) does not write here: that question is his.

How, with Home Assistant's own calls:
  add     POST /api/services/calendar/create_event (the same call the dinner plan uses)
  change  websocket calendar/event/update, by the event's uid (the same call the dinner plan uses). Home
          Assistant replaces the whole event, so everything not being changed is carried over from what
          the calendar holds. Home Assistant offers this only on calendars whose integration can change an
          event (supported_features has UPDATE_EVENT). An event that repeats is never changed from here:
          an edit by uid alone moves the whole series. Its read does not show guests, reminders or
          conference links, so on a calendar from an outside account (anything but local_calendar, read
          off the entity registry) a change says those may not have survived.

Every write goes to v2_outbox first (kind 'ha_write', executing -> succeeded / failed) under a key made from
what it writes, so the same write asked twice meets the table's UNIQUE key instead of reaching Home
Assistant twice. After a write the calendar is read back, and "Done:" is said only when every value asked
for is on it. A request that may have reached Home Assistant without an answer is "MAY HAVE GONE", never
"failed": she has no remove to clean up a second copy, so nothing here is ever sent twice.

Times are Eastern: a time with no offset is Eastern; one with an offset is the instant given. Every length
and window is worked out in UTC, so a clock change never stretches or reverses an event, and a time that
does not exist (the spring-forward hour) is refused.
Failure posture: honest strings, never raises.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import httpx
from langchain_core.runnables import RunnableConfig

from aerys_v2.services.presence import EASTERN
from aerys_v2.tools.calendar_events import AT_ONCE, _label, _parse_when

log = logging.getLogger(__name__)

UTC = timezone.utc
TOOL_NAME = "calendar_edit"
#: The only prefix a write that is on the calendar returns (home_control's word, so the same checks read it).
WRITE_OK_PREFIX = "Done:"
#: Home Assistant took the write, but reading the calendar back did not show all of it.
NOT_SEEN_PREFIX = "Accepted, not seen yet:"
MAY_HAVE_GONE = "MAY HAVE GONE: the connection"      # service.MAY_HAVE_GONE and turns' failure signal read this
CREATE_EVENT, UPDATE_EVENT = 1, 4                     # Home Assistant's CalendarEntityFeature bits
#: Where a change looks for the event when no day is given: the next month, then (12/24) the year after it.
LOOK_AHEAD_DAYS = (31, 366)
DEFAULT_LENGTH = timedelta(hours=1)                   # a timed event given no end
LISTED_MAX = 8
MAYBE_HOLD_MIN = 10                                   # a write that may have gone (or wasn't seen yet) holds its twin
STALE_MIN = 15                                        # an 'executing' row this old was left by a try that died
SENT_NO_ANSWER = "sent, no answer"                    # last_error of a write that may have gone
NOT_SEEN_NOTE = "accepted, not seen yet"              # last_error of a write Home Assistant took but didn't show
REMOVE_WORDS = ("remove", "delete", "cancel", "clear", "drop", "erase")
SAFE_PLATFORMS = ("local_calendar",)                  # calendars whose whole event Home Assistant shows
NOT_ATTENDED = ("Not done: I don't write on his calendar from a run he isn't in (a wake-up or a job's "
                "return). Nothing was added or changed. Tell him what you would put on it instead.")
NO_OWNER = ("Not done: only Chris can write on his calendar, and no owner is set up here, so nothing was "
            "added or changed.")
OUTSIDE_CAUTION = (" That calendar comes from an outside account (or I couldn't tell where it comes from), and a "
                   "change replaces the whole event: details Home Assistant doesn't show me, like guests or "
                   "reminders, may not have survived. Tell him that.")
#: The read failures, worded so turns._TOOL_FAILURE_SIGNALS counts them as failures.
READ_FAILED = "I couldn't read the calendar"


class NotSent(Exception):
    """The websocket command never left: no connection, or Home Assistant never took the key."""


class NoSuchTime(ValueError):
    """A wall time that does not happen in Eastern: the hour the clocks jump in spring."""


def write_set(write_csv: str, read: tuple[str, ...]) -> tuple[str, ...]:
    """The calendars she may write: those named in HA_CALENDAR_WRITE_ENTITIES that she also reads,
    in the order written. One she doesn't read is left out (and logged)."""
    out = []
    for e in (x.strip() for x in str(write_csv or "").split(",")):
        if not e:
            continue
        if e not in read:
            log.warning("calendar_edit: %s is not in HA_CALENDAR_ENTITIES, so it is not written", e)
            continue
        if e not in out:
            out.append(e)
    return tuple(out)


def _ws_call_default(base_url: str, token: str, timeout_s: float = 8.0) -> Callable[[dict], tuple[bool, object]]:
    """One websocket command per call: connect, authenticate, send, read the answer, close. Returns
    (success, result or error). Raises NotSent when the command never left; any other exception means it
    may have reached Home Assistant."""
    def call(payload: dict) -> tuple[bool, object]:
        from websockets.sync.client import connect

        url = base_url.rstrip("/").replace("http", "ws", 1) + "/api/websocket"
        try:
            ws = connect(url, open_timeout=timeout_s, close_timeout=1.0, max_size=None)
        except Exception as e:
            raise NotSent(f"{type(e).__name__}: {e}") from e
        with ws:
            try:
                ws.recv(timeout=timeout_s)                                   # auth_required
                ws.send(json.dumps({"type": "auth", "access_token": token}))
                authed = json.loads(ws.recv(timeout=timeout_s)).get("type") == "auth_ok"
            except Exception as e:
                raise NotSent(f"{type(e).__name__}: {e}") from e
            if not authed:
                return False, "Home Assistant refused the key"
            ws.send(json.dumps({"id": 1, **payload}))
            while True:
                msg = json.loads(ws.recv(timeout=timeout_s))
                if msg.get("id") == 1:
                    if msg.get("success"):
                        return True, msg.get("result")
                    err = msg.get("error") or {}
                    return False, err.get("message") or err.get("code") or "refused"
    return call


def eastern(naive: datetime, fold: int = 0) -> datetime:
    """A wall time read as Eastern, as an instant in UTC. Raises NoSuchTime for the hour skipped in spring
    (2:30 on the night the clocks jump from 2 to 3 never happens). The hour repeated in autumn is the first
    of the two, unless fold=1 asks for the second."""
    naive = naive.replace(fold=fold)
    instant = naive.replace(tzinfo=EASTERN).astimezone(UTC)
    if instant.astimezone(EASTERN).replace(tzinfo=None, fold=0) != naive.replace(fold=0):
        raise NoSuchTime(naive.strftime("%Y-%m-%d %H:%M"))
    return instant


_DATE = re.compile(r"\d{4}-\d\d-\d\d")
_DATETIME = re.compile(r"(\d{4}-\d\d-\d\d)[ T](\d{1,2})(:\d\d(?::\d\d(?:\.\d+)?)?)(Z|[+-]\d\d:?\d\d)?")
_SHORT = re.compile(r"(\d{1,2}):(\d\d)")


def parse_when(text: str) -> tuple[datetime | None, date | None]:
    """'2026-12-20' (a day: all day) or '2026-12-20 15:00' / '2026-12-20T9:30' / with an offset (a time, as
    an instant in UTC; Eastern unless an offset is given). (None, None) for anything else, a compact
    '20261220' included. Raises NoSuchTime for an Eastern wall time that doesn't happen."""
    t = re.sub(r"\s+", " ", str(text or "").strip())
    if not t:
        return None, None
    try:
        if _DATE.fullmatch(t):
            return None, date.fromisoformat(t)
        m = _DATETIME.fullmatch(t)
        if not m:
            return None, None
        dt = datetime.fromisoformat(f"{m[1]}T{int(m[2]):02d}{m[3]}{m[4] or ''}")
    except ValueError:
        return None, None
    return (dt.astimezone(UTC) if dt.tzinfo else eastern(dt)), None


def _fmt_t(dt: datetime) -> str:
    return dt.strftime("%I:%M %p").lstrip("0")


def _fmt_d(d: date) -> str:
    return d.strftime("%a %b ") + str(d.day) + d.strftime(", %Y")


def say_span(start: datetime | date, end: datetime | date) -> str:
    """How she says when it is: timed in Eastern, all-day with HA's exclusive end turned back into the
    last day."""
    if isinstance(start, datetime):
        s, e = start.astimezone(EASTERN), end.astimezone(EASTERN)
        if s.date() == e.date():
            return f"{_fmt_d(s.date())}, {_fmt_t(s)} to {_fmt_t(e)} Eastern"
        return f"{_fmt_d(s.date())} {_fmt_t(s)} to {_fmt_d(e.date())} {_fmt_t(e)} Eastern"
    last = end - timedelta(days=1)
    return f"{_fmt_d(start)}, all day" if last <= start else f"{_fmt_d(start)} through {_fmt_d(last)}, all day"


def _send_pair(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    """Both instants written in the start's Eastern UTC offset: Home Assistant refuses a start and an end in
    two time zones, which an event across a clock change would otherwise be. The instants don't move."""
    fixed = timezone(start.astimezone(EASTERN).utcoffset() or timedelta(0))
    return start.astimezone(fixed), end.astimezone(fixed)


def _ev_span(ev: dict) -> tuple[datetime | date, datetime | date] | None:
    """An event's start and end: instants in UTC for a timed one (an offset-less time is Eastern), days for an
    all-day one (end exclusive)."""
    s_dt, s_day = _parse_when(ev.get("start"))
    e_dt, e_day = _parse_when(ev.get("end"))
    if s_dt is not None:
        s_dt = (s_dt if s_dt.tzinfo else s_dt.replace(tzinfo=EASTERN)).astimezone(UTC)
        e_dt = (e_dt if e_dt.tzinfo else e_dt.replace(tzinfo=EASTERN)).astimezone(UTC) if e_dt is not None else s_dt
        return s_dt, e_dt
    if s_day is not None:
        return s_day, (e_day or s_day + timedelta(days=1))
    return None


def _starts_on(span, day: date) -> bool:
    first = span[0]
    return (first.astimezone(EASTERN).date() if isinstance(first, datetime) else first) == day


def _norm(value: object) -> str:
    return " ".join(str(value or "").split())


def _same_title(a: object, b: object) -> bool:
    return _norm(a).casefold() == _norm(b).casefold()


def _same_time(a: datetime | date | None, b: datetime | date | None) -> bool:
    if isinstance(a, datetime) and isinstance(b, datetime):
        return a.astimezone(UTC) == b.astimezone(UTC)
    return a is not None and not isinstance(a, datetime) and not isinstance(b, datetime) and a == b


def _at(when: object) -> str:
    """A database time as she says it: '3:42 PM Eastern'."""
    try:
        # rounded UP to the minute: "after 9:10" must be true at 9:10:00 (a time of 9:10:45 is said as 9:11)
        local = when.astimezone(EASTERN)
        if local.second or local.microsecond:
            local = local.replace(second=0, microsecond=0) + timedelta(minutes=1)
        return _fmt_t(local) + " Eastern"
    except Exception:
        return f"{MAYBE_HOLD_MIN} minutes"


def _key(*parts: object) -> str:
    """The outbox idempotency key: what the write is, so the same write twice is the same key."""
    raw = json.dumps([str(p) for p in parts], ensure_ascii=False)
    return "calendar_edit:" + hashlib.sha256(raw.encode()).hexdigest()


def build_calendar_edit_tool(*, base_url: str, token: str, entities: tuple[str, ...], owner_person_id: str = "",
                             unsure_voice: bool = False, client: httpx.Client | None = None, conn_factory=None,
                             ws_call: Callable[[dict], tuple[bool, object]] | None = None,
                             now_fn: Callable[[], datetime] | None = None):
    """Close over config and return the calendar_edit tool. unsure_voice: a second person is configured, so
    a voice only assumed to be his must lean him (the same flag the owner-only middleware gets). Test seams:
    an httpx.Client on a MockTransport, ws_call(payload) -> (success, result) (raise NotSent for a command
    that never left), a fake outbox conn_factory, and now_fn."""
    from langchain_core.tools import tool

    from aerys_v2.owner_only import REFUSAL, refusal_for
    from aerys_v2.state import identity_from_config

    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    http = client or httpx.Client(timeout=10.0)
    ws = ws_call or _ws_call_default(base_url, token)
    now = now_fn or (lambda: datetime.now(UTC))
    owner = str(owner_person_id or "")

    # --- the outbox -------------------------------------------------------------------------------------------

    def _claim(key: str, payload: dict, verb: str) -> tuple[int | None, str | None, str]:
        """Write the row first. (row, None, note) to go on; (None, why, '') when the same write is under way, may
        have gone a moment ago, or was taken a moment ago and not yet seen. With no table, or a table that
        fails, the write goes on unrecorded (as the alarm and house tools do): duplicate protection is off
        for that one write, and the log says so."""
        if conn_factory is None:
            return None, None, ""
        try:
            with conn_factory() as conn, conn.cursor() as cur:
                cur.execute("INSERT INTO v2_outbox (kind, payload, idempotency_key, status) "
                            "VALUES ('ha_write', %s::jsonb, %s, 'executing') "
                            "ON CONFLICT (idempotency_key) DO NOTHING RETURNING id", (json.dumps(payload), key))
                got = cur.fetchone()
                if got:
                    return got[0], None, ""
                cur.execute("SELECT id, status, coalesce(last_error, ''), "
                            f"updated_at < now() - interval '{STALE_MIN} minutes', "
                            f"updated_at > now() - interval '{MAYBE_HOLD_MIN} minutes', "
                            f"updated_at + interval '{MAYBE_HOLD_MIN} minutes' "
                            "FROM v2_outbox WHERE idempotency_key = %s FOR UPDATE", (key,))
                got = cur.fetchone()
                if got is None:
                    return None, f"Not done: this same event is already being {verb} right now. Nothing was sent again.", ""
                rid, status, error, stale, recent, until = got
                note = ""
                if status == "executing" and not stale:
                    return None, f"Not done: this same event is already being {verb} right now. Nothing was sent again.", ""
                if status == "executing":
                    note = " An earlier try at this never finished, so this was a new try."
                elif recent and error.startswith(SENT_NO_ANSWER):
                    return None, (f"Not done: this same event was {verb} a few minutes ago with no answer back from "
                                  "Home Assistant, so it may be there already. Nothing was sent again. Read the "
                                  f"calendar; if it still isn't right, you can try again after {_at(until)}."), ""
                elif recent and error.startswith(NOT_SEEN_NOTE):
                    return None, (f"Not done: Home Assistant took this same event a few minutes ago and the calendar "
                                  "may still be catching up. Nothing was sent again. Read the calendar; if it still "
                                  f"isn't there, you can try again after {_at(until)}."), ""
                # a finished one may go again: the calendar was read just now and the event isn't there, so he
                # took it off or it never landed
                cur.execute("UPDATE v2_outbox SET status = 'executing', payload = %s::jsonb, last_error = NULL, "
                            "attempts = attempts + 1, updated_at = now() WHERE id = %s", (json.dumps(payload), rid))
                return rid, None, note
        except Exception:
            log.warning("calendar_edit: outbox write failed; this write goes on unrecorded and without duplicate "
                        "protection", exc_info=True)
            return None, None, ""

    def _outbox_done(row: int | None, status: str, error: str | None = None) -> None:
        if row is None:
            return
        try:
            with conn_factory() as conn, conn.cursor() as cur:
                cur.execute("UPDATE v2_outbox SET status = %s, last_error = %s, attempts = attempts + 1, "
                            "updated_at = now() WHERE id = %s", (status, error, row))
        except Exception:
            log.warning("calendar_edit: outbox update failed for row %s", row, exc_info=True)

    # --- reading Home Assistant -------------------------------------------------------------------------------

    def _which(calendar: str) -> str | None:
        want = str(calendar or "").strip().lower()
        for e in entities:
            if want in (e.lower(), _label(e).lower(), e.split(".", 1)[-1].lower()):
                return e
        return None

    def _features(entity: str) -> int | None:
        """Home Assistant's supported_features for the calendar; None when it can't be read (then Home
        Assistant's own answer to the write decides)."""
        try:
            r = http.get(f"{base}/api/states/{entity}", headers=headers)
            if r.status_code != 200:
                return None
            value = (r.json().get("attributes") or {}).get("supported_features")
            return int(value) if value is not None else None
        except Exception:
            return None

    def _platform(entity: str) -> str | None:
        """The integration behind the calendar, off Home Assistant's entity registry; None when unknown."""
        try:
            ok, res = ws({"type": "config/entity_registry/get", "entity_id": entity})
        except Exception:
            return None
        if not ok or not isinstance(res, dict):
            return None
        return str(res.get("platform") or "") or None

    def _events(entity: str, first: datetime, last: datetime) -> list[dict]:
        q = urlencode({"start": first.astimezone(UTC).isoformat(), "end": last.astimezone(UTC).isoformat()})
        r = http.get(f"{base}/api/calendars/{entity}?{q}", headers=headers)
        r.raise_for_status()
        rows = r.json()
        return [ev for ev in rows if isinstance(ev, dict)] if isinstance(rows, list) else []

    def _window(start: datetime | date, end: datetime | date) -> tuple[datetime, datetime]:
        if isinstance(start, datetime):
            return start.astimezone(UTC) - timedelta(minutes=1), end.astimezone(UTC) + timedelta(minutes=1)
        return datetime.combine(start, time(0), EASTERN), datetime.combine(end, time(0), EASTERN)

    def _read(entity: str, start, end) -> list[dict] | None:
        try:
            return _events(entity, *_window(start, end))
        except Exception:
            return None

    def _missing(ev: dict, want: dict) -> list[str]:
        """The asked-for values the calendar doesn't show on this event."""
        span = _ev_span(ev) or (None, None)
        out = []
        for field, value in want.items():
            if field == "title" and not _same_title(ev.get("summary"), value):
                out.append("the title")
            elif field == "start" and not _same_time(span[0], value):
                out.append("the start")
            elif field == "end" and not _same_time(span[1], value):
                out.append("the end")
            elif field == "where" and _norm(ev.get("location")) != _norm(value):
                out.append("the place")
            elif field == "notes" and _norm(ev.get("description")) != _norm(value):
                out.append("the notes")
        return out

    # --- times ------------------------------------------------------------------------------------------------

    def _times(start_text: str, end_text: str, *, keep: tuple | None = None):
        """(start, end, error): both instants in UTC, or both days (end exclusive)."""
        try:
            if start_text.strip():
                s_dt, s_day = parse_when(start_text)
                if s_dt is None and s_day is None:
                    return None, None, (f"Not done: I could not read '{start_text}' as a time. Give it as "
                                        "2026-12-20 15:00 for a time (Eastern), or 2026-12-20 for all day.")
                start = s_dt or s_day
            elif keep is not None:
                start = keep[0]
            else:
                return None, None, ("Not done: adding an event needs its start: 2026-12-20 15:00, or 2026-12-20 "
                                    "for all day.")
            timed = isinstance(start, datetime)
            if end_text.strip():
                short = _SHORT.fullmatch(end_text.strip())
                if timed and short:
                    h, m = int(short[1]), int(short[2])
                    if h > 23 or m > 59:
                        return None, None, f"Not done: '{end_text}' isn't a time of day. Nothing was sent."
                    # Which day it belongs to is decided first, on the wall clock: later than the start's
                    # Eastern time is the start's day (in the start's own pass through a repeated autumn hour);
                    # at or before it is the day after. Only then is it built, so a next-day 02:30 is never
                    # judged against the start's spring-forward night, and an end that truly falls in a skipped
                    # hour on its own day is refused.
                    local = start.astimezone(EASTERN)
                    wall = time(h, m)
                    if (h, m) > (local.hour, local.minute):
                        end = eastern(datetime.combine(local.date(), wall), fold=local.fold)
                    else:
                        end = None
                        if local.fold == 0:
                            # the first pass through the repeated hour: "01:20" after 01:50 is the second 01:20
                            try:
                                again = eastern(datetime.combine(local.date(), wall), fold=1)
                            except NoSuchTime:
                                again = None           # not on the start's day at all: the day after decides
                            if again is not None and again > start:
                                end = again
                        if end is None:
                            end = eastern(datetime.combine(local.date() + timedelta(days=1), wall))
                else:
                    e_dt, e_day = parse_when(end_text)
                    if timed and e_dt is None:
                        return None, None, (f"Not done: the start is a time, so the end must be one too "
                                            f"('{end_text}' isn't). Give it as 2026-12-20 16:00 or 16:00.")
                    if not timed and e_day is None:
                        return None, None, (f"Not done: an all-day event ends on a day ('{end_text}' isn't one). "
                                            "Give its last day, as 2026-12-22.")
                    end = e_dt if timed else e_day + timedelta(days=1)  # she names the last day; HA's end is the day after
            elif keep is not None and isinstance(keep[0], datetime) == timed:
                end = start + (keep[1] - keep[0])                       # a moved event keeps its length (in UTC)
            else:
                end = start + DEFAULT_LENGTH if timed else start + timedelta(days=1)
        except NoSuchTime as e:
            return None, None, (f"Not done: {e} doesn't exist that night: the clocks jump from 2 to 3. "
                                "Nothing was sent. Ask him which time he means.")
        if end <= start:
            return None, None, "Not done: the end comes before the start. Nothing was sent."
        return start, end, None

    def _sent(e: Exception) -> bool:
        """Could the request have reached Home Assistant? Only a failure to connect says it did not."""
        return not isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout, NotSent))

    # --- add --------------------------------------------------------------------------------------------------

    def _add(entity: str, title: str, start_text: str, end_text: str, where: str, notes: str) -> str:
        summary = _norm(title)
        if not summary:
            return "Not done: adding an event needs its title."
        start, end, err = _times(start_text, end_text)
        if err:
            return err
        label = _label(entity)
        feats = _features(entity)
        if feats is not None and not feats & CREATE_EVENT:
            return (f"Not done: Home Assistant says the {label} calendar doesn't take new events. "
                    "Nothing was added.")
        rows = _read(entity, start, end)
        if rows is None:
            return f"Not done: {READ_FAILED} to check it isn't already there. Nothing was added."
        there = next((ev for ev in rows if _same_title(ev.get("summary"), summary)
                      and _same_time((_ev_span(ev) or (None,))[0], start)), None)
        if there is not None:
            # 12/24: what the calendar holds, not what was asked for: the end, place or notes may be others.
            asked = {**({"end": end} if end_text.strip() else {}), **({"where": where.strip()} if where.strip() else {}),
                     **({"notes": notes.strip()} if notes.strip() else {})}
            other, loc = _missing(there, asked), _norm(there.get("location"))
            return (f"Already on the {label} calendar: {summary}, {say_span(*_ev_span(there))}"
                    + (f", at {loc}" if loc else "") + ". Nothing was added."
                    + (f" But not as asked ({say_span(start, end)}): what differs is {' and '.join(other)}. Say so; action "
                       "change puts it right." if other else ""))
        body: dict[str, Any] = {"entity_id": entity, "summary": summary}
        if isinstance(start, datetime):
            s, e = _send_pair(start, end)
            body.update(start_date_time=s.isoformat(), end_date_time=e.isoformat())
        else:
            body.update(start_date=start.isoformat(), end_date=end.isoformat())
        if where.strip():
            body["location"] = where.strip()
        if notes.strip():
            body["description"] = notes.strip()
        when = say_span(start, end)
        row, held, retried = _claim(_key("add", entity, summary.casefold(), start.isoformat()),
                           {"op": "calendar_add", "entity": entity, "summary": summary,
                            "start": start.isoformat(), "end": end.isoformat()}, "added")
        if held:
            return held
        try:
            r = http.post(f"{base}/api/services/calendar/create_event", headers=headers, json=body)
        except Exception as e:
            _outbox_done(row, "failed", (f"{SENT_NO_ANSWER}: " if _sent(e) else "not sent: ") + type(e).__name__)
            if _sent(e):
                return (f"{MAY_HAVE_GONE} to Home Assistant broke ({type(e).__name__}) after the event was sent, "
                        f"so {summary} ({when}) may or may not be on the {label} calendar. Read the calendar "
                        "before saying either, and don't add it again unless it isn't there.")
            return f"Not done: Home Assistant is unreachable right now ({type(e).__name__}). Nothing was added."
        if r.status_code != 200:
            _outbox_done(row, "failed", str(r.status_code))
            return (f"Not done: adding the event failed — Home Assistant said ({r.status_code}): "
                    f"{' '.join(r.text[:300].split())} Nothing was added.")
        want: dict[str, Any] = {"end": end}
        if where.strip():
            want["where"] = where.strip()
        if notes.strip():
            want["notes"] = notes.strip()
        back = _read(entity, start, end)
        if back is None:
            _outbox_done(row, "succeeded", f"{NOT_SEEN_NOTE}: read-back failed")
            return (f"{NOT_SEEN_PREFIX} Home Assistant took {summary} ({when}) for the {label} calendar, but reading "
                    "it back didn't work. Say that; look again before saying it's there, and don't add it again "
                    "unless it still isn't there." + retried)
        same = [ev for ev in back if _same_title(ev.get("summary"), summary)
                and _same_time((_ev_span(ev) or (None,))[0], start)]
        good = [ev for ev in same if not _missing(ev, want)]
        if good:
            _outbox_done(row, "succeeded")
            loc = _norm(good[0].get("location"))
            return (f"{WRITE_OK_PREFIX} on the {label} calendar now: {good[0].get('summary') or summary}, "
                    f"{say_span(*_ev_span(good[0]))}" + (f", at {loc}" if loc else "")
                    + ". Read back from the calendar." + retried)
        gap = ", ".join(_missing(same[0], want)) if same else "the event"
        _outbox_done(row, "succeeded", f"{NOT_SEEN_NOTE}: {gap}")
        return (f"{NOT_SEEN_PREFIX} Home Assistant took {summary} ({when}) for the {label} calendar, but reading "
                f"the calendar back it isn't showing {gap} yet. Say that; look again before saying it's there, "
                "and don't add it again unless it still isn't there." + retried)

    # --- change -----------------------------------------------------------------------------------------------

    def _change(named: str | None, event: str, day: str, event_start: str, title: str, start_text: str,
                end_text: str, where: str, notes: str) -> str:
        name = _norm(event)
        if not name:
            return ("Not done: say which event to change: its title as the calendar shows it (event), "
                    "and the day it starts on now (day) if you know it.")
        if not any(str(x or "").strip() for x in (title, start_text, end_text, where, notes)):
            return "Not done: nothing to change was given (a new title, start, end, place or notes)."
        on: date | None = None
        at: datetime | None = None
        try:
            if day.strip():
                d_dt, d_day = parse_when(day)
                if d_dt is None and d_day is None:
                    return f"Not done: I could not read '{day}' as a day. Give it as 2026-12-20."
                on = d_dt.astimezone(EASTERN).date() if d_dt is not None else d_day
            if event_start.strip():
                short = _SHORT.fullmatch(event_start.strip())
                if short:
                    if on is None:
                        return "Not done: a start time alone needs the day too (day). Nothing was changed."
                    if int(short[1]) > 23 or int(short[2]) > 59:
                        return f"Not done: '{event_start}' isn't a time of day. Nothing was changed."
                    at = eastern(datetime.combine(on, time(int(short[1]), int(short[2]))))
                else:
                    at, _ = parse_when(event_start)
                    if at is None:
                        return (f"Not done: I could not read '{event_start}' as the time it starts now. Give it as "
                                "15:00 with the day, or 2026-12-20 15:00.")
                    on = on or at.astimezone(EASTERN).date()
        except NoSuchTime as e:
            return f"Not done: {e} doesn't exist that night: the clocks jump from 2 to 3. Nothing was changed."
        if on is not None:
            first = datetime.combine(on, time(0), EASTERN)
            last = datetime.combine(on + timedelta(days=1), time(0), EASTERN)
            looks = [(first, last, f"on {_fmt_d(on)}")]
        else:
            first = now().astimezone(UTC)
            looks = [(first, first + timedelta(days=n), f"in the next {n} days") for n in LOOK_AHEAD_DAYS]
        hits: list[tuple[str, dict]] = []
        titles: dict[str, None] = {}                        # in the order found: the nearest stretch first
        for first, last, where_looked in looks:
            with ThreadPoolExecutor(AT_ONCE, thread_name_prefix="calendars") as pool:
                asked = [(e, pool.submit(_events, e, first, last)) for e in ([named] if named else entities)]
            for entity, answer in asked:                    # in his order: the first that failed is the one she names
                try:
                    rows = answer.result()
                except httpx.TransportError as e:
                    return (f"Not done: Home Assistant is unreachable right now ({type(e).__name__}), so I couldn't "
                            "find the event. Nothing was changed.")
                except Exception as e:
                    return (f"Not done: {READ_FAILED} ({_label(entity)}) to find the event ({type(e).__name__}), so "
                            "I won't guess. Nothing was changed.")
                for ev in rows:
                    span = _ev_span(ev)
                    if span is None:
                        continue
                    titles.setdefault(_norm(ev.get("summary")))
                    if not _same_title(ev.get("summary"), name):
                        continue
                    if on is not None and not _starts_on(span, on):
                        continue                                    # began another day and runs into this one
                    if at is not None and not _same_time(span[0], at):
                        continue
                    hits.append((entity, ev))
            if hits:
                break                       # the nearer stretch has it
        if not hits:
            listed = [t for t in titles if t]
            more = f" (and {len(listed) - LISTED_MAX} more)" if len(listed) > LISTED_MAX else ""
            listed = listed[:LISTED_MAX]
            where_cal = f"the {_label(named)} calendar" if named else "his calendars"
            return (f"Not found: nothing called '{name}' starts on {where_cal} {where_looked}."
                    + (f" What is there: {'; '.join(listed)}{more}." if listed else "") + " Nothing was changed.")
        if any(ev.get("rrule") or ev.get("recurrence_id") for _, ev in hits):
            # a weekly series shows as several events of one title: said as what it is, not as "which day"
            return (f"Not done: '{name}' repeats, and a change from here would move every one of them. Nothing "
                    "was changed. Tell him; he can change that one in his calendar.")
        if len({entity for entity, _ in hits}) > 1:
            found = "; ".join(f"{_label(e)}: {say_span(*_ev_span(ev))}" for e, ev in hits[:LISTED_MAX])
            return (f"Not done: '{name}' is on more than one of his calendars ({found}). Say which calendar "
                    "(calendar). Nothing was changed.")
        if len(hits) > 1:
            whens = "; ".join(say_span(*_ev_span(ev)) for _, ev in hits[:LISTED_MAX])
            if on is not None:
                return (f"Not done: {len(hits)} events called '{name}' start {where_looked} ({whens}). Say which by "
                        "the time it starts now (event_start), and I'll change that one. Nothing was changed.")
            return (f"Not done: {len(hits)} events are called '{name}' {where_looked} ({whens}). Say which day "
                    "(day), and the time it starts now (event_start) if two share a day. Nothing was changed.")
        entity, ev = hits[0]
        label = _label(entity)
        feats = _features(entity)
        if feats is not None and not feats & UPDATE_EVENT:
            reason = ("it takes new events, but its features don't include changing one" if feats & CREATE_EVENT
                      else "its features don't include changing an event")
            return (f"Not done: Home Assistant can't change events on the {label} calendar: {reason}. Nothing was "
                    "changed. Tell him; he can move it himself.")
        old = _ev_span(ev)
        uid = str(ev.get("uid") or "")
        if old is None or not uid:
            return f"Not done: the {label} calendar didn't give me what I need to change '{name}'. Nothing was changed."
        start, end, err = _times(start_text, end_text, keep=old)
        if err:
            return err.replace("Nothing was sent.", "Nothing was changed.")
        summary = _norm(title) or str(ev.get("summary") or name)
        new_loc = where.strip() or _norm(ev.get("location"))
        new_notes = notes.strip() or str(ev.get("description") or "").strip()
        want: dict[str, Any] = {}
        if _norm(title):
            want["title"] = summary
        if start_text.strip():
            want["start"] = start
        if start_text.strip() or end_text.strip():
            want["end"] = end
        if where.strip():
            want["where"] = new_loc
        if notes.strip():
            want["notes"] = new_notes
        # What was sent: the update replaces the whole event, so the read-back must show all of it, the values
        # carried over as well as the ones asked for.
        sent_vals: dict[str, Any] = {"title": summary, "start": start, "end": end, "where": new_loc, "notes": new_notes}
        if not _missing(ev, want):
            return f"Already so: {summary} on the {label} calendar is {say_span(start, end)}. Nothing was changed."
        if isinstance(start, datetime):
            s, e = _send_pair(start, end)
            span = {"dtstart": s.isoformat(), "dtend": e.isoformat()}
        else:
            span = {"dtstart": start.isoformat(), "dtend": end.isoformat()}
        body: dict[str, Any] = {"summary": summary, **span}
        if new_loc:
            body["location"] = new_loc
        if new_notes:
            body["description"] = new_notes
        before = f"{ev.get('summary') or name}, {say_span(*old)}"
        platform = _platform(entity)
        row, held, retried = _claim(_key("change", entity, uid, summary, start.isoformat(), end.isoformat(), new_loc, new_notes),
                           {"op": "calendar_change", "entity": entity, "uid": uid,
                            "before": {"summary": ev.get("summary"), "start": old[0].isoformat(),
                                       "end": old[1].isoformat()},
                            "after": {"summary": summary, "start": start.isoformat(), "end": end.isoformat()}},
                           "changed")
        if held:
            return held
        try:
            ok, said = ws({"type": "calendar/event/update", "entity_id": entity, "uid": uid, "event": body})
        except Exception as e:
            _outbox_done(row, "failed", (f"{SENT_NO_ANSWER}: " if _sent(e) else "not sent: ") + type(e).__name__)
            if _sent(e):
                return (f"{MAY_HAVE_GONE} to Home Assistant broke ({type(e).__name__}) after the change was sent, "
                        f"so {before} may or may not have moved. Read the calendar before saying either.")
            return f"Not done: Home Assistant is unreachable right now ({type(e).__name__}). Nothing was changed."
        if not ok:
            _outbox_done(row, "failed", str(said)[:300])
            return f"Not done: the change failed — Home Assistant said: {said}. Nothing was changed."
        caution = ("" if platform in SAFE_PLATFORMS else OUTSIDE_CAUTION) + retried
        now_is = f"{summary}, {say_span(start, end)}"
        back = _read(entity, start, end)
        if back is None:
            _outbox_done(row, "succeeded", f"{NOT_SEEN_NOTE}: read-back failed")
            return (f"{NOT_SEEN_PREFIX} Home Assistant took the change ({before} to {now_is}) on the {label} "
                    "calendar, but reading it back didn't work. Say that, and look again before saying it moved."
                    + caution)
        mine = [x for x in back if x.get("uid") == uid] or [
            x for x in back if _same_title(x.get("summary"), summary)
            and _same_time((_ev_span(x) or (None,))[0], start)]
        if mine and not _missing(mine[0], sent_vals):
            _outbox_done(row, "succeeded")
            return (f"{WRITE_OK_PREFIX} changed on the {label} calendar: {before} is now "
                    f"{mine[0].get('summary') or summary}, {say_span(*_ev_span(mine[0]))}. Read back from the "
                    "calendar." + caution)
        gap = ", ".join(_missing(mine[0], sent_vals)) if mine else "the changed event"
        _outbox_done(row, "succeeded", f"{NOT_SEEN_NOTE}: {gap}")
        return (f"{NOT_SEEN_PREFIX} Home Assistant took the change ({before} to {now_is}) on the {label} calendar, "
                f"but reading the calendar back it doesn't show {gap} as it was sent. Say that, and look again "
                "before saying it moved." + caution)

    @tool(TOOL_NAME)
    def calendar_edit(action: str, config: RunnableConfig, title: str = "", start: str = "", end: str = "",
                      calendar: str = "", where: str = "", notes: str = "", event: str = "", day: str = "",
                      event_start: str = "") -> str:
        """Add an event to Chris's calendar, or change one that is on it. To see what is on his calendar,
        use calendar_events.

        action: "add" or "change". There is no remove: taking an event off his calendar is his to do.
        title: for add, the event's title. For change, a new title (leave it empty to keep the title).
        start: when it starts, in Eastern time: "2026-12-20 15:00" for a time, or "2026-12-20" for an
          all-day event. For change, leave it empty to keep the time.
        end: when it ends: "2026-12-20 16:00" or just "16:00" for a timed event (an hour after the start if
          left empty; a time at or before the start means the next day), or the last day for an all-day
          event ("2026-12-22"; the start day if left empty). A changed start with no end keeps the length.
        calendar: which of his calendars, when he names one. For add, left empty, the first of them; for
          change, left empty, all of them are searched.
        where: the place, if there is one.
        notes: anything else to keep with the event.
        event: for change, the event's title as the calendar shows it now.
        day: for change, the day it starts on now ("2026-12-20"), so the right one is found. Left empty,
          the next one with that title is looked for, up to a year ahead.
        event_start: for change, when two events with that title start the same day: the time this one
          starts now ("15:00").

        A change replaces the whole event; details Home Assistant doesn't show me, like guests or
        reminders, may not survive on a calendar from an outside account. What comes back says what the
        calendar holds after the write, read back from it. If a change can't be made there, it says why;
        tell him what it said.
        """
        identity = identity_from_config(config)
        if not owner:
            return NO_OWNER
        if str(identity.get("user_id") or "") != owner:
            return REFUSAL
        why = refusal_for(owner, TOOL_NAME, identity, unsure_voice=unsure_voice)
        if why is not None:
            return why
        if identity.get("unattended") or str(identity.get("platform") or "").strip().lower() == "wake":
            return NOT_ATTENDED
        act = str(action or "").strip().lower()
        if act in REMOVE_WORDS or any(w in act for w in REMOVE_WORDS):
            return ("Not done: I don't take events off his calendar. Removing one is his to do, as with his "
                    "other things. Nothing was changed. Tell him which one, and he can remove it.")
        if act not in ("add", "change"):
            return f"Not done: there is no '{action}' here. Use add or change. Nothing was changed."
        asked = str(calendar or "").strip()
        named = _which(asked) if asked else None
        if asked and named is None:
            names = ", ".join(_label(e) for e in entities)
            return f"Not done: I can write only to his {names} calendar{'s' if len(entities) > 1 else ''}. Nothing was changed."
        try:
            if act == "add":
                return _add(named or entities[0], title, start, end, where, notes)
            return _change(named, event, day, event_start, title, start, end, where, notes)
        except Exception as e:                    # never raise out of a tool: it would end her turn
            log.warning("calendar_edit failed", exc_info=True)
            return f"Not done: something went wrong here ({type(e).__name__}). Nothing more was changed."

    return calendar_edit
