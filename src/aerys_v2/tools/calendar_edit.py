"""calendar_edit: she adds events to his calendar and changes them (fence audit item 4, owner 12/14).

Kael's item 4 on the list of her limits: "Her calendar tool is read-only ... Give her add and change.
Removing an event of yours comes through you, as with your other things." The owner, 12/14: "1 through
12 is a yes your I'd do options are good."

So this tool adds and changes, and there is no remove. A request to remove, delete or cancel an event
is answered as what it is: not something she does to his calendar.

Where it can write: the calendars named in HA_CALENDAR_WRITE_ENTITIES, and only those that are also in
the read allowlist (HA_CALENDAR_ENTITIES). Nothing in Home Assistant tells his own calendar from a shared
one he can write to, so the list is named, as the read list is. Empty = the tool doesn't exist.

Who: the owner. The read is open to the household (11/29), but an event written here lands on HIS
calendar, so the write is his alone (owner_only.OWNER_ONLY, which also asks an unsure voice to lean him).
A run he isn't in (a wake-up, a job's return, her own brief) does not write here: that question is his.

How, with Home Assistant's own calls:
  add     POST /api/services/calendar/create_event (the same call the dinner plan uses)
  change  websocket calendar/event/update, by the event's uid (the same call the dinner plan uses). Home
          Assistant replaces the whole event, so everything not being changed is carried over from what
          the calendar holds. Home Assistant offers this only on calendars whose integration can change an
          event (supported_features has UPDATE_EVENT); a calendar without it says so and nothing is sent.
          An event that repeats is never changed from here: an edit by uid alone moves the whole series.

Every write goes to v2_outbox first (kind 'ha_write', executing -> succeeded / failed), and after a write
the calendar is read back, so what she says is what the calendar holds. A request that may have reached
Home Assistant without an answer is "MAY HAVE GONE", never "failed": she has no remove to clean up a
second copy, so nothing here is ever sent twice.

Times are Eastern: a time with no offset is Eastern; one with an offset is taken as given.
Failure posture: honest strings, never raises.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Callable
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import httpx
from langchain_core.runnables import RunnableConfig

from aerys_v2.services.presence import EASTERN
from aerys_v2.tools.calendar_events import _label, _parse_when

log = logging.getLogger(__name__)

TOOL_NAME = "calendar_edit"
#: The only prefix a write that is on the calendar returns (home_control's word, so the same checks read it).
WRITE_OK_PREFIX = "Done:"
#: Home Assistant took the write, but reading the calendar back did not show it.
NOT_SEEN_PREFIX = "Accepted, not seen yet:"
MAY_HAVE_GONE = "MAY HAVE GONE: the connection"      # service.MAY_HAVE_GONE and turns' failure signal read this
CREATE_EVENT, UPDATE_EVENT = 1, 4                     # Home Assistant's CalendarEntityFeature bits
LOOK_AHEAD_DAYS = 31                                  # where a change looks for the event when no day is given
DEFAULT_LENGTH = timedelta(hours=1)                   # a timed event given no end
LISTED_MAX = 8
REMOVE_WORDS = ("remove", "delete", "cancel", "clear", "drop", "erase")
NOT_ATTENDED = ("Not done: I don't write on his calendar from a run he isn't in (a wake-up or a job's "
                "return). Nothing was added or changed. Tell him what you would put on it instead.")


class NotSent(Exception):
    """The websocket command never left: no connection, or Home Assistant never took the key."""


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


def parse_when(text: str) -> tuple[datetime | None, date | None]:
    """'2026-12-20' (a day: all day) or '2026-12-20 15:00' / '2026-12-20T15:00' (a time; Eastern unless an
    offset is given). (None, None) when it isn't one of those."""
    t = re.sub(r"\s+", " ", str(text or "").strip())
    if not t:
        return None, None
    if re.fullmatch(r"\d{4}-\d\d-\d\d", t):
        try:
            return None, date.fromisoformat(t)
        except ValueError:
            return None, None
    try:
        dt = datetime.fromisoformat(t)
    except ValueError:
        return None, None
    return (dt if dt.tzinfo else dt.replace(tzinfo=EASTERN)), None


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


def _same_offset(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    """Both ends in the start's fixed UTC offset: Home Assistant refuses a start and an end in two time
    zones, which an event across a daylight-saving change would otherwise be."""
    fixed = timezone(start.utcoffset() or timedelta(0))
    return start.astimezone(fixed), end.astimezone(fixed)


def _ev_span(ev: dict) -> tuple[datetime | date, datetime | date] | None:
    s_dt, s_day = _parse_when(ev.get("start"))
    e_dt, e_day = _parse_when(ev.get("end"))
    if s_dt is not None:
        s_dt = s_dt if s_dt.tzinfo else s_dt.replace(tzinfo=EASTERN)
        e_dt = (e_dt if e_dt.tzinfo else e_dt.replace(tzinfo=EASTERN)) if e_dt is not None else s_dt
        return s_dt, e_dt
    if s_day is not None:
        return s_day, (e_day or s_day + timedelta(days=1))
    return None


def _same_title(a: object, b: object) -> bool:
    return " ".join(str(a or "").split()).casefold() == " ".join(str(b or "").split()).casefold()


def _same_start(a: datetime | date, b: datetime | date) -> bool:
    if isinstance(a, datetime) and isinstance(b, datetime):
        return a == b                      # aware datetimes compare as instants
    return not isinstance(a, datetime) and not isinstance(b, datetime) and a == b


def build_calendar_edit_tool(*, base_url: str, token: str, entities: tuple[str, ...], owner_person_id: str = "",
                             client: httpx.Client | None = None, conn_factory=None,
                             ws_call: Callable[[dict], tuple[bool, object]] | None = None,
                             now_fn: Callable[[], datetime] | None = None):
    """Close over config and return the calendar_edit tool. Test seams: an httpx.Client on a MockTransport,
    ws_call(payload) -> (success, result) (raise NotSent for a command that never left), a fake outbox
    conn_factory, and now_fn."""
    from langchain_core.tools import tool

    from aerys_v2.owner_only import refusal_for
    from aerys_v2.state import identity_from_config

    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    http = client or httpx.Client(timeout=10.0)
    ws = ws_call or _ws_call_default(base_url, token)
    now = now_fn or (lambda: datetime.now(EASTERN))

    def _outbox(payload: dict) -> int | None:
        if conn_factory is None:
            return None
        try:
            with conn_factory() as conn, conn.cursor() as cur:
                cur.execute("INSERT INTO v2_outbox (kind, payload, idempotency_key, status) "
                            "VALUES ('ha_write', %s::jsonb, %s, 'executing') RETURNING id",
                            (json.dumps(payload), str(uuid.uuid4())))
                return cur.fetchone()[0]
        except Exception:
            log.warning("calendar_edit: outbox insert failed; the write goes on unrecorded", exc_info=True)
            return None

    def _outbox_done(row: int | None, status: str, error: str | None = None) -> None:
        if row is None:
            return
        try:
            with conn_factory() as conn, conn.cursor() as cur:
                cur.execute("UPDATE v2_outbox SET status = %s, last_error = %s, attempts = attempts + 1, "
                            "updated_at = now() WHERE id = %s", (status, error, row))
        except Exception:
            log.warning("calendar_edit: outbox update failed for row %s", row, exc_info=True)

    def _which(calendar: str) -> str | None:
        want = str(calendar or "").strip().lower()
        if not want:
            return entities[0]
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

    def _events(entity: str, first: datetime, last: datetime) -> list[dict]:
        q = urlencode({"start": first.isoformat(), "end": last.isoformat()})
        r = http.get(f"{base}/api/calendars/{entity}?{q}", headers=headers)
        r.raise_for_status()
        rows = r.json()
        return [ev for ev in rows if isinstance(ev, dict)] if isinstance(rows, list) else []

    def _window(start: datetime | date, end: datetime | date) -> tuple[datetime, datetime]:
        if isinstance(start, datetime):
            return start - timedelta(minutes=1), end + timedelta(minutes=1)
        return (datetime.combine(start, time(0), EASTERN), datetime.combine(end, time(0), EASTERN))

    def _find(entity: str, summary: str, start: datetime | date, end: datetime | date,
              uid: str | None = None) -> dict | None | bool:
        """The event on the calendar with this title and start (and uid, when given). False when the
        calendar could not be read."""
        try:
            rows = _events(entity, *_window(start, end))
        except Exception:
            return False
        for ev in rows:
            span = _ev_span(ev)
            if span is None or not _same_title(ev.get("summary"), summary) or not _same_start(span[0], start):
                continue
            if uid is not None and ev.get("uid") not in (None, uid):
                continue
            return ev
        return None

    def _times(start_text: str, end_text: str, *, keep: tuple | None = None):
        """(start, end, error). start/end are both aware datetimes or both dates (end exclusive)."""
        if start_text.strip():
            s_dt, s_day = parse_when(start_text)
            if s_dt is None and s_day is None:
                return None, None, (f"Not done: I could not read '{start_text}' as a time. Give it as "
                                    "2026-12-20 15:00 for a time (Eastern), or 2026-12-20 for all day.")
            start = s_dt or s_day
        elif keep is not None:
            start = keep[0]
        else:
            return None, None, "Not done: adding an event needs its start: 2026-12-20 15:00, or 2026-12-20 for all day."
        timed = isinstance(start, datetime)
        if end_text.strip():
            et = end_text.strip()
            if timed and re.fullmatch(r"\d{1,2}:\d\d", et):
                et = f"{start.astimezone(EASTERN).date().isoformat()} {et}"
            e_dt, e_day = parse_when(et)
            if timed and e_dt is None:
                return None, None, (f"Not done: the start is a time, so the end must be one too "
                                    f"('{end_text}' isn't). Give it as 2026-12-20 16:00 or 16:00.")
            if not timed and e_day is None:
                return None, None, (f"Not done: an all-day event ends on a day ('{end_text}' isn't one). "
                                    "Give its last day, as 2026-12-22.")
            end = e_dt if timed else e_day + timedelta(days=1)          # she names the last day; HA's end is the day after
        elif keep is not None and isinstance(keep[0], datetime) == timed:
            end = start + (keep[1] - keep[0])                           # a moved event keeps its length
        else:
            end = start + DEFAULT_LENGTH if timed else start + timedelta(days=1)
        if end <= start:
            return None, None, "Not done: the end comes before the start. Nothing was sent."
        return start, end, None

    def _sent(e: Exception) -> bool:
        """Could the request have reached Home Assistant? Only a failure to connect says it did not."""
        return not isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout, NotSent))

    def _add(entity: str, title: str, start_text: str, end_text: str, where: str, notes: str) -> str:
        summary = " ".join(str(title or "").split())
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
        have = _find(entity, summary, start, end)
        if isinstance(have, dict):
            return f"Already on the {label} calendar: {summary}, {say_span(start, end)}. Nothing was added."
        body: dict[str, Any] = {"entity_id": entity, "summary": summary}
        if isinstance(start, datetime):
            s, e = _same_offset(start, end)
            body.update(start_date_time=s.isoformat(), end_date_time=e.isoformat())
        else:
            body.update(start_date=start.isoformat(), end_date=end.isoformat())
        if where.strip():
            body["location"] = where.strip()
        if notes.strip():
            body["description"] = notes.strip()
        when = say_span(start, end)
        row = _outbox({"op": "calendar_add", "entity": entity, "summary": summary,
                       "start": str(start), "end": str(end)})
        try:
            r = http.post(f"{base}/api/services/calendar/create_event", headers=headers, json=body)
        except Exception as e:
            _outbox_done(row, "failed", ("sent, no answer: " if _sent(e) else "not sent: ") + type(e).__name__)
            if _sent(e):
                return (f"{MAY_HAVE_GONE} to Home Assistant broke ({type(e).__name__}) after the event was sent, "
                        f"so {summary} ({when}) may or may not be on the {label} calendar. Read the calendar "
                        "before saying either, and don't add it again unless it isn't there.")
            return f"Not done: Home Assistant is unreachable right now ({type(e).__name__}). Nothing was added."
        if r.status_code != 200:
            _outbox_done(row, "failed", str(r.status_code))
            return (f"Not done: Home Assistant refused the event ({r.status_code}): {r.text[:300]} "
                    "Nothing was added.")
        _outbox_done(row, "succeeded")
        seen = _find(entity, summary, start, end)
        if isinstance(seen, dict):
            span = _ev_span(seen) or (start, end)
            loc = str(seen.get("location") or "").strip()
            return (f"{WRITE_OK_PREFIX} on the {label} calendar now: {seen.get('summary') or summary}, "
                    f"{say_span(*span)}" + (f", at {loc}" if loc else "") + ". Read back from the calendar.")
        return (f"{NOT_SEEN_PREFIX} Home Assistant took {summary} ({when}) for the {label} calendar, but reading "
                "the calendar back it isn't showing yet. Say that, and look again before saying it's there; "
                "don't add it again unless it still isn't there.")

    def _change(entity: str, event: str, day: str, title: str, start_text: str, end_text: str,
                where: str, notes: str) -> str:
        label = _label(entity)
        name = " ".join(str(event or "").split())
        if not name:
            return ("Not done: say which event to change: its title as the calendar shows it (event), "
                    "and the day it is on now (day) if you know it.")
        if not any(str(x or "").strip() for x in (title, start_text, end_text, where, notes)):
            return "Not done: nothing to change was given (a new title, start, end, place or notes)."
        if day.strip():
            _, on = parse_when(day.strip()[:10])
            if on is None:
                return f"Not done: I could not read '{day}' as a day. Give it as 2026-12-20."
            first = datetime.combine(on, time(0), EASTERN)
            last = first + timedelta(days=1)
        else:
            first = now()
            last = first + timedelta(days=LOOK_AHEAD_DAYS)
        feats = _features(entity)
        if feats is not None and not feats & UPDATE_EVENT:
            return (f"Not done: Home Assistant can't change events on the {label} calendar: that calendar's "
                    "connection to Home Assistant takes new events but has no way to change one. Nothing "
                    "was changed. Tell him; he can move it himself.")
        try:
            rows = _events(entity, first, last)
        except httpx.TransportError as e:
            return (f"Not done: Home Assistant is unreachable right now ({type(e).__name__}), so I couldn't find "
                    "the event. Nothing was changed.")
        except Exception as e:
            return f"Not available: I couldn't read the {label} calendar to find it ({type(e).__name__}). Nothing was changed."
        hits = [ev for ev in rows if _same_title(ev.get("summary"), name)]
        where_looked = f"on {_fmt_d(first.date())}" if day.strip() else f"in the next {LOOK_AHEAD_DAYS} days"
        if not hits:
            titles = sorted({str(ev.get("summary") or "").strip() for ev in rows if ev.get("summary")})[:LISTED_MAX]
            return (f"Not found: nothing called '{name}' on the {label} calendar {where_looked}."
                    + (f" What is there: {'; '.join(titles)}." if titles else "") + " Nothing was changed.")
        if any(h.get("rrule") or h.get("recurrence_id") for h in hits):
            # a weekly series shows as several events of one title: said as what it is, not as "which day"
            return (f"Not done: '{name}' repeats, and a change from here would move every one of them. Nothing "
                    "was changed. Tell him; he can change that one in his calendar.")
        if len(hits) > 1:
            whens = "; ".join(say_span(*s) for s in (_ev_span(h) for h in hits[:LISTED_MAX]) if s)
            return (f"Not done: {len(hits)} events are called '{name}' {where_looked} ({whens}). Say which day "
                    "and I'll change that one. Nothing was changed.")
        ev = hits[0]
        old = _ev_span(ev)
        uid = str(ev.get("uid") or "")
        if old is None or not uid:
            return f"Not done: the {label} calendar didn't give me what I need to change '{name}'. Nothing was changed."
        start, end, err = _times(start_text, end_text, keep=old)
        if err:
            return err
        summary = " ".join(str(title or "").split()) or str(ev.get("summary") or name)
        new_loc = where.strip() or str(ev.get("location") or "").strip()
        new_notes = notes.strip() or str(ev.get("description") or "").strip()
        if (summary == str(ev.get("summary") or "") and _same_start(start, old[0]) and end == old[1]
                and new_loc == str(ev.get("location") or "").strip()
                and new_notes == str(ev.get("description") or "").strip()):
            return f"Already so: {summary} on the {label} calendar is {say_span(start, end)}. Nothing was changed."
        if isinstance(start, datetime):
            s, e = _same_offset(start, end)
            span = {"dtstart": s.isoformat(), "dtend": e.isoformat()}
        else:
            span = {"dtstart": start.isoformat(), "dtend": end.isoformat()}
        body: dict[str, Any] = {"summary": summary, **span}
        if new_loc:
            body["location"] = new_loc
        if new_notes:
            body["description"] = new_notes
        before = f"{ev.get('summary') or name}, {say_span(*old)}"
        row = _outbox({"op": "calendar_change", "entity": entity, "uid": uid,
                       "before": {"summary": ev.get("summary"), "start": str(old[0]), "end": str(old[1])},
                       "after": {"summary": summary, "start": str(start), "end": str(end)}})
        try:
            ok, said = ws({"type": "calendar/event/update", "entity_id": entity, "uid": uid, "event": body})
        except Exception as e:
            _outbox_done(row, "failed", ("sent, no answer: " if _sent(e) else "not sent: ") + type(e).__name__)
            if _sent(e):
                return (f"{MAY_HAVE_GONE} to Home Assistant broke ({type(e).__name__}) after the change was sent, "
                        f"so {before} may or may not have moved. Read the calendar before saying either.")
            return f"Not done: Home Assistant is unreachable right now ({type(e).__name__}). Nothing was changed."
        if not ok:
            _outbox_done(row, "failed", str(said)[:300])
            return f"Not done: Home Assistant refused the change: {said}. Nothing was changed."
        _outbox_done(row, "succeeded")
        seen = _find(entity, summary, start, end, uid=uid)
        now_is = f"{summary}, {say_span(start, end)}"
        if isinstance(seen, dict):
            span2 = _ev_span(seen) or (start, end)
            return (f"{WRITE_OK_PREFIX} changed on the {label} calendar: {before} is now "
                    f"{seen.get('summary') or summary}, {say_span(*span2)}. Read back from the calendar.")
        return (f"{NOT_SEEN_PREFIX} Home Assistant took the change ({before} to {now_is}) on the {label} "
                "calendar, but reading the calendar back it isn't showing yet. Say that, and look again "
                "before saying it moved.")

    @tool(TOOL_NAME)
    def calendar_edit(action: str, config: RunnableConfig, title: str = "", start: str = "", end: str = "",
                      calendar: str = "", where: str = "", notes: str = "", event: str = "", day: str = "") -> str:
        """Add an event to Chris's calendar, or change one that is on it. To see what is on his calendar,
        use calendar_events.

        action: "add" or "change". There is no remove: taking an event off his calendar is his to do.
        title: for add, the event's title. For change, a new title (leave it empty to keep the title).
        start: when it starts, in Eastern time: "2026-12-20 15:00" for a time, or "2026-12-20" for an
          all-day event. For change, leave it empty to keep the time.
        end: when it ends: "2026-12-20 16:00" or just "16:00" for a timed event (an hour after the start if
          left empty), or the last day for an all-day event ("2026-12-22"; the start day if left empty).
          A changed start with no end keeps the event's length.
        calendar: which of his calendars, when he names one. Left empty, the first of them.
        where: the place, if there is one.
        notes: anything else to keep with the event.
        event: for change, the event's title as the calendar shows it now.
        day: for change, the day it is on now ("2026-12-20"), so the right one is found. Left empty, the
          next 31 days are searched.

        What comes back says what the calendar holds after the write, read back from it. If a change
        can't be made there, it says why; tell him what it said.
        """
        identity = identity_from_config(config)
        why = refusal_for(owner_person_id, TOOL_NAME, identity)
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
        entity = _which(calendar)
        if entity is None:
            names = ", ".join(_label(e) for e in entities)
            return f"Not done: I can write only to his {names} calendar{'s' if len(entities) > 1 else ''}. Nothing was changed."
        try:
            if act == "add":
                return _add(entity, title, start, end, where, notes)
            return _change(entity, event, day, title, start, end, where, notes)
        except Exception as e:                    # never raise out of a tool: it would end her turn
            log.warning("calendar_edit failed", exc_info=True)
            return f"Not done: something went wrong here ({type(e).__name__}). Nothing more was changed."

    return calendar_edit
