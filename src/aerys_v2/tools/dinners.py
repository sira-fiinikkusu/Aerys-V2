"""dinners: the house's dinner plan, the same one the hallway planner shows.

Owner ask 11/29 ("change dinners by voice"), the full version allowed 11/30 ("yeah this is allowed"): she
reads, sets, changes and clears dinners. The planner keeps them on one Home Assistant calendar
(HA_DINNER_CALENDAR, e.g. "calendar.dinner"): a dinner is ONE all-day event on its day whose title is the
dish, exactly what the planner itself writes (calendar.create_event with start_date / end_date the next day).

Setting a day that is empty creates that event. Setting a day that already has a dinner CHANGES that event
(Home Assistant's websocket calendar/event/update), so the day never ends up with two dinners. Clearing
deletes it (calendar/event/delete). Both are websocket calls because Home Assistant offers no service for
them. A day that somehow holds more than one dinner is never guessed between.

It can touch the one configured calendar and nothing else. Days in the past are not changed (the plan for
a day that is over is history). Failure posture: honest strings, never raises; never says a dinner changed
unless Home Assistant accepted the change.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from urllib.parse import urlencode

import httpx

log = logging.getLogger(__name__)

DISH_MAX = 80
AHEAD_MAX = 60            # how far ahead a dinner may be set or read, in days
SHOW_DAYS = 7
DAY_NAMES = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]   # date.weekday() order
DAY_SHORT = {"mon": 0, "tue": 1, "tues": 1, "wed": 2, "weds": 2, "thu": 3, "thur": 3, "thurs": 3, "fri": 4,
             "sat": 5, "sun": 6}
MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def say_day(d: date, today: date) -> str:
    """'Thu Dec 3', with (today) / (tomorrow) when it is."""
    text = d.strftime("%a %b ") + str(d.day)
    if d == today:
        return text + " (today)"
    if d == today + timedelta(days=1):
        return text + " (tomorrow)"
    return text


def parse_day(text: str, today: date) -> date | None:
    """'today', 'tonight', 'tomorrow', 'thursday' (the coming one; today counts), 'next thursday' (the coming
    one, or a week out when today is Thursday), '2026-12-05', 'december 5', 'dec 5th', '12/5' (this year, or
    next year once that date has gone by). None when the words are not a day."""
    t = (text or "").strip().lower().rstrip(".")
    t = re.sub(r"\s+", " ", t)
    if t in ("today", "tonight", "this evening", "now"):
        return today
    if t in ("tomorrow", "tomorrow night", "tmrw"):
        return today + timedelta(days=1)
    m = re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)", t)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            return None
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})", t)
    if m:
        return _month_day(int(m[1]), int(m[2]), today)
    m = re.fullmatch(r"([a-z]+)\.? (\d{1,2})(?:st|nd|rd|th)?", t)
    if m and m[1][:3] in MONTHS:
        return _month_day(MONTHS[m[1][:3]], int(m[2]), today)
    nxt = t.startswith("next ")
    word = re.sub(r"^(?:next|this|on) ", "", t)
    word = re.sub(r" ?(?:night|evening)$", "", word)
    if word.endswith("s") and word[:-1] in DAY_NAMES:          # "thursdays" said for one day
        word = word[:-1]
    wd = DAY_NAMES.index(word) if word in DAY_NAMES else DAY_SHORT.get(word)
    if wd is None:
        return None
    ahead = (wd - today.weekday()) % 7
    if nxt and ahead == 0:
        ahead = 7                  # "next thursday" said on a Thursday is a week out; otherwise the coming one
    return today + timedelta(days=ahead)


def _month_day(month: int, day: int, today: date) -> date | None:
    """A month and day with no year: this year's, unless it went by more than a month ago, then next year's (so
    "nov 30" said on Dec 1 is yesterday, which has passed, not a date a year out)."""
    try:
        d = date(today.year, month, day)
    except ValueError:
        return None
    if d >= today - timedelta(days=31):
        return d
    try:
        return date(today.year + 1, month, day)
    except ValueError:
        return None


def _days(ev, tz) -> tuple[date, date] | None:
    """The first and last day an event covers, on the house's clock; None when it can't be read. All-day ends are
    exclusive in Home Assistant (a one-day dinner ends the next day)."""
    if not isinstance(ev, dict):
        return None
    s, e = ev.get("start") or {}, ev.get("end") or {}
    try:
        if s.get("date"):
            first = date.fromisoformat(s["date"])
            last = date.fromisoformat(e["date"]) - timedelta(days=1) if e.get("date") else first
            return first, max(first, last)
        if s.get("dateTime"):
            a = datetime.fromisoformat(s["dateTime"])
            b = datetime.fromisoformat(e["dateTime"]) if e.get("dateTime") else a
            a = (a if a.tzinfo else a.replace(tzinfo=tz)).astimezone(tz)
            b = (b if b.tzinfo else b.replace(tzinfo=tz)).astimezone(tz)
            return a.date(), max(a.date(), (b - timedelta(microseconds=1)).date())
    except (ValueError, TypeError, KeyError):
        return None
    return None


def plain_dinner(ev: dict) -> bool:
    """A dinner the tool may change or delete: all-day, exactly one day, not part of a repeating series. Anything
    else on the calendar (a repeating "Taco Tuesday", a trip over several days, a timed event) is never touched:
    deleting or editing a repeating event by its id alone hits the WHOLE series (12/01 review)."""
    s, e = ev.get("start") or {}, ev.get("end") or {}
    if ev.get("rrule") or ev.get("recurrence_id") or not s.get("date") or not e.get("date"):
        return False
    try:
        return date.fromisoformat(e["date"]) == date.fromisoformat(s["date"]) + timedelta(days=1)
    except ValueError:
        return False


def _why_not(ev: dict) -> str:
    if ev.get("rrule") or ev.get("recurrence_id"):
        return "it repeats"
    if not (ev.get("start") or {}).get("date"):
        return "it has a time"
    return "it spans several days"


def _ws_call_default(base_url: str, token: str, timeout_s: float = 8.0) -> Callable[[dict], tuple[bool, object]]:
    """One Home Assistant websocket command per call: connect, authenticate, send, read the answer, close.
    Returns (success, result or error message)."""
    def call(payload: dict) -> tuple[bool, object]:
        from websockets.sync.client import connect

        url = base_url.rstrip("/").replace("http", "ws", 1) + "/api/websocket"
        with connect(url, open_timeout=timeout_s, close_timeout=1.0, max_size=None) as ws:
            ws.recv(timeout=timeout_s)                                   # auth_required
            ws.send(json.dumps({"type": "auth", "access_token": token}))
            if json.loads(ws.recv(timeout=timeout_s)).get("type") != "auth_ok":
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


def build_dinners_tool(*, base_url: str, token: str, entity: str, today_fn: Callable[[], date],
                       client: httpx.Client | None = None, ws_call: Callable[[dict], tuple[bool, object]] | None = None):
    """Close over config and return the dinners tool. today_fn() -> the house's local date.
    Test seams: an httpx.Client on a MockTransport, and ws_call(payload) -> (success, result)."""
    from langchain_core.tools import tool

    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    http = client or httpx.Client(timeout=10.0)
    ws = ws_call or _ws_call_default(base_url, token)

    def _events(first: date, last: date) -> dict[date, list[dict]]:
        """The all-day dinners on each day from first to last, read off the calendar."""
        # the window in the house's own time zone, offset included (urlencode keeps the '+' intact)
        from zoneinfo import ZoneInfo

        tz = ZoneInfo("America/New_York")
        q = urlencode({"start": datetime.combine(first, time(0), tz).isoformat(),
                       "end": datetime.combine(last + timedelta(days=1), time(0), tz).isoformat()})
        r = http.get(f"{base}/api/calendars/{entity}?{q}", headers=headers)
        r.raise_for_status()
        try:
            rows = r.json()
        except ValueError as e:                 # a 200 that is not JSON (a proxy's error page)
            raise httpx.DecodingError(f"unreadable answer: {e}") from e
        # Every event is filed under EVERY day it covers (12/01 review: filing by its start day alone let a set
        # shrink a trip or add a second dinner beside it). Timed events count by the house's clock.
        out: dict[date, list[dict]] = {}
        for ev in rows if isinstance(rows, list) else []:
            span = _days(ev, tz)
            if span is None:
                continue
            d = max(span[0], first)
            while d <= min(span[1], last):
                out.setdefault(d, []).append(ev)
                d += timedelta(days=1)
        return out

    def _ws(payload: dict) -> str | None:
        """None when Home Assistant accepted it; otherwise what it said."""
        try:
            ok, res = ws(payload)
        except Exception as e:                  # unreachable, timed out, closed under us
            raise httpx.ConnectError(str(e) or type(e).__name__) from e
        return None if ok else str(res)

    @tool
    def dinners(action: str = "show", day: str = "", dish: str = "") -> str:
        """The house's dinner plan, as shown on the hallway planner (one dinner per day).

        CALL THIS TOOL for anything about dinners: "what's for dinner tonight?", "what are we having this
        week?", "make Thursday tacos", "change tomorrow's dinner to pizza", "we're doing leftovers on
        Friday", "clear Saturday's dinner". Setting a day that already has a dinner replaces it.

        action: "show", "set" or "clear".
        day: which day. "today"/"tonight", "tomorrow", a weekday ("thursday" = the coming one, today
        counts), "next thursday", or a date ("2026-12-05", "december 5"). For "show", leave it empty
        to see the next 7 days.
        dish: only for "set": what's for dinner, as he said it ("Tacos", "Leftovers", "On your own").
        """
        act = (action or "show").strip().lower().replace("-", "_").replace(" ", "_")
        act = {"add": "set", "change": "set", "plan": "set", "remove": "clear", "delete": "clear", "list": "show"}.get(act, act)
        today = today_fn()
        try:
            if act not in ("show", "set", "clear"):
                return f"Not done: unknown action '{action}'. Use show, set or clear."
            when = parse_day(day, today) if (day or "").strip() else None
            if (day or "").strip() and when is None:
                return (f"Not done: I could not read '{day}' as a day. Say it like 'tonight', 'tomorrow', "
                        "'thursday' or 'december 5'.")
            if when is not None and when > today + timedelta(days=AHEAD_MAX):
                return f"Not done: that is more than {AHEAD_MAX} days out."
            if act == "show":
                first, last = (when, when) if when else (today, today + timedelta(days=SHOW_DAYS - 1))
                plan = _events(first, last)
                lines = []
                d = first
                while d <= last:
                    names = [str(e.get("summary") or "").strip() or "(untitled)" for e in plan.get(d, [])]
                    lines.append(f"  {say_day(d, today)}: " + (" / ".join(names) if names else "nothing planned"))
                    d += timedelta(days=1)
                return "Dinners:\n" + "\n".join(lines)
            if when is None:
                return f"Not done: '{act}' needs the day."
            if when < today:
                return f"Not done: {say_day(when, today)} has passed; its dinner stays as it was."
            have = _events(when, when).get(when, [])
            label = say_day(when, today)
            odd = [e for e in have if not plain_dinner(e)]
            if odd:
                e = odd[0]
                return (f"Not done: {label} is covered by '{str(e.get('summary') or '').strip()}', which isn't a single "
                        f"day's dinner ({_why_not(e)}), so I won't touch it. Change that one in the calendar itself.")
            if act == "clear":
                if not have:
                    return f"Nothing to clear: no dinner is planned for {label}."
                gone = []
                for ev in have:
                    said = _ws({"type": "calendar/event/delete", "entity_id": entity, "uid": ev.get("uid")})
                    if said is not None:
                        return f"The dinner change FAILED — Home Assistant said: {said}." + (
                            f" (Cleared before that: {', '.join(gone)}.)" if gone else "")
                    gone.append(str(ev.get("summary") or "").strip() or "(untitled)")
                return f"Cleared dinner for {label} (was {' / '.join(gone)})."
            text = re.sub(r"\s+", " ", (dish or "")).strip()
            if not text:
                return "Not done: 'set' needs the dish."
            if len(text) > DISH_MAX:
                return f"Not done: a dinner is a short line (at most {DISH_MAX} characters)."
            if len(have) > 1:
                names = " / ".join(str(e.get("summary") or "").strip() for e in have)
                return (f"Not done: {label} already has {len(have)} dinners ({names}), and I can't tell which one "
                        "to change. Clear that day first, then set it.")
            if have and str(have[0].get("summary") or "").strip().lower() == text.lower():
                return f"Already planned: {label} is {have[0].get('summary')}."
            span = {"dtstart": when.isoformat(), "dtend": (when + timedelta(days=1)).isoformat()}
            if have:
                old = str(have[0].get("summary") or "").strip()
                said = _ws({"type": "calendar/event/update", "entity_id": entity, "uid": have[0].get("uid"),
                            "event": {"summary": text, **span}})
                if said is not None:
                    return f"The dinner change FAILED — Home Assistant said: {said}."
                return f"Changed dinner for {label}: {old} → {text}."
            r = http.post(f"{base}/api/services/calendar/create_event", headers=headers,
                          json={"entity_id": entity, "summary": text, "start_date": span["dtstart"], "end_date": span["dtend"]})
            r.raise_for_status()
            return f"Set dinner for {label}: {text}."
        # The same words the lists use, so a failure is recorded and judged as a failure, not as a refusal.
        except httpx.HTTPStatusError as e:
            if act == "show":
                return f"Reading the dinner plan FAILED — Home Assistant said: {e}."      # the words turns.py counts as a failure
            return f"The dinner change FAILED — Home Assistant said: {e}."
        except httpx.HTTPError as e:
            return f"Home Assistant is unreachable right now ({e})."

    return dinners
