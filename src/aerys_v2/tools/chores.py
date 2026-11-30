"""chores: the household's chore lists, the same ones the hallway planner shows.

Owner ask 11/29: she adds and checks off chores by voice. Each person has a Home Assistant to-do list
(HA_CHORE_LISTS, 'robin=todo.robin_chores,chris=todo.chris_chores'). The planner keeps a chore's repeat
and its ticks in the item's own description, so they travel with the chore whoever reads the list:

    repeat:mon,thu                      due on those days, every week
    repeat:mon,thu|done:2026-11-30      and ticked on that day this week
    (no description)                    a one-time chore

This module writes exactly that format, with the planner's own rules (the week starts on Sunday; only
this week's ticks are kept), so the wall and her words never disagree. A plain tick through
manage_list would mark a repeating chore finished for good; this tool adds today's date instead.

It can touch the configured chore lists and nothing else. Failure posture: honest strings, never
raises; never says a chore changed unless Home Assistant accepted the change.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta

import httpx

log = logging.getLogger(__name__)

DOW = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"]          # the planner's order (Sunday first)
DAY_WORDS = {"sunday": 0, "monday": 1, "tuesday": 2, "wednesday": 3, "thursday": 4, "friday": 5, "saturday": 6,
             "tues": 2, "weds": 3, "thur": 4, "thurs": 4}
ITEM_MAX = 100


def house_today() -> date:
    """Today on the owner's clock, the one the planner on the wall counts by."""
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo("America/New_York")).date()


def dow(day: date) -> int:
    """Sunday = 0, as the planner counts."""
    return (day.weekday() + 1) % 7


def week_start(today: date) -> date:
    return today - timedelta(days=dow(today))


def repeat_of(description: str | None) -> list[int] | None:
    m = re.search(r"repeat:([a-z,]+)", description or "")
    if not m:
        return None
    return [DOW.index(c) for c in m.group(1).split(",") if c in DOW]


def done_dates(description: str | None) -> list[str]:
    m = re.search(r"done:([\d,-]+)", description or "")
    return sorted(d for d in m.group(1).split(",") if re.fullmatch(r"\d{4}-\d\d-\d\d", d)) if m else []


def chore_text(rep: list[int], dates: list[str], today: date) -> str:
    """The description to store: the repeat, then this week's ticks only."""
    start = week_start(today).isoformat()
    keep = sorted({d for d in dates if d >= start})
    text = "repeat:" + ",".join(DOW[i] for i in sorted(set(rep)))
    return text + ("|done:" + ",".join(keep) if keep else "")


def parse_days(days: str) -> list[int] | None:
    """'mon,thu', 'Monday and Thursday', 'every day', 'weekdays' -> day numbers. '' or 'once' -> [].
    None when some word is not a day."""
    text = (days or "").strip().lower()
    if text in ("", "once", "one time", "one-time", "no", "none"):
        return []
    if text in ("every day", "everyday", "daily", "each day"):
        return list(range(7))
    if text in ("weekdays", "every weekday"):
        return [1, 2, 3, 4, 5]
    if text in ("weekends", "every weekend"):
        return [0, 6]
    out = []
    for word in re.split(r"[\s,;/&]+|\band\b", text):
        word = word.strip(" .")
        if not word or word in ("every", "each", "on", "weekly"):
            continue                      # filler around the day names; alone it names no day (None below)
        if word.endswith("s") and word[:-1] in DAY_WORDS:
            word = word[:-1]
        if word in DAY_WORDS:
            out.append(DAY_WORDS[word])
        elif word in DOW:
            out.append(DOW.index(word))
        else:
            return None
    # "weekly" or "every" with no day named is not a one-time chore: ask which day rather than guess.
    return sorted(set(out)) if out else None


def days_said(rep: list[int]) -> str:
    names = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    if len(rep) == 7:
        return "every day"
    return "every " + ", ".join(names[i] for i in sorted(rep))


def build_chores_tool(*, base_url: str, token: str, lists: dict[str, str], today_fn,
                      client: httpx.Client | None = None):
    """Close over config and return the chores tool. today_fn() -> the house's local date.
    Test seam: inject an httpx.Client on a MockTransport."""
    from langchain_core.tools import tool

    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    http = client or httpx.Client(timeout=10.0)
    people = ", ".join(sorted(lists))

    def _call(service: str, entity: str, extra: dict, *, respond: bool = False):
        url = f"{base}/api/services/todo/{service}" + ("?return_response=true" if respond else "")
        r = http.post(url, headers=headers, json={"entity_id": entity, **extra})
        r.raise_for_status()
        return r

    def _items(entity: str) -> list[dict]:
        r = _call("get_items", entity, {}, respond=True)
        try:
            body = r.json()
        except ValueError as e:           # a 200 that is not JSON (a proxy's error page)
            raise httpx.DecodingError(f"unreadable answer: {e}") from e
        return ((body.get("service_response") or {}).get(entity, {}) or {}).get("items", []) or []

    def _line(item: dict, today: date) -> str:
        rep = sorted(set(repeat_of(item.get("description")) or []))
        name = item.get("summary", "")
        if not rep:
            return ("[x] " if item.get("status") == "completed" else "[ ] ") + name + " (one time)"
        start = week_start(today).isoformat()
        done = sorted({d for d in done_dates(item.get("description")) if d >= start})
        ticked_today = today.isoformat() in done
        due = dow(today) in rep
        mark = "[x] " if ticked_today else "[ ] "
        when = "due today" if due and not ticked_today else ("done today" if ticked_today else "not due today")
        return f"{mark}{name} ({days_said(rep)}; {when}; done {min(len(done), len(rep))} of {len(rep)} this week)"

    def _named(items: list[dict], text: str) -> list[dict]:
        want = text.strip().lower()
        return [i for i in items if (i.get("summary") or "").strip().lower() == want]

    @tool
    def chores(action: str, who: str = "", chore: str = "", days: str = "") -> str:
        """The household's chores, as shown on the hallway planner.

        CALL THIS TOOL for anything about chores: "what chores are left today?", "add take out the
        trash for Chris on Mondays", "I did the dishwasher", "mark the litter boxes done", "I didn't
        actually do it, untick it", "take vanity cleaning off the list". Never use manage_list for
        a chore: a repeating chore ticked there is marked finished for good.

        action: "show", "add", "done", "not_done" or "remove".
        who: whose chore list. For "show" leave it empty to see everyone's.
        chore: the chore's text. For done / not_done / remove use the exact text from "show".
        days: only for "add". Empty or "once" = a one-time chore. Otherwise the days it repeats
        every week: "monday", "mon,thu", "every day", "weekdays".
        """
        act = (action or "").strip().lower().replace(" ", "_").replace("-", "_")
        person = (who or "").strip().lower()
        text = (chore or "").strip()
        today = today_fn()
        try:
            if not lists:
                return "Not available: no chore lists are set up."
            if act == "show":
                if person and person not in lists:
                    return f"Not available: there is no chore list for '{who}'. The lists are: {people}."
                out = []
                for name in ([person] if person else sorted(lists)):
                    items = _items(lists[name])
                    out.append(f"{name.capitalize()}'s chores:" if items else f"{name.capitalize()} has no chores listed.")
                    out += ["  " + _line(i, today) for i in items]
                return "\n".join(out)
            if act not in ("add", "done", "not_done", "remove"):
                return f"Not done: unknown action '{action}'. Use show, add, done, not_done or remove."
            if person not in lists:
                return f"Not done: whose chore? The chore lists are: {people}."
            if not text:
                return f"Not done: '{act}' needs the chore's text."
            if len(text) > ITEM_MAX:
                return f"Not done: a chore is a short line (at most {ITEM_MAX} characters)."
            entity = lists[person]
            if act == "add":
                rep = parse_days(days)
                if rep is None:
                    return (f"Not added: I could not read '{days}' as days of the week. "
                            "Say them like 'monday' or 'mon,thu', or leave it empty for a one-time chore.")
                if _named(_items(entity), text):
                    return f"Not added: {person.capitalize()} already has a chore called '{text}'."
                extra = {"item": text}
                if rep:
                    extra["description"] = chore_text(rep, [], today)
                _call("add_item", entity, extra)
                return (f"Added to {person.capitalize()}'s chores: {text} "
                        + (f"({days_said(rep)})." if rep else "(one time)."))
            named = _named(_items(entity), text)
            if not named:
                return (f"Not done: there is no chore with exactly the text '{text}' on {person.capitalize()}'s "
                        "list. Call show and use the chore's exact text.")
            if len(named) > 1:
                return (f"Not done: {person.capitalize()} has {len(named)} chores called '{text}', and I can't tell "
                        "which one is meant. One of them has to be removed or renamed on the planner first.")
            item = named[0]
            ident = item.get("uid") or item.get("summary")
            name = item.get("summary", text)
            if act == "remove":
                _call("remove_item", entity, {"item": ident})
                return f"Removed from {person.capitalize()}'s chores: {name}"
            ticking = act == "done"
            change = {"item": ident, "status": "completed" if ticking else "needs_action"}
            rep = repeat_of(item.get("description"))
            if rep:
                t = today.isoformat()
                dates = done_dates(item.get("description"))
                dates = dates + [t] if ticking else [d for d in dates if d != t]
                change["description"] = chore_text(rep, dates, today)
            _call("update_item", entity, change)
            if ticking:
                return f"Checked off for today on {person.capitalize()}'s chores: {name}"
            return f"Unticked on {person.capitalize()}'s chores: {name}"
        # The same words manage_list uses, so a failure is recorded and judged as a failure, not as a refusal.
        except httpx.HTTPStatusError as e:
            return f"The chore list change FAILED — Home Assistant said: {e}."
        except httpx.HTTPError as e:
            return f"Home Assistant is unreachable right now ({e})."

    return chores
