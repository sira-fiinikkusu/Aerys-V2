"""manage_list — the household's real to-do lists, driven by her.

Owner-commissioned 2026-08-08 with two explicit requirements: she must be
CONSISTENT about lists (one canonical shopping list, one canonical task list —
never freelancing items into note slots or invented lists), and the lists must
be visible on phones at the store. Both fall out of using Home Assistant's
native todo entities: the companion app ships a To-do panel (store visibility
for free), and this tool only accepts the configured list names, so there is
nowhere else for an item to go.

A list named in DATED (owner 12/31: hold up a container, "remember this, I made it today", and
later "what's in the fridge, how old is it?") keeps the day each thing went in, in the item's own
description, so the age is counted from what was said and never from her memory.

Rides the HOME half of the action stack (existing allowlist gates who can
ask). All four verbs map to HA todo services; reads use return_response.

Failure posture: ToolNode contract — honest strings, never raises. Never
claim a list changed unless HA said so.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from datetime import date, timedelta

import httpx

from aerys_v2.tools.dinners import parse_day, say_day

log = logging.getLogger(__name__)

ITEM_MAX = 100  # sane cap; todo summaries are short lines, not documents
DATED = frozenset({"fridge", "freezer"})  # lists whose things have an age
_SINCE = re.compile(r"\bsince (\d{4}-\d\d-\d\d)\b")

DATED_DOC = """
        {names}: what is in it and since when. CALL THIS TOOL, not a memory, for "remember this, I made
        it today", "this went in the fridge yesterday", "what leftovers do we have?", "how old is the
        chili?", "we finished the soup" (complete: it comes off). When they mean a thing in their hand
        and don't name it, look at it first. Say how old a thing is from "show", in days.
        day: only for {names}: the day it was made or put in, as they said it ("today", "yesterday",
        "monday", "3 days ago", "2026-12-28"). Empty = today.
"""


def past_day(text: str, today: date) -> date | None:
    """The day a thing was made: never one to come ("monday" is the last one). None when the words are no day."""
    t = " ".join((text or "").lower().split()).strip(".")
    if t in ("", "just now", "this morning", "this afternoon"):
        return today
    if t in ("yesterday", "last night", "yesterday evening"):
        return today - timedelta(days=1)
    m = re.fullmatch(r"(\d{1,3}|a|one|two|three|four|five|six|seven) (day|week)s? ago", t)
    if m:
        n = int(m[1]) if m[1].isdigit() else {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}[m[1]]
        return today - timedelta(days=n * (7 if m[2] == "week" else 1))
    t = re.sub(r"^last ", "", t)
    d = parse_day(t, today)
    if d is None or d <= today:
        return d
    if re.fullmatch(r"\d{4}-\d\d-\d\d", t) or t.startswith(("tomorrow", "tmrw", "next ")):
        return None
    if (d - today).days < 7 and re.fullmatch(r"(?:on |this )?[a-z]+(?: night| evening)?", t):
        return d - timedelta(days=7)
    return d.replace(year=d.year - 1) if (d.month, d.day) != (2, 29) else None


def _age(item: dict, today: date) -> tuple[date | None, str]:
    m = _SINCE.search(str(item.get("description") or ""))
    try:
        d = date.fromisoformat(m[1]) if m else None
    except ValueError:
        d = None
    if d is None or d > today:
        return None, "no day noted"
    n = (today - d).days
    return d, "since today" if n == 0 else f"since {say_day(d, today)}, {n} day{'' if n == 1 else 's'} old"


def lists_map(csv: str) -> dict[str, str]:
    """Parse HA_TODO_LISTS ('shopping=todo.shopping_list,tasks=todo.tasks')."""
    out: dict[str, str] = {}
    for pair in csv.split(","):
        if "=" in pair:
            name, entity = pair.split("=", 1)
            if name.strip() and entity.strip():
                out[name.strip().lower()] = entity.strip()
    return out


def build_todo_tool(
    *,
    base_url: str,
    token: str,
    lists: dict[str, str],
    client: httpx.Client | None = None,
    today_fn: Callable[[], date] | None = None,
):
    """Close over config and return the manage_list tool (test seam: inject
    an httpx.Client on a MockTransport)."""
    from langchain_core.tools import tool

    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    http = client or httpx.Client(timeout=10.0)
    known = ", ".join(sorted(lists))
    dated = sorted(DATED & set(lists))
    if today_fn is None:
        from aerys_v2.tools.chores import house_today as today_fn

    def _call(service: str, entity: str, extra: dict, *, respond: bool = False):
        url = f"{base}/api/services/todo/{service}"
        if respond:
            url += "?return_response=true"
        r = http.post(url, headers=headers, json={"entity_id": entity, **extra})
        r.raise_for_status()
        return r

    def _items(entity: str) -> list[dict]:
        r = _call("get_items", entity, {}, respond=True)
        return ((r.json().get("service_response") or {}).get(entity, {}).get("items", []))

    def _dated(act: str, lname: str, entity: str, text: str, day: str) -> str:
        """The same four verbs on a list whose things have an age."""
        today = today_fn()
        have = [i for i in _items(entity) if i.get("status") != "completed"]
        if act == "show":
            if not have:
                return f"The {lname} list is empty."
            aged = sorted(((*_age(i, today), i.get("summary", "")) for i in have), key=lambda x: (x[0] is None, x[0] or today))
            return f"The {lname} list, oldest first:\n" + "\n".join(f"- {name} ({age})" for _, age, name in aged)
        if act == "add":
            when = past_day(day, today)
            if when is None:
                return f"Not added: '{day}' is no day it could have been made. Ask them which day, or leave it empty for today."
            if any(str(i.get("summary", "")).casefold() == text.casefold() for i in have):
                text = f"{text[:ITEM_MAX - 9]} ({when.strftime('%b')} {when.day})"     # a second pot of the same: told apart by its day
            _call("add_item", entity, {"item": text, "description": f"since {when.isoformat()}"})
            return f"Added to the {lname} list: {text} (since {say_day(when, today)})"
        bare = re.sub(r"\s*\((?:since|no day noted)[^()]*(?:\([^()]*\)[^()]*)?\)$", "", text)
        hit = next((i for i in have if str(i.get("summary", "")).casefold() in (text.casefold(), bare.casefold())), None)
        if hit is None:
            return (f"'{text}' is not on the {lname} list. Nothing was taken off. On it: "
                    + (", ".join(str(i.get("summary", "")) for i in have) or "nothing") + ".")
        _call("remove_item", entity, {"item": hit.get("uid") or hit["summary"]})
        return f"Removed from the {lname} list: {hit['summary']}"

    def manage_list(action: str, list_name: str, item: str = "", day: str = "") -> str:
        """Manage the household's to-do lists (shopping list, tasks).

        CALL THIS TOOL whenever the user asks to add something to the
        shopping list or tasks ("add milk to the list", "put batteries on
        the shopping list", "what's on the list?", "cross off eggs",
        "we got the milk"). These lists show on the family's phones and the
        e-ink displays — this tool is the ONLY correct place for list items;
        never put list items in the sticky note instead.

        action: one of "add", "remove", "complete", "show".
        list_name: which list — "shopping" or "tasks".
        item: the item text (required for add/remove/complete). Use the
        exact item text from "show" when removing or completing.
        """
        act = (action or "").strip().lower()
        lname = (list_name or "").strip().lower()
        entity = lists.get(lname)
        if entity is None:
            return f"Unknown list '{list_name}'. The lists I manage are: {known}."

        text = (item or "").strip()
        if len(text) > ITEM_MAX:
            return (
                f"That item is {len(text)} characters — list items are short "
                f"lines (max {ITEM_MAX}). Shorten it, or put long content in a note."
            )

        try:
            if lname in DATED and act in ("show", "add", "remove", "complete") and (text or act == "show"):
                return _dated(act, lname, entity, text, day)
            if act == "show":
                items = _items(entity)
                if not items:
                    return f"The {lname} list is empty."
                lines = []
                for it in items:
                    mark = "x" if it.get("status") == "completed" else " "
                    lines.append(f"[{mark}] {it.get('summary', '')}")
                return f"The {lname} list:\n" + "\n".join(lines)

            if not text:
                return f"'{act}' needs the item text — which item on {lname}?"

            if act == "add":
                _call("add_item", entity, {"item": text})
                return f"Added to the {lname} list: {text}"
            if act == "remove":
                _call("remove_item", entity, {"item": text})
                return f"Removed from the {lname} list: {text}"
            if act == "complete":
                _call("update_item", entity, {"item": text, "status": "completed"})
                return f"Checked off on the {lname} list: {text}"
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 500 and act in ("remove", "complete"):
                # HA 500s when the summary doesn't match an item — the usual
                # cause is paraphrase; steer the model to exact text.
                return (
                    f"Home Assistant couldn't find '{text}' on the {lname} list. "
                    "Call show first and use the item's exact text."
                )
            return f"The {lname} list change FAILED — Home Assistant said: {e}."
        except httpx.HTTPError as e:
            return f"Home Assistant is unreachable right now ({e})."

        return f"Unknown action '{action}'. Valid actions: add, remove, complete, show."

    doc = manage_list.__doc__ or ""
    if dated:
        doc = doc.replace("shopping list, tasks).", "shopping list, tasks, what is in the " + " and the ".join(dated) + ").", 1)
        doc = doc.replace('"shopping" or "tasks".', "one of " + known + ".", 1).rstrip() + "\n" + DATED_DOC.format(names=" and ".join(f'"{n}"' for n in dated))
    manage_list.__doc__ = doc
    return tool(manage_list)
