"""calendar_events (gap #27) — offline, MockTransport all the way.

What these prove: only ALLOWLISTED calendars are ever fetched (the leak-proof
property), events merge chronologically across calendars under day headers,
all-day events render with HA's exclusive-end quirk handled, a dead calendar
degrades to a partial answer (or an honest unreachable when nothing loaded),
the days window ends at midnight, the event cap announces truncation, and an empty
window says so plainly. No network.
"""

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from aerys_v2.tools.calendar_events import (
    EVENT_CAP,
    build_calendar_tool,
    calendar_set,
)

PERSONAL = "calendar.personal"
HOME = "calendar.home"


def timed(day, start, end, summary, location=None):
    return {
        "summary": summary,
        "start": {"dateTime": f"2026-08-{day:02d}T{start}:00-04:00"},
        "end": {"dateTime": f"2026-08-{day:02d}T{end}:00-04:00"},
        "location": location,
    }


def all_day(start_day, end_day, summary):
    return {
        "summary": summary,
        "start": {"date": f"2026-08-{start_day:02d}"},
        "end": {"date": f"2026-08-{end_day:02d}"},  # HA end is EXCLUSIVE
    }


def make_tool(payloads, *, entities=(PERSONAL, HOME), fail_for=()):
    """payloads: {entity_id: [events]}; fail_for: entities answering 500."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        entity = request.url.path.rsplit("/", 1)[-1]
        seen.append(entity)
        if entity in fail_for:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json=payloads.get(entity, []))

    tool = build_calendar_tool(
        base_url="http://ha.test",
        token="tok",
        entities=entities,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return tool, seen


def test_calendar_set_parses_csv():
    assert calendar_set(" calendar.a, ,calendar.b ") == ("calendar.a", "calendar.b")
    assert calendar_set("") == ()


def test_only_allowlisted_calendars_are_fetched():
    tool, seen = make_tool({PERSONAL: [timed(10, "09:00", "10:00", "Standup")]})
    tool.invoke({"days": 7})
    # the transport only ever saw the two allowlisted entity ids — nothing else
    assert sorted(set(seen)) == sorted({PERSONAL, HOME})


def test_window_query_is_url_encoded_no_raw_plus():
    """A UTC box renders isoformat() offsets as +00:00; an unencoded '+'
    decodes as a space and HA 400s the window (found live on first deploy)."""
    queries = []

    def handler(request: httpx.Request) -> httpx.Response:
        queries.append(str(request.url.query, "ascii"))
        return httpx.Response(200, json=[])

    tool = build_calendar_tool(
        base_url="http://ha.test", token="tok", entities=(PERSONAL,),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    tool.invoke({"days": 7})
    assert queries and "start=" in queries[0] and "end=" in queries[0]
    assert "+" not in queries[0]  # any offset '+' must be %2B


def test_events_merge_across_calendars_in_time_order_with_day_headers():
    tool, _ = make_tool(
        {
            PERSONAL: [timed(11, "14:00", "15:00", "Endo appointment")],
            HOME: [
                timed(10, "18:00", "19:00", "Game night"),
                timed(11, "09:00", "09:30", "Trash pickup"),
            ],
        }
    )
    out = tool.invoke({"days": 7})
    lines = out.splitlines()
    assert lines[0].startswith("Mon Aug 10")
    order = [l for l in lines if "—" in l]
    assert "Game night" in order[0]
    assert "Trash pickup" in order[1]
    assert "Endo appointment" in order[2]
    assert "[home]" in order[0] and "[personal]" in order[2]


def test_all_day_exclusive_end_and_multi_day_span():
    tool, _ = make_tool(
        {PERSONAL: [all_day(10, 11, "Anniversary"), all_day(12, 15, "Trip")]},
        entities=(PERSONAL,),
    )
    out = tool.invoke({"days": 14})
    assert "all day — Anniversary" in out            # one-day event: no span text
    assert "all day through Fri Aug 14 — Trip" in out  # exclusive end handled


def test_location_rides_the_line():
    tool, _ = make_tool(
        {PERSONAL: [timed(10, "09:00", "10:00", "VA visit", location="St. Petersburg FL")]},
        entities=(PERSONAL,),
    )
    out = tool.invoke({"days": 7})
    assert "@ St. Petersburg FL" in out


def test_empty_window_is_honest():
    tool, _ = make_tool({})
    assert "Nothing on the calendar, " in tool.invoke({"days": 7})


def test_dead_calendar_degrades_to_partial_answer():
    tool, _ = make_tool(
        {PERSONAL: [timed(10, "09:00", "10:00", "Standup")]},
        fail_for=(HOME,),
    )
    out = tool.invoke({"days": 7})
    assert "Standup" in out
    assert "couldn't read: home" in out


def test_all_dead_is_honest_unreachable():
    tool, _ = make_tool({}, fail_for=(PERSONAL, HOME))
    out = tool.invoke({"days": 7})
    assert "unreachable" in out and "personal" in out and "home" in out


def last_first(names, answers):
    """A stand-in Home Assistant that answers only once every one of NAMES has been asked, and the first of them last.
    ANSWERS: name -> an answer, or an error to raise."""
    import threading

    everybody, done = threading.Barrier(len(names)), {n: threading.Event() for n in names}

    def handler(request):
        name = request.url.path.rsplit("/", 1)[-1]
        everybody.wait(timeout=5)                          # breaks when they are asked one after another
        later = names[names.index(name) + 1:]
        assert all(done[n].wait(5) for n in later)
        done[name].set()
        if isinstance(answers[name], Exception):
            raise answers[name]
        return answers[name]
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_the_calendars_are_read_side_by_side_and_told_in_their_order():
    """Stitch Loop 12/29: one after another, so one that hung held up the others."""
    names = ("calendar.a", "calendar.b", "calendar.c", "calendar.d")
    http = last_first(names, {"calendar.a": httpx.Response(200, json=[timed(10, "09:00", "10:00", "Same time")]),
                              "calendar.b": httpx.Response(500), "calendar.c": httpx.Response(200, json={"not": "a list"}),
                              "calendar.d": httpx.Response(200, json=[timed(10, "09:00", "10:00", "Same time")])})
    out = build_calendar_tool(base_url="http://ha.test", token="t", entities=names, client=http).invoke({"days": 7})
    assert out.index("Same time [a]") < out.index("Same time [d]")
    assert out.endswith("[couldn't read: b, c \u2014 answers may be partial]")


def home(events, now, **kw):
    """The tool on a stand-in Home Assistant that answers by window, as the real one does (events: title, start, end)."""
    from test_calendar_edit import CAL, House

    house = House()
    for title, start, end in events:
        house.add(CAL, title, start, end)
    return build_calendar_tool(base_url="http://ha.test", token="tok", entities=(CAL,), now_fn=lambda: now,
                               client=httpx.Client(transport=httpx.MockTransport(house.handle)), **kw)


def et(y, m, d, h=0, minute=0):
    from aerys_v2.services.presence import EASTERN
    return datetime(y, m, d, h, minute, tzinfo=EASTERN)


@pytest.mark.parametrize("now", [et(2026, 12, 17, 8), et(2026, 12, 17, 23, 30).astimezone(timezone.utc)])
def test_tomorrow_is_all_of_tomorrow(now):
    """12/24: at 8 in the morning, days=1 ended at 8 tomorrow, and a 3 PM appointment was "nothing"."""
    tool = home([("Dentist", et(2026, 12, 18, 15), et(2026, 12, 18, 16)),
                 ("Movie", et(2026, 12, 18, 23, 30), et(2026, 12, 19, 1)),
                 ("Party", et(2026, 12, 19, 18), et(2026, 12, 19, 20))], now)
    out = tool.invoke({"days": 1})
    assert "3:00 PM–4:00 PM — Dentist" in out and "Movie" in out and "Party" not in out
    assert out.endswith("[covers Thu Dec 17 through Fri Dec 18]")
    assert "Dentist" not in tool.invoke({"days": 0})


def test_the_default_week_reaches_the_same_weekday_and_the_empty_answer_names_its_last_day():
    tool = home([("Dentist", et(2026, 12, 24, 15), et(2026, 12, 24, 16))], et(2026, 12, 17, 8))
    assert "Dentist" in tool.invoke({})
    assert tool.invoke({"days": 6}) == "Nothing on the calendar, Thu Dec 17 through Wed Dec 23."


def test_any_day_ahead_or_past_and_by_its_words():
    """12/24: it looked 31 days ahead and never back."""
    tool = home([("Dentist", et(2026, 6, 2, 15), et(2026, 6, 2, 16)), ("Dentist", et(2026, 9, 8, 15), et(2026, 9, 8, 16)),
                 ("Passport office", et(2027, 3, 9, 10), et(2027, 3, 9, 11)), ("Haircut", et(2027, 3, 10, 9), et(2027, 3, 10, 10))],
                et(2026, 12, 17, 8))
    march = tool.invoke({"from_date": "2027-03-01", "to_date": "2027-03-31"})
    assert "Tue Mar 9, 2027:" in march and "Haircut" in march and march.endswith("[covers Mon Mar 1, 2027 through Wed Mar 31, 2027]")
    back = tool.invoke({"from_date": "2026-01-01", "to_date": "2026-12-17", "find": "dentist"})
    assert "Tue Jun 2:" in back and "Tue Sep 8:" in back
    assert "Passport" in tool.invoke({"days": 120, "find": "passport"})
    assert tool.invoke({"days": 120, "find": "Vet"}) == ("Nothing with 'Vet' in it on the calendar, Thu Dec 17 through "
                                                         "Fri Apr 16, 2027.")
    assert "Haircut" in tool.invoke({"from_date": "2027-03-10", "days": 0})
    from aerys_v2.service import _one_loop_done_kinds
    for wrong in ({"from_date": "next March"}, {"to_date": "2026-01-01"}, {"from_date": "2027-03-02", "to_date": "2027-03-01"},
                  {"days": 10 ** 9}):
        out = tool.invoke(wrong)
        assert out.startswith("Couldn't") and not _one_loop_done_kinds("calendar_events", wrong, out), wrong


def test_too_many_events_name_the_last_day_asked_for_not_the_end_of_one_of_them():
    """12/29: the last all-day event read left its own last day behind, and the call to go on with named that one."""
    many = [timed(10, "09:00", "10:00", f"Event {i}") for i in range(EVENT_CAP + 5)]
    span = {"from_date": "2026-08-10", "to_date": "2026-08-30"}
    plain = make_tool({PERSONAL: many, HOME: []})[0].invoke(span)
    out = make_tool({PERSONAL: many, HOME: [all_day(11, 13, "Guests")]})[0].invoke(span)
    assert "to_date=2026-08-30]" in plain and "to_date=2026-08-30]" in out


def test_travelling_the_day_ends_where_he_is():
    pacific = (timedelta(hours=-8), "Pacific Standard Time")
    tool = home([("Late show", et(2026, 12, 19, 1), et(2026, 12, 19, 2))], et(2026, 12, 17, 12),       # 10 PM on the 18th there
                local_zone_fn=lambda: pacific)
    assert "Late show" in tool.invoke({"days": 1})


def test_event_cap_announces_truncation():
    many = [timed(10, "09:00", "10:00", f"Event {i}") for i in range(EVENT_CAP + 5)]
    tool, _ = make_tool({PERSONAL: many}, entities=(PERSONAL,))
    out = tool.invoke({"days": 7})
    assert f"[showing the first {EVENT_CAP} events of {EVENT_CAP + 5}; for the rest call again with from_date=2026-08-10 to_date=" in out


def test_factory_arms_calendar_tool_only_when_entities_set():
    from aerys_v2.config import Settings
    from aerys_v2.factory import action_tools_for

    base = dict(_env_file=None, anthropic_api_key="sk-test", ha_token="tok")
    names_without = {t.name for t in action_tools_for(Settings(**base))}
    names_with = {
        t.name
        for t in action_tools_for(
            Settings(**base, ha_calendar_entities="calendar.personal")
        )
    }
    assert "calendar_events" not in names_without
    assert "calendar_events" in names_with
