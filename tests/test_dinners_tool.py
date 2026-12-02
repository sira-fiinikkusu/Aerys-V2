"""The dinners tool: the house's dinner plan, the one the hallway planner shows (owner ask 11/29; the full
set / change / clear allowed 11/30).

A dinner is ONE all-day event on calendar.dinner whose title is the dish (what the planner itself writes).
The fake below is a small Home Assistant: it keeps the calendar, answers the calendar read, applies
calendar.create_event, and applies the websocket calendar/event/update and /delete the tool sends, so every
test reads back what really landed.
"""
import json
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from aerys_v2.tools.dinners import build_dinners_tool, parse_day

TUE = date(2026, 12, 1)            # a Tuesday
CAL = "calendar.dinner"


NY = ZoneInfo("America/New_York")


def _at(when: dict) -> datetime:
    return datetime.fromisoformat(when["dateTime"]) if "dateTime" in when else datetime.combine(date.fromisoformat(when["date"]), time(0), NY)


class FakeHouse:
    def __init__(self):
        self.events, self.calls, self.n = [], [], 0
        self.fail_http = None          # a status for every write over http
        self.fail_ws = None            # an error message for every websocket write
        self.ws_down = False

    def add(self, day: date, dish: str):
        self.n += 1
        self.events.append({"summary": dish, "start": {"date": day.isoformat()},
                            "end": {"date": (day + timedelta(days=1)).isoformat()}, "uid": f"u{self.n}"})

    def on(self, day: date):
        return [e["summary"] for e in self.events if e["start"]["date"] == day.isoformat()]

    def handler(self, request):
        url = urlparse(str(request.url))
        if request.method == "GET":
            assert url.path == f"/api/calendars/{CAL}", url.path
            q = parse_qs(url.query)
            assert "+" in q["start"][0] or "-05:00" in q["start"][0] or "-04:00" in q["start"][0]   # an offset, not a bare time
            qs, qe = datetime.fromisoformat(q["start"][0]), datetime.fromisoformat(q["end"][0])
            self.calls.append(("read", q["start"][0][:10], q["end"][0][:10]))
            # like Home Assistant: every event that OVERLAPS the window (an all-day day runs midnight to midnight, house time)
            return httpx.Response(200, json=[e for e in self.events if _at(e["start"]) < qe and _at(e["end"]) > qs])
        body = json.loads(request.content)
        self.calls.append(("create", body))
        if self.fail_http:
            return httpx.Response(self.fail_http)
        assert url.path == "/api/services/calendar/create_event" and body["entity_id"] == CAL
        self.n += 1
        self.events.append({"summary": body["summary"], "start": {"date": body["start_date"]},
                            "end": {"date": body["end_date"]}, "uid": f"u{self.n}"})
        return httpx.Response(200, json=[])

    def ws(self, payload):
        self.calls.append((payload["type"], payload))
        if self.ws_down:
            raise OSError("connection refused")
        if self.fail_ws:
            return False, self.fail_ws
        assert payload["entity_id"] == CAL
        hit = [e for e in self.events if e["uid"] == payload["uid"]]
        if not hit:
            return False, "Unable to find event"
        if payload["type"] == "calendar/event/delete":
            self.events.remove(hit[0])
        elif payload["type"] == "calendar/event/update":
            ev = payload["event"]
            hit[0].update({"summary": ev["summary"], "start": {"date": ev["dtstart"]}, "end": {"date": ev["dtend"]}})
        else:
            return False, "unknown command"
        return True, None


@pytest.fixture
def house():
    return FakeHouse()


def tool_for(house, today=TUE):
    client = httpx.Client(transport=httpx.MockTransport(house.handler))
    return build_dinners_tool(base_url="http://ha.test", token="t", entity=CAL, today_fn=lambda: today,
                              client=client, ws_call=house.ws)


def run(tool, **kw):
    return tool.invoke(kw)


def test_days_are_read_the_way_he_says_them():
    t = TUE
    cases = {"tonight": t, "today": t, "tomorrow": t + timedelta(1), "thursday": date(2026, 12, 3),
             "tuesday": t, "next tuesday": date(2026, 12, 8), "next thursday": date(2026, 12, 3),
             "thursday night": date(2026, 12, 3), "fri": date(2026, 12, 4), "on saturday": date(2026, 12, 5),
             "2026-12-05": date(2026, 12, 5), "december 5": date(2026, 12, 5), "dec 5th": date(2026, 12, 5),
             "12/5": date(2026, 12, 5), "january 3": date(2027, 1, 3), "nov 30": date(2026, 11, 30),     # yesterday: passed, not a year out
             "oct 15": date(2027, 10, 15)}
    for words, want in cases.items():
        assert parse_day(words, t) == want, words
    for words in ("someday", "the 5th", "13/40", "february 30", "", "dinner"):
        assert parse_day(words, t) is None, words


def test_show_lists_the_week_with_gaps_said(house):
    house.add(TUE, "Meatloaf")
    house.add(TUE + timedelta(2), "Sassy Sicilian Chicken")
    out = run(tool_for(house), action="show")
    assert out.splitlines() == [
        "Dinners:", "  Tue Dec 1 (today): Meatloaf", "  Wed Dec 2 (tomorrow): nothing planned",
        "  Thu Dec 3: Sassy Sicilian Chicken", "  Fri Dec 4: nothing planned", "  Sat Dec 5: nothing planned",
        "  Sun Dec 6: nothing planned", "  Mon Dec 7: nothing planned"]
    assert run(tool_for(house), action="show", day="thursday") == "Dinners:\n  Thu Dec 3: Sassy Sicilian Chicken"
    assert run(tool_for(house)).startswith("Dinners:")                     # no action at all = show


def test_setting_an_empty_day_writes_what_the_planner_writes(house):
    out = run(tool_for(house), action="set", day="thursday", dish="Tacos")
    assert out == "Set dinner for Thu Dec 3: Tacos."
    assert house.calls[-1] == ("create", {"entity_id": CAL, "summary": "Tacos", "start_date": "2026-12-03", "end_date": "2026-12-04"})
    assert house.on(date(2026, 12, 3)) == ["Tacos"]


def test_setting_a_day_that_has_a_dinner_changes_it_and_never_adds_a_second(house):
    house.add(TUE + timedelta(1), "On your own")
    out = run(tool_for(house), action="set", day="tomorrow", dish="Pizza")
    assert out == "Changed dinner for Wed Dec 2 (tomorrow): On your own → Pizza."
    assert house.on(TUE + timedelta(1)) == ["Pizza"] and len(house.events) == 1
    kind, payload = house.calls[-1]
    assert kind == "calendar/event/update" and payload["uid"] == "u1"
    assert payload["event"] == {"summary": "Pizza", "dtstart": "2026-12-02", "dtend": "2026-12-03"}


def test_the_same_dish_again_changes_nothing(house):
    house.add(TUE, "Meatloaf")
    assert run(tool_for(house), action="set", day="tonight", dish="meatloaf") == "Already planned: Tue Dec 1 (today) is Meatloaf."
    assert [c[0] for c in house.calls] == ["read"]


def test_clear_deletes_the_days_dinner(house):
    house.add(TUE + timedelta(3), "Leftovers")
    out = run(tool_for(house), action="clear", day="friday")
    assert out == "Cleared dinner for Fri Dec 4 (was Leftovers)."
    assert house.events == [] and house.calls[-1][0] == "calendar/event/delete"
    assert run(tool_for(house), action="clear", day="friday") == "Nothing to clear: no dinner is planned for Fri Dec 4."


def test_a_day_with_two_dinners_is_never_guessed_between(house):
    house.add(TUE, "A")
    house.add(TUE, "B")
    out = run(tool_for(house), action="set", day="tonight", dish="C")
    assert out.startswith("Not done: Tue Dec 1 (today) already has 2 dinners (A / B)")
    assert sorted(house.on(TUE)) == ["A", "B"]
    assert run(tool_for(house), action="clear", day="tonight") == "Cleared dinner for Tue Dec 1 (today) (was A / B)."


def test_it_refuses_what_it_cannot_honour(house):
    t = tool_for(house)
    assert run(t, action="set", day="yesterday", dish="x").startswith("Not done: I could not read 'yesterday' as a day")
    assert run(t, action="set", day="2026-11-30", dish="x") == "Not done: Mon Nov 30 has passed; its dinner stays as it was."
    assert run(t, action="clear", day="2026-11-30").startswith("Not done: Mon Nov 30 has passed")
    assert run(t, action="set", dish="Tacos") == "Not done: 'set' needs the day."
    assert run(t, action="clear") == "Not done: 'clear' needs the day."
    assert run(t, action="set", day="friday") == "Not done: 'set' needs the dish."
    assert run(t, action="set", day="friday", dish="x" * 81).startswith("Not done: a dinner is a short line")
    assert run(t, action="set", day="2027-06-01", dish="x") == "Not done: that is more than 60 days out."
    assert run(t, action="cook", day="friday").startswith("Not done: unknown action 'cook'")
    assert house.events == [] and [c for c in house.calls if c[0] != "read"] == []


def test_a_dish_said_across_lines_is_one_line(house):
    run(tool_for(house), action="set", day="friday", dish="  Chicken\n and  rice ")
    assert house.on(TUE + timedelta(3)) == ["Chicken and rice"]


@pytest.mark.parametrize("setup, kw", [
    (None, dict(action="set", day="friday", dish="Tacos")),                 # a create over http
    ("Old", dict(action="set", day="friday", dish="Tacos")),                # a change over the websocket
    ("Old", dict(action="clear", day="friday"))])                           # a delete over the websocket
def test_a_change_the_house_refuses_is_a_failure_not_a_done(house, setup, kw):
    from aerys_v2.service import _one_loop_done_kinds, _one_loop_outcome

    if setup:
        house.add(TUE + timedelta(3), setup)
    house.fail_http, house.fail_ws = 500, "Calendar event not found"
    out = run(tool_for(house), **kw)
    assert out.startswith("The dinner change FAILED — Home Assistant said:"), out
    assert _one_loop_outcome(out) == "failed"
    assert _one_loop_done_kinds("dinners", {"action": kw["action"]}, out) == frozenset()
    assert house.on(TUE + timedelta(3)) == ([setup] if setup else [])


def test_a_house_that_cannot_be_reached_is_said_plainly(house):
    from aerys_v2.service import _one_loop_done_kinds, _one_loop_outcome

    def down(request):
        raise httpx.ConnectError("no route")

    t = build_dinners_tool(base_url="http://ha.test", token="t", entity=CAL, today_fn=lambda: TUE,
                           client=httpx.Client(transport=httpx.MockTransport(down)), ws_call=house.ws)
    for kw in (dict(action="show"), dict(action="set", day="friday", dish="Tacos")):
        out = run(t, **kw)
        assert out.startswith("Home Assistant is unreachable right now"), out
        assert _one_loop_outcome(out) == "failed"
        assert _one_loop_done_kinds("dinners", {"action": kw["action"]}, out) == frozenset()
    house.add(TUE + timedelta(3), "Old")
    house.ws_down = True
    out = run(tool_for(house), action="clear", day="friday")
    assert out.startswith("Home Assistant is unreachable right now") and house.on(TUE + timedelta(3)) == ["Old"]
    rubbish = build_dinners_tool(base_url="http://ha.test", token="t", entity=CAL, today_fn=lambda: TUE, ws_call=house.ws,
                                 client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text="<html>oops"))))
    assert run(rubbish, action="show").startswith("Home Assistant is unreachable right now (unreadable answer")
    status = build_dinners_tool(base_url="http://ha.test", token="t", entity=CAL, today_fn=lambda: TUE, ws_call=house.ws,
                                client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    out = run(status, action="show")
    assert out.startswith("Reading the dinner plan FAILED — Home Assistant said:") and _one_loop_outcome(out) == "failed"


def test_every_real_answer_is_read_right_by_the_one_loop_checks(house):
    """Real outputs of the tool, not copies of them: each change backs "record", each refusal and no-op backs nothing."""
    from aerys_v2.service import _one_loop_done_kinds, _one_loop_outcome

    t = tool_for(house)
    for kw in (dict(action="set", day="friday", dish="Tacos"), dict(action="set", day="friday", dish="Pizza"),
               dict(action="clear", day="friday")):
        out = run(t, **kw)
        assert _one_loop_outcome(out) == "completed", out
        assert _one_loop_done_kinds("dinners", {"action": kw["action"]}, out) == frozenset({"record"}), out
    for kw in (dict(action="show"), dict()):
        assert _one_loop_done_kinds("dinners", {"action": kw.get("action", "")}, run(t, **kw)) == frozenset({"read"})
    house.add(TUE, "Meatloaf")
    for kw in (dict(action="set", day="someday", dish="x"), dict(action="set", day="2026-11-30", dish="x"),
               dict(action="clear", day="saturday"), dict(action="set", day="tonight", dish="Meatloaf")):
        out = run(t, **kw)
        assert _one_loop_done_kinds("dinners", {"action": kw["action"]}, out) == frozenset(), out


def test_the_honesty_judge_is_told_what_each_call_was():
    from aerys_v2.honesty_judge import WORDS

    say = WORDS["dinners"]
    assert say({"action": "show"}) == "read the dinner plan"
    assert say({}) == "read the dinner plan"
    assert say({"action": "set", "day": "thursday", "dish": "Tacos"}) == "set the dinner for thursday: Tacos"
    assert say({"action": "clear", "day": "friday"}) == "cleared the dinner for friday"


def test_it_is_on_the_action_stack_only_when_the_calendar_is_configured():
    from aerys_v2.config import Settings
    from aerys_v2.factory import action_tools_for

    base = dict(_env_file=None, anthropic_api_key="placeholder", ha_token="t", ha_base_url="http://ha.test")
    on = Settings(**base, ha_dinner_calendar="calendar.dinner")
    assert "dinners" in {t.name for t in action_tools_for(on)}
    assert "dinners" not in {t.name for t in action_tools_for(on, guest=True)}
    assert "dinners" not in {t.name for t in action_tools_for(Settings(**base))}
    assert "dinners" not in {t.name for t in action_tools_for(Settings(**base, ha_dinner_calendar="  "))}


def _raw(house, summary, start, end, **extra):
    house.n += 1
    house.events.append({"summary": summary, "start": start, "end": end, "uid": f"u{house.n}", **extra})


def test_a_repeating_dinner_is_never_changed_or_cleared_by_its_series_id(house):
    """12/01 review: delete/update by uid alone hits the WHOLE series of a repeating event, past weeks too."""
    _raw(house, "Taco Tuesday", {"date": "2026-12-01"}, {"date": "2026-12-02"}, rrule="FREQ=WEEKLY", recurrence_id="20261201")
    t = tool_for(house)
    for kw in (dict(action="clear", day="tonight"), dict(action="set", day="tonight", dish="Pizza")):
        out = run(t, **kw)
        assert out.startswith("Not done: Tue Dec 1 (today) is covered by 'Taco Tuesday'") and "(it repeats)" in out, out
    assert [c[0] for c in house.calls if c[0] != "read"] == [] and house.on(TUE) == ["Taco Tuesday"]
    assert "Tue Dec 1 (today): Taco Tuesday" in run(t, action="show")


def test_an_event_over_several_days_counts_on_every_day_and_is_never_shrunk_or_doubled(house):
    _raw(house, "Trip", {"date": "2026-12-03"}, {"date": "2026-12-07"})          # Thu Dec 3 through Sun Dec 6
    t = tool_for(house)
    show = run(t, action="show")
    for d in ("Thu Dec 3", "Fri Dec 4", "Sat Dec 5", "Sun Dec 6"):
        assert f"{d}: Trip" in show, show
    assert "Mon Dec 7: nothing planned" in show
    for kw in (dict(action="set", day="thursday", dish="Pizza"), dict(action="set", day="friday", dish="Soup"),
               dict(action="clear", day="saturday")):
        out = run(t, **kw)
        assert out.startswith("Not done:") and "(it spans several days)" in out, out
    assert len(house.events) == 1 and house.events[0]["end"] == {"date": "2026-12-07"}
    assert [c[0] for c in house.calls if c[0] != "read"] == []


def test_a_timed_event_counts_on_its_day_by_the_house_clock_and_is_left_alone(house):
    # 01:00 UTC on Dec 4 is 8 PM on Thursday Dec 3 in New York
    _raw(house, "Dinner at the Parkers", {"dateTime": "2026-12-04T01:00:00+00:00"}, {"dateTime": "2026-12-04T03:00:00+00:00"})
    t = tool_for(house)
    assert run(t, action="show", day="thursday") == "Dinners:\n  Thu Dec 3: Dinner at the Parkers"
    assert run(t, action="show", day="friday") == "Dinners:\n  Fri Dec 4: nothing planned"
    out = run(t, action="set", day="thursday", dish="Pizza")
    assert out.startswith("Not done: Thu Dec 3 is covered by 'Dinner at the Parkers'") and "(it has a time)" in out
    assert [c[0] for c in house.calls if c[0] != "read"] == []
