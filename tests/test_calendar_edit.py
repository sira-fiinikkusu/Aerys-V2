"""calendar_edit (fence audit item 4, owner 12/14): she adds events to his calendar and changes them; she
never removes one. Fakes all the way: a stand-in Home Assistant on an httpx.MockTransport (states, the
calendar read, the create_event service) and a stand-in websocket for calendar/event/update. No network."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from urllib.parse import parse_qs

import httpx
import pytest

from aerys_v2.services.presence import EASTERN
from aerys_v2.tools.calendar_edit import NotSent, build_calendar_edit_tool, parse_when, write_set

OWNER = "person-owner"
SAM = "person-sam"                         # a second household member (invented)
CAL = "calendar.personal_test"
WORK = "calendar.work_test"
LOCAL_ONLY = 1 | 2 | 4                      # create, delete, update (a local calendar)
GOOGLE_LIKE = 1 | 2                         # create and delete, no update


def cfg(identity):
    return {"configurable": {"identity": identity}}


HIM = cfg({"user_id": OWNER, "display_name": "Chris"})


def _when(raw: dict):
    if raw.get("dateTime"):
        dt = datetime.fromisoformat(raw["dateTime"])
        return dt if dt.tzinfo else dt.replace(tzinfo=EASTERN)
    return datetime.combine(date.fromisoformat(raw["date"]), datetime.min.time(), EASTERN)


class House:
    """A stand-in Home Assistant: calendar states with their supported_features, the events on each calendar,
    the create_event service, and the websocket update. It records every request it is sent."""

    def __init__(self, features=None, keep_created=True):
        self.features = {CAL: LOCAL_ONLY, WORK: LOCAL_ONLY, **(features or {})}
        self.events = {CAL: [], WORK: []}
        self.calls, self.posts, self.ws_sent = [], [], []
        self.keep_created = keep_created
        self.n = 0

    def add(self, entity, summary, start, end, **extra):
        self.n += 1
        if isinstance(start, datetime):
            ev = {"summary": summary, "start": {"dateTime": start.isoformat()}, "end": {"dateTime": end.isoformat()}}
        else:
            ev = {"summary": summary, "start": {"date": start.isoformat()}, "end": {"date": end.isoformat()}}
        ev.update({"uid": f"uid-{self.n}", "description": None, "location": None, "recurrence_id": None,
                   "rrule": None, **extra})
        self.events[entity].append(ev)
        return ev

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.calls.append((request.method, path))
        if path.startswith("/api/states/"):
            entity = path.rsplit("/", 1)[1]
            if entity not in self.features:
                return httpx.Response(404, json={"message": "Entity not found."})
            return httpx.Response(200, json={"entity_id": entity, "state": "off",
                                             "attributes": {"supported_features": self.features[entity]}})
        if path.startswith("/api/calendars/"):
            entity = path.rsplit("/", 1)[1]
            q = parse_qs(request.url.query.decode())
            lo, hi = datetime.fromisoformat(q["start"][0]), datetime.fromisoformat(q["end"][0])
            rows = [ev for ev in self.events.get(entity, [])
                    if _when(ev["start"]) < hi and _when(ev["end"]) > lo]
            return httpx.Response(200, json=rows)
        if path == "/api/services/calendar/create_event":
            body = json.loads(request.content)
            self.posts.append(body)
            entity = body["entity_id"]
            if not self.features.get(entity, 0) & 1:
                return httpx.Response(400, text="Entity does not support this service.")
            if self.keep_created:
                if "start_date_time" in body:
                    s, e = (datetime.fromisoformat(body["start_date_time"]), datetime.fromisoformat(body["end_date_time"]))
                    assert s.utcoffset() == e.utcoffset(), "HA refuses two time zones"
                else:
                    s, e = date.fromisoformat(body["start_date"]), date.fromisoformat(body["end_date"])
                self.add(entity, body["summary"], s, e, location=body.get("location"),
                         description=body.get("description"))
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    def ws(self, payload):
        self.ws_sent.append(payload)
        assert payload["type"] == "calendar/event/update"
        entity = payload["entity_id"]
        if not self.features.get(entity, 0) & 4:
            return False, "Calendar does not support event update"
        for i, ev in enumerate(self.events[entity]):
            if ev["uid"] == payload["uid"]:
                new = payload["event"]
                timed = "T" in new["dtstart"]
                key = "dateTime" if timed else "date"
                self.events[entity][i] = {**ev, "summary": new["summary"], "start": {key: new["dtstart"]},
                                          "end": {key: new["dtend"]}, "location": new.get("location"),
                                          "description": new.get("description")}
                return True, None
        return False, "Event not found"


class Outbox:
    """v2_outbox as its migration defines it: statuses outside its CHECK are refused, as Postgres would."""
    ALLOWED = {"pending", "awaiting_confirmation", "executing", "succeeded", "failed", "cancelled", "expired"}

    def __init__(self):
        self.rows, self.last = {}, 0

    def __call__(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def cursor(self):
        return self

    def execute(self, sql, params):
        if sql.startswith("INSERT"):
            assert "'ha_write'" in sql and "'executing'" in sql
            self.last += 1
            self.rows[self.last] = {"payload": json.loads(params[0]), "status": "executing", "error": None}
        else:
            if params[0] not in self.ALLOWED:
                raise RuntimeError(f"violates check constraint: {params[0]}")
            self.rows[params[2]].update(status=params[0], error=params[1])

    def fetchone(self):
        return (self.last,)


NOW = datetime(2026, 12, 14, 9, 0, tzinfo=EASTERN)


def make(house, *, entities=(CAL, WORK), owner=OWNER, box=None, client=None, ws=None):
    client = client or httpx.Client(transport=httpx.MockTransport(house.handle))
    return build_calendar_edit_tool(base_url="http://ha.test", token="t", entities=entities, owner_person_id=owner,
                                    client=client, conn_factory=box, ws_call=ws or house.ws, now_fn=lambda: NOW)


@pytest.fixture
def house():
    return House()


# --- add -------------------------------------------------------------------------------------------------------


def test_a_timed_add_sends_home_assistant_exactly_this_and_reads_it_back(house):
    out = make(house).invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00",
                              "where": "Main St office", "notes": "bring the card"}, config=HIM)
    assert house.posts == [{"entity_id": CAL, "summary": "Dentist",
                            "start_date_time": "2026-12-20T15:00:00-05:00", "end_date_time": "2026-12-20T16:00:00-05:00",
                            "location": "Main St office", "description": "bring the card"}]
    assert out.startswith("Done: on the personal test calendar now: Dentist, Sun Dec 20, 2026, 3:00 PM to 4:00 PM Eastern")
    assert "at Main St office" in out and "Read back from the calendar." in out
    assert ("POST", "/api/services/calendar/create_event") in house.calls
    assert house.calls[-1][1] == f"/api/calendars/{CAL}"             # the read-back came after the write


def test_an_end_given_as_a_time_and_a_named_calendar(house):
    out = make(house).invoke({"action": "add", "title": "Standup", "start": "2026-12-21T09:30", "end": "09:45",
                              "calendar": "work test"}, config=HIM)
    assert house.posts[0]["entity_id"] == WORK and house.posts[0]["end_date_time"] == "2026-12-21T09:45:00-05:00"
    assert "location" not in house.posts[0] and "description" not in house.posts[0]
    assert out.startswith("Done: on the work test calendar now: Standup")


def test_an_all_day_add_for_one_day_and_for_several(house):
    t = make(house)
    one = t.invoke({"action": "add", "title": "Day off", "start": "2026-12-24"}, config=HIM)
    trip = t.invoke({"action": "add", "title": "Trip", "start": "2026-12-26", "end": "2026-12-28"}, config=HIM)
    assert house.posts[0] == {"entity_id": CAL, "summary": "Day off", "start_date": "2026-12-24", "end_date": "2026-12-25"}
    assert house.posts[1] == {"entity_id": CAL, "summary": "Trip", "start_date": "2026-12-26", "end_date": "2026-12-29"}
    assert one.startswith("Done:") and one.rstrip().endswith("Thu Dec 24, 2026, all day. Read back from the calendar.")
    assert "Sat Dec 26, 2026 through Mon Dec 28, 2026, all day" in trip


def test_a_time_with_an_offset_is_taken_as_given_and_said_in_eastern(house):
    out = make(house).invoke({"action": "add", "title": "Call", "start": "2026-12-20T12:00:00-08:00"}, config=HIM)
    assert house.posts[0]["start_date_time"] == "2026-12-20T12:00:00-08:00"
    assert "3:00 PM to 4:00 PM Eastern" in out


def test_an_event_across_the_clock_change_goes_in_one_offset(house):
    # 2026-11-01 02:00 Eastern the clocks go back: start is -04:00, end would be -05:00
    make(house).invoke({"action": "add", "title": "Night shift", "start": "2026-11-01 00:30",
                        "end": "2026-11-01 03:00"}, config=HIM)
    body = house.posts[0]
    s, e = datetime.fromisoformat(body["start_date_time"]), datetime.fromisoformat(body["end_date_time"])
    assert s.utcoffset() == e.utcoffset() == timedelta(hours=-4)
    assert e - s == timedelta(hours=3, minutes=30)                      # the same instants, one offset


def test_what_she_cannot_read_as_a_time_is_never_sent(house):
    t = make(house)
    for args in ({"action": "add", "title": "X", "start": "next tuesday"},
                 {"action": "add", "title": "X"},
                 {"action": "add", "start": "2026-12-20 10:00"},
                 {"action": "add", "title": "X", "start": "2026-12-20 10:00", "end": "2026-12-20 09:00"},
                 {"action": "add", "title": "X", "start": "2026-12-20 10:00", "end": "2026-12-21"}):
        assert t.invoke(args, config=HIM).startswith("Not done:"), args
    assert house.posts == []


def test_the_same_event_twice_is_not_added_twice(house):
    t = make(house)
    t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    again = t.invoke({"action": "add", "title": "dentist", "start": "2026-12-20T15:00"}, config=HIM)
    assert again.startswith("Already on the personal test calendar") and len(house.posts) == 1


def test_accepted_but_not_on_the_calendar_is_never_said_as_done():
    from aerys_v2.service import _one_loop_done_kinds

    house = House(keep_created=False)
    out = make(house).invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert out.startswith("Accepted, not seen yet:") and "isn't showing yet" in out and "don't add it again" in out
    assert _one_loop_done_kinds("calendar_edit", {"action": "add"}, out) == frozenset()


def test_a_calendar_that_takes_no_new_events_says_so_and_nothing_is_sent():
    house = House(features={CAL: 0})
    out = make(house).invoke({"action": "add", "title": "X", "start": "2026-12-20"}, config=HIM)
    assert out.startswith("Not done:") and "doesn't take new events" in out and house.posts == []


def test_home_assistants_own_refusal_comes_back_as_it_is():
    house = House()
    house.features = {CAL: 1, WORK: 1}

    def handle(request):
        if request.url.path.startswith("/api/states/"):
            return httpx.Response(500)                                 # features unreadable: HA's write decides
        if request.url.path == "/api/services/calendar/create_event":
            return httpx.Response(400, text="Entity calendar.personal_test does not support this service.")
        return house.handle(request)
    out = make(house, client=httpx.Client(transport=httpx.MockTransport(handle))).invoke(
        {"action": "add", "title": "X", "start": "2026-12-20"}, config=HIM)
    assert out.startswith("Not done: Home Assistant refused the event (400)") and "does not support" in out


# --- no remove -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("action", ["delete", "remove", "cancel", "clear", "remove_event"])
def test_there_is_no_remove_and_nothing_reaches_home_assistant(house, action):
    house.add(CAL, "Dentist", datetime(2026, 12, 20, 15, tzinfo=EASTERN), datetime(2026, 12, 20, 16, tzinfo=EASTERN))
    out = make(house).invoke({"action": action, "event": "Dentist"}, config=HIM)
    assert out.startswith("Not done: I don't take events off his calendar") and "his to do" in out
    assert house.calls == [] and house.ws_sent == [] and len(house.events[CAL]) == 1


def test_an_unknown_action_says_so(house):
    out = make(house).invoke({"action": "move", "event": "Dentist"}, config=HIM)
    assert out.startswith("Not done: there is no 'move' here") and house.calls == []


def test_a_calendar_not_on_the_write_list_is_never_written(house):
    out = make(house, entities=(CAL,)).invoke({"action": "add", "title": "X", "start": "2026-12-20",
                                               "calendar": "calendar.holidays"}, config=HIM)
    assert out.startswith("Not done: I can write only to his personal test calendar") and house.calls == []


def test_the_write_list_is_only_calendars_she_already_reads():
    assert write_set(" calendar.a, calendar.shared ,calendar.a,", ("calendar.a", "calendar.b")) == ("calendar.a",)
    assert write_set("", ("calendar.a",)) == ()


# --- who ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("identity", [
    {"user_id": SAM, "display_name": "Sam"},                           # someone in the household
    {"user_id": "voice-household"},                                    # a voice nobody placed
])
def test_only_he_writes_on_his_calendar(house, identity):
    out = make(house).invoke({"action": "add", "title": "X", "start": "2026-12-20"}, config=cfg(identity))
    assert out.startswith("Not done: only Chris can") and house.calls == []


def _unattended_configs():
    """Every turn that starts with nobody there, built by the code that builds it: a wake-up (wake_config), her
    own turns outside a wake-up (her_turn_for: the brief, the evening heads-up, a welcome home, the climate watch
    all run wake_config on a thread of their own), and a home job's return (return_identity)."""
    from aerys_v2.wakeups import return_identity, wake_config

    return [wake_config(7, OWNER), wake_config(0, OWNER, thread="brief:morning", house_key="brief:morning"),
            cfg(return_identity(OWNER))]


def test_a_run_he_isnt_in_does_not_write(house):
    from aerys_v2.wakeups import fenced

    for config in _unattended_configs():
        for args in ({"action": "add", "title": "X", "start": "2026-12-20"},
                     {"action": "change", "event": "X", "start": "2026-12-21"}):
            out = make(house).invoke(args, config=config)
            assert out.startswith("Not done: I don't write on his calendar from a run he isn't in"), (config, out)
    assert house.calls == [] and house.posts == [] and house.ws_sent == []
    assert fenced("calendar_edit", {"action": "add"}) and fenced("calendar_edit", {"action": "change"})


# --- the outbox and the uncertain outcome ---------------------------------------------------------------------------


def test_every_write_is_written_down_first_and_closed_with_a_status_the_table_takes(house):
    box = Outbox()
    t = make(house, box=box)
    t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)      # already there: no row
    t.invoke({"action": "change", "event": "Dentist", "start": "2026-12-20 16:00"}, config=HIM)
    house.features[CAL] = GOOGLE_LIKE
    t.invoke({"action": "change", "event": "Dentist", "start": "2026-12-20 17:00"}, config=HIM)  # refused before a row
    assert [(r["payload"]["op"], r["status"]) for r in box.rows.values()] == [
        ("calendar_add", "succeeded"), ("calendar_change", "succeeded")]
    assert box.rows[1]["payload"]["entity"] == CAL and box.rows[1]["payload"]["summary"] == "Dentist"
    assert box.rows[2]["payload"]["uid"] == "uid-1"


def _failing(house, error):
    def handle(request):
        if request.url.path == "/api/services/calendar/create_event":
            house.posts.append(json.loads(request.content))
            raise error("boom", request=request)
        return house.handle(request)
    return httpx.Client(transport=httpx.MockTransport(handle))


def test_a_timeout_after_the_add_was_sent_is_may_have_gone_and_it_is_sent_once(house):
    from aerys_v2.service import _one_loop_outcome
    from aerys_v2.turns import classify_tool_result

    box = Outbox()
    out = make(house, box=box, client=_failing(house, httpx.ReadTimeout)).invoke(
        {"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert out.startswith("MAY HAVE GONE: the connection to Home Assistant broke (ReadTimeout)")
    assert "may or may not be on the personal test calendar" in out
    assert len(house.posts) == 1                                         # never retried: she has no remove
    assert _one_loop_outcome(out) == "uncertain"
    assert classify_tool_result(out, None) == "connection_broke_mid_send"
    assert box.rows[1]["status"] == "failed" and box.rows[1]["error"].startswith("sent, no answer")


def test_a_failure_to_connect_is_not_done_and_counts_as_a_failure(house):
    from aerys_v2.service import _one_loop_outcome

    box = Outbox()
    out = make(house, box=box, client=_failing(house, httpx.ConnectError)).invoke(
        {"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert out.startswith("Not done: Home Assistant is unreachable right now (ConnectError). Nothing was added.")
    assert _one_loop_outcome(out) == "failed"
    assert box.rows[1]["status"] == "failed" and box.rows[1]["error"].startswith("not sent")


# --- change ------------------------------------------------------------------------------------------------------------


def _dentist(house, **extra):
    return house.add(CAL, "Dentist", datetime(2026, 12, 20, 15, tzinfo=EASTERN),
                     datetime(2026, 12, 20, 16, 30, tzinfo=EASTERN), **extra)


def test_a_change_sends_the_whole_event_carrying_over_what_isnt_changed(house):
    _dentist(house, location="Main St office", description="bring the card")
    out = make(house).invoke({"action": "change", "event": "dentist", "day": "2026-12-20",
                              "start": "2026-12-22 10:00"}, config=HIM)
    assert house.ws_sent == [{"type": "calendar/event/update", "entity_id": CAL, "uid": "uid-1",
                              "event": {"summary": "Dentist", "dtstart": "2026-12-22T10:00:00-05:00",
                                        "dtend": "2026-12-22T11:30:00-05:00",          # its length is kept
                                        "location": "Main St office", "description": "bring the card"}}]
    assert out.startswith("Done: changed on the personal test calendar: Dentist, Sun Dec 20, 2026, 3:00 PM to 4:30 PM "
                          "Eastern is now Dentist, Tue Dec 22, 2026, 10:00 AM to 11:30 AM Eastern.")
    assert house.posts == []                                            # a change is never a second event


def test_a_new_title_alone_keeps_the_time(house):
    _dentist(house)
    out = make(house).invoke({"action": "change", "event": "Dentist", "title": "Dentist (cleaning)"}, config=HIM)
    sent = house.ws_sent[0]["event"]
    assert sent == {"summary": "Dentist (cleaning)", "dtstart": "2026-12-20T15:00:00-05:00",
                    "dtend": "2026-12-20T16:30:00-05:00"}
    assert out.startswith("Done:") and "is now Dentist (cleaning)" in out


def test_a_calendar_that_cannot_change_events_says_so_and_sends_nothing():
    house = House(features={CAL: GOOGLE_LIKE})
    _dentist(house)
    out = make(house).invoke({"action": "change", "event": "Dentist", "start": "2026-12-22 10:00"}, config=HIM)
    assert out.startswith("Not done: Home Assistant can't change events on the personal test calendar")
    assert house.ws_sent == []


def test_home_assistants_refusal_of_a_change_comes_back_when_the_features_could_not_be_read():
    house = House(features={CAL: GOOGLE_LIKE})
    _dentist(house)

    def handle(request):
        return httpx.Response(500) if request.url.path.startswith("/api/states/") else house.handle(request)
    out = make(house, client=httpx.Client(transport=httpx.MockTransport(handle))).invoke(
        {"action": "change", "event": "Dentist", "start": "2026-12-22 10:00"}, config=HIM)
    assert out == "Not done: Home Assistant refused the change: Calendar does not support event update. Nothing was changed."


def test_a_change_never_guesses_between_two_and_says_what_is_there(house):
    _dentist(house)
    house.add(CAL, "Dentist", datetime(2026, 12, 27, 15, tzinfo=EASTERN), datetime(2026, 12, 27, 16, tzinfo=EASTERN))
    house.add(CAL, "Haircut", datetime(2026, 12, 21, 9, tzinfo=EASTERN), datetime(2026, 12, 21, 10, tzinfo=EASTERN))
    t = make(house)
    two = t.invoke({"action": "change", "event": "Dentist", "start": "2026-12-22 10:00"}, config=HIM)
    assert two.startswith("Not done: 2 events are called 'Dentist' in the next 31 days") and house.ws_sent == []
    picked = t.invoke({"action": "change", "event": "Dentist", "day": "2026-12-27", "start": "2026-12-28 10:00"}, config=HIM)
    assert picked.startswith("Done:") and house.ws_sent[0]["uid"] == "uid-2"
    none = t.invoke({"action": "change", "event": "Dentistry", "start": "2026-12-22 10:00"}, config=HIM)
    assert none.startswith("Not found: nothing called 'Dentistry'") and "Haircut" in none and len(house.ws_sent) == 1


def test_a_weekly_series_is_said_to_repeat_not_asked_which_day(house):
    for week in range(3):
        d = datetime(2026, 12, 15, 18, tzinfo=EASTERN) + timedelta(weeks=week)
        house.add(CAL, "Choir", d, d + timedelta(hours=1), uid="series-1", recurrence_id=d.strftime("%Y%m%dT%H%M%S"))
    out = make(house).invoke({"action": "change", "event": "Choir", "start": "2026-12-23 19:00"}, config=HIM)
    assert out.startswith("Not done: 'Choir' repeats") and house.ws_sent == []


def test_a_repeating_event_is_not_changed_from_here(house):
    _dentist(house, rrule="FREQ=WEEKLY")
    house.add(CAL, "Yoga", datetime(2026, 12, 21, 7, tzinfo=EASTERN), datetime(2026, 12, 21, 8, tzinfo=EASTERN),
              recurrence_id="20261221T070000")
    t = make(house)
    for name in ("Dentist", "Yoga"):
        out = t.invoke({"action": "change", "event": name, "start": "2026-12-23 10:00"}, config=HIM)
        assert out.startswith(f"Not done: '{name}' repeats") and house.ws_sent == []


def test_a_change_with_nothing_to_change_or_the_same_values(house):
    _dentist(house)
    t = make(house)
    assert t.invoke({"action": "change", "event": "Dentist"}, config=HIM).startswith("Not done: nothing to change")
    assert t.invoke({"action": "change", "start": "2026-12-22 10:00"}, config=HIM).startswith("Not done: say which event")
    same = t.invoke({"action": "change", "event": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert same.startswith("Already so:") and house.ws_sent == []


def test_a_change_that_may_have_gone_and_one_that_never_left(house):
    from aerys_v2.service import _one_loop_outcome

    _dentist(house)
    box = Outbox()

    def timed_out(payload):
        house.ws_sent.append(payload)
        raise TimeoutError("no answer")

    def never(payload):
        raise NotSent("ConnectionRefusedError")

    out = make(house, box=box, ws=timed_out).invoke(
        {"action": "change", "event": "Dentist", "start": "2026-12-22 10:00"}, config=HIM)
    assert out.startswith("MAY HAVE GONE: the connection") and "may or may not have moved" in out
    assert _one_loop_outcome(out) == "uncertain" and len(house.ws_sent) == 1
    out = make(house, box=box, ws=never).invoke(
        {"action": "change", "event": "Dentist", "start": "2026-12-22 10:00"}, config=HIM)
    assert out.startswith("Not done: Home Assistant is unreachable right now (NotSent)")
    assert [r["status"] for r in box.rows.values()] == ["failed", "failed"]


def test_an_all_day_event_moved_to_another_day(house):
    house.add(CAL, "Trip", date(2026, 12, 26), date(2026, 12, 29))
    out = make(house).invoke({"action": "change", "event": "Trip", "start": "2027-01-02"}, config=HIM)
    assert house.ws_sent[0]["event"] == {"summary": "Trip", "dtstart": "2027-01-02", "dtend": "2027-01-05"}
    assert out.startswith("Done:") and "Sat Jan 2, 2027 through Mon Jan 4, 2027, all day" in out


def test_parse_when_reads_a_day_a_time_and_nothing_else():
    assert parse_when("2026-12-20") == (None, date(2026, 12, 20))
    dt, d = parse_when("2026-12-20 15:00")
    assert d is None and dt.tzinfo is EASTERN and dt.hour == 15
    assert parse_when("tomorrow") == (None, None) and parse_when("") == (None, None)


# --- the tool as she is handed it -------------------------------------------------------------------------------------


def test_her_arguments_are_hers_and_none_is_reserved(house):
    t = make(house)
    props = set(t.args)
    assert props == {"action", "title", "start", "end", "calendar", "where", "notes", "event", "day"}
    assert "config" not in t.tool_call_schema.model_json_schema().get("properties", {})
    desc = t.description
    assert "There is no remove" in desc and "IMMEDIATELY" not in desc and "NEVER" not in desc


def test_the_factory_arms_it_only_with_a_write_list_and_only_on_his_side():
    from aerys_v2.factory import HOUSEHOLD_TOOLS, _action_tools_armed
    from aerys_v2.owner_only import OWNER_ONLY, REFUSAL, refusal_for
    from test_tiering import settings_with

    read_only = settings_with(ha_token="ha-token", ha_calendar_entities="calendar.personal_test,calendar.holidays")
    names = {t.name for t in _action_tools_armed(read_only)}
    assert "calendar_events" in names and "calendar_edit" not in names
    armed = settings_with(ha_token="ha-token", ha_calendar_entities="calendar.personal_test,calendar.holidays",
                          ha_calendar_write_entities="calendar.personal_test,calendar.not_read")
    tools = {t.name: t for t in _action_tools_armed(armed)}
    assert "calendar_edit" in tools and "calendar_events" in tools
    assert "calendar_edit" not in {t.name for t in _action_tools_armed(armed, guest=True)}
    assert "calendar_edit" not in HOUSEHOLD_TOOLS and "calendar_edit" in OWNER_ONLY
    assert refusal_for(OWNER, "calendar_edit", {"user_id": SAM}) == REFUSAL
    assert refusal_for(OWNER, "calendar_events", {"user_id": SAM}) is None        # reading stays open
    # the calendar not in the read list never reaches the tool
    out = tools["calendar_edit"].invoke({"action": "add", "title": "X", "start": "2026-12-20",
                                         "calendar": "calendar.not_read"}, config=HIM)
    assert out.startswith("Not done: I can write only to his personal test calendar.")


def test_the_checks_that_read_her_turn_know_what_each_call_did():
    from aerys_v2.honesty_judge import WORDS
    from aerys_v2.panel_corner import TOOL_PHRASES
    from aerys_v2.service import ONE_LOOP_ACT_WORDS, ONE_LOOP_READ_ONLY, _one_loop_call_kinds, _one_loop_done_kinds

    for act in ("add", "change", "delete", ""):
        assert _one_loop_call_kinds("calendar_edit", {"action": act}) == {"record"}
    assert _one_loop_call_kinds("calendar_events", {"days": 3}) == {"read"} and "calendar_events" in ONE_LOOP_READ_ONLY
    assert "calendar_edit" in ONE_LOOP_ACT_WORDS and "calendar_edit" in TOOL_PHRASES
    said = WORDS["calendar_edit"]
    assert said({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}) == \
        "added to his calendar: Dentist at 2026-12-20 15:00"
    assert said({"action": "change", "event": "Dentist", "start": "2026-12-22 10:00"}) == \
        "changed Dentist on his calendar at 2026-12-22 10:00"
    assert said({"action": "delete", "event": "Dentist"}) == "asked to delete on his calendar"
    assert _one_loop_done_kinds("calendar_edit", {"action": "add"}, "Done: on the personal calendar now: X") == {"record"}
    for refused in ("Not done: only Chris can use this one.", "Already on the personal calendar: X. Nothing was added."):
        assert _one_loop_done_kinds("calendar_edit", {"action": "add"}, refused) == frozenset()
