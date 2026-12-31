"""calendar_edit (fence audit item 4, owner 12/14): she adds events to his calendar and changes them; she
never removes one. Fakes all the way: a stand-in Home Assistant on an httpx.MockTransport (states, the
calendar read, the create_event service), a stand-in websocket (calendar/event/update and the entity
registry), and a stand-in v2_outbox that keeps its CHECK and UNIQUE rules. No network."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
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
UTC = timezone.utc


def cfg(identity):
    return {"configurable": {"identity": identity}}


HIM = cfg({"user_id": OWNER, "display_name": "Chris"})


def et(y, mo, d, h=0, mi=0):
    """An Eastern wall time as an aware datetime (the tests use only times that exist)."""
    return datetime(y, mo, d, h, mi, tzinfo=EASTERN)


def _when(raw: dict):
    if raw.get("dateTime"):
        dt = datetime.fromisoformat(raw["dateTime"])
        return dt if dt.tzinfo else dt.replace(tzinfo=EASTERN)
    return datetime.combine(date.fromisoformat(raw["date"]), datetime.min.time(), EASTERN)


class House:
    """A stand-in Home Assistant: calendar states with their supported_features, the events on each calendar,
    the create_event service, the websocket update (which REPLACES the event, as Home Assistant does) and the
    entity registry. It records every request it is sent."""

    def __init__(self, features=None, keep_created=True):
        self.features = {CAL: LOCAL_ONLY, WORK: LOCAL_ONLY, **(features or {})}
        self.platform = {CAL: "local_calendar", WORK: "local_calendar"}
        self.events = {CAL: [], WORK: []}
        self.calls, self.posts, self.ws_sent = [], [], []
        self.keep_created = keep_created
        self.apply_updates = True          # False: the update is accepted but the calendar never shows it
        self.drop_on_update = ()           # fields the calendar loses on an update ("location", ...)
        self.drop_on_create = ()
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
            assert lo < hi, "a read window that ends before it starts"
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
                    assert e > s, "HA refuses an end before the start"
                else:
                    s, e = date.fromisoformat(body["start_date"]), date.fromisoformat(body["end_date"])
                extra = {k: body.get(k) for k in ("location", "description") if k not in self.drop_on_create}
                self.add(entity, body["summary"], s, e, **extra)
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    def ws(self, payload):
        entity = payload["entity_id"]
        if payload["type"] == "config/entity_registry/get":
            return True, {"entity_id": entity, "platform": self.platform.get(entity)}
        self.ws_sent.append(payload)
        assert payload["type"] == "calendar/event/update"
        if not self.features.get(entity, 0) & 4:
            return False, "Calendar does not support event update"
        for i, ev in enumerate(self.events[entity]):
            if ev["uid"] == payload["uid"]:
                new = payload["event"]
                timed = "T" in new["dtstart"]
                if timed:
                    s, e = datetime.fromisoformat(new["dtstart"]), datetime.fromisoformat(new["dtend"])
                    assert s.utcoffset() == e.utcoffset() and e > s
                if self.apply_updates:
                    key = "dateTime" if timed else "date"
                    self.events[entity][i] = {"uid": ev["uid"], "summary": new["summary"],
                                              "start": {key: new["dtstart"]}, "end": {key: new["dtend"]},
                                              "location": None if "location" in self.drop_on_update else new.get("location"),
                                              "description": new.get("description"),
                                              "recurrence_id": None, "rrule": None}
                return True, None
        return False, "Event not found"


DB_NOW = datetime(2026, 12, 14, 14, 0, tzinfo=UTC)          # the database's now(): 9:00 AM Eastern


class Outbox:
    """v2_outbox as its migration defines it: a status outside its CHECK is refused, and idempotency_key is
    UNIQUE (INSERT ... ON CONFLICT DO NOTHING returns nothing). Each row has an age in minutes (0 when written;
    a test ages it) standing for updated_at against the database's now()."""
    ALLOWED = {"pending", "awaiting_confirmation", "executing", "succeeded", "failed", "cancelled", "expired"}

    def __init__(self):
        self.rows, self.keys, self.last, self._got = {}, {}, 0, None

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
            assert "'ha_write'" in sql and "'executing'" in sql and "ON CONFLICT (idempotency_key) DO NOTHING" in sql
            payload, key = params
            if key in self.keys:
                self._got = None
                return
            self.last += 1
            self.rows[self.last] = {"payload": json.loads(payload), "status": "executing", "error": None,
                                    "key": key, "age": 0}
            self.keys[key] = self.last
            self._got = (self.last,)
        elif sql.startswith("SELECT id, status"):
            assert sql.rstrip().endswith("FOR UPDATE") and "interval '15 minutes'" in sql and "interval '10 minutes'" in sql
            rid = self.keys.get(params[0])
            row = self.rows.get(rid)
            self._got = None if row is None else (
                rid, row["status"], row["error"] or "", row["age"] > 15, row["age"] < 10,
                DB_NOW - timedelta(minutes=row["age"]) + timedelta(minutes=10))
        elif sql.startswith("UPDATE v2_outbox SET status = 'executing'"):
            payload, rid = params
            self.rows[rid].update(status="executing", error=None, payload=json.loads(payload), age=0)
            self._got = None
        else:
            if params[0] not in self.ALLOWED:
                raise RuntimeError(f"violates check constraint: {params[0]}")
            self.rows[params[2]].update(status=params[0], error=params[1], age=0)

    def fetchone(self):
        return self._got


NOW = et(2026, 12, 14, 9)


def make(house, *, entities=(CAL, WORK), owner=OWNER, box=None, client=None, ws=None, unsure_voice=False):
    client = client or httpx.Client(transport=httpx.MockTransport(house.handle))
    return build_calendar_edit_tool(base_url="http://ha.test", token="t", entities=entities, owner_person_id=owner,
                                    unsure_voice=unsure_voice, client=client, conn_factory=box,
                                    ws_call=ws or house.ws, now_fn=lambda: NOW)


@pytest.fixture
def house():
    return House()


def instants(body):
    return datetime.fromisoformat(body["start_date_time"]), datetime.fromisoformat(body["end_date_time"])


# --- add -------------------------------------------------------------------------------------------------------


def test_a_timed_add_sends_home_assistant_exactly_this_and_reads_it_back(house):
    out = make(house).invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00",
                              "where": "Main St office", "notes": "bring the card"}, config=HIM)
    assert house.posts == [{"entity_id": CAL, "summary": "Dentist",
                            "start_date_time": "2026-12-20T15:00:00-05:00", "end_date_time": "2026-12-20T16:00:00-05:00",
                            "location": "Main St office", "description": "bring the card"}]
    assert out.startswith("Done: on the personal test calendar now: Dentist, Sun Dec 20, 2026, 3:00 PM to 4:00 PM Eastern")
    assert "at Main St office" in out and "Read back from the calendar." in out
    assert house.calls[-1][1] == f"/api/calendars/{CAL}"             # the read-back came after the write


def test_an_end_given_as_a_short_time_a_one_digit_hour_and_a_named_calendar(house):
    out = make(house).invoke({"action": "add", "title": "Standup", "start": "2026-12-21 9:30", "end": "9:45",
                              "calendar": "work test"}, config=HIM)
    assert house.posts[0]["entity_id"] == WORK
    assert (house.posts[0]["start_date_time"], house.posts[0]["end_date_time"]) == (
        "2026-12-21T09:30:00-05:00", "2026-12-21T09:45:00-05:00")
    assert "location" not in house.posts[0] and "description" not in house.posts[0]
    assert out.startswith("Done: on the work test calendar now: Standup")


def test_a_short_end_at_or_before_the_start_is_the_next_day(house):
    out = make(house).invoke({"action": "add", "title": "Late shift", "start": "2026-12-20 23:00", "end": "01:00"},
                             config=HIM)
    s, e = instants(house.posts[0])
    assert e - s == timedelta(hours=2) and house.posts[0]["end_date_time"] == "2026-12-21T01:00:00-05:00"
    assert out.startswith("Done:")


def test_a_short_end_takes_the_starts_own_day_in_eastern(house):
    # 22:00 Pacific on the 20th is 01:00 Eastern on the 21st: "23:00" is 23:00 Eastern on the 21st
    make(house).invoke({"action": "add", "title": "Call", "start": "2026-12-20T22:00:00-08:00", "end": "23:00"},
                       config=HIM)
    s, e = instants(house.posts[0])
    assert s == et(2026, 12, 21, 1) and e == et(2026, 12, 21, 23)


def test_an_all_day_add_for_one_day_and_for_several(house):
    t = make(house)
    one = t.invoke({"action": "add", "title": "Day off", "start": "2026-12-24"}, config=HIM)
    trip = t.invoke({"action": "add", "title": "Trip", "start": "2026-12-26", "end": "2026-12-28"}, config=HIM)
    assert house.posts[0] == {"entity_id": CAL, "summary": "Day off", "start_date": "2026-12-24", "end_date": "2026-12-25"}
    assert house.posts[1] == {"entity_id": CAL, "summary": "Trip", "start_date": "2026-12-26", "end_date": "2026-12-29"}
    assert one.startswith("Done:") and one.rstrip().endswith("Thu Dec 24, 2026, all day. Read back from the calendar.")
    assert "Sat Dec 26, 2026 through Mon Dec 28, 2026, all day" in trip


def test_a_compact_date_is_never_read_as_a_midnight_event(house):
    out = make(house).invoke({"action": "add", "title": "X", "start": "20261220"}, config=HIM)
    assert out.startswith("Not done: I could not read '20261220'") and house.posts == []


def test_a_time_with_an_offset_is_the_instant_given_and_said_in_eastern(house):
    out = make(house).invoke({"action": "add", "title": "Call", "start": "2026-12-20T12:00:00-08:00"}, config=HIM)
    s, e = instants(house.posts[0])
    assert s == datetime(2026, 12, 20, 20, tzinfo=UTC) and e - s == timedelta(hours=1)
    assert "3:00 PM to 4:00 PM Eastern" in out


def test_an_event_across_the_autumn_change_goes_in_one_offset(house):
    out = make(house).invoke({"action": "add", "title": "Night shift", "start": "2026-11-01 00:30",
                              "end": "2026-11-01 03:00"}, config=HIM)
    s, e = instants(house.posts[0])
    assert s.utcoffset() == e.utcoffset() == timedelta(hours=-4)
    assert e - s == timedelta(hours=3, minutes=30)                      # the same instants, one offset
    assert out.startswith("Done:")


def test_the_default_hour_is_a_real_hour_across_the_autumn_change(house):
    make(house).invoke({"action": "add", "title": "Late", "start": "2026-11-01 01:30"}, config=HIM)
    s, e = instants(house.posts[0])
    assert e - s == timedelta(hours=1) and s.utcoffset() == timedelta(hours=-4)


def test_the_spring_forward_hour_is_refused_plainly(house):
    t = make(house)
    for args in ({"action": "add", "title": "X", "start": "2026-03-08 02:30", "end": "2026-03-08 03:00"},
                 {"action": "add", "title": "X", "start": "2026-03-08 01:30", "end": "2026-03-08 02:45"}):
        out = t.invoke(args, config=HIM)
        assert "doesn't exist that night: the clocks jump from 2 to 3" in out and out.startswith("Not done:"), out
    assert house.posts == []


def test_a_short_end_after_midnight_belongs_to_the_next_day_not_the_spring_night(house):
    # 23:00 on the spring-forward day to 02:30 the next morning: 02:30 on the 9th exists
    out = make(house).invoke({"action": "add", "title": "Overnight", "start": "2026-03-08 23:00", "end": "02:30"},
                             config=HIM)
    s, e = instants(house.posts[0])
    assert e - s == timedelta(hours=3, minutes=30) and e == et(2026, 3, 9, 2, 30)
    assert out.startswith("Done:")


def test_a_short_end_that_falls_in_the_skipped_hour_on_its_own_day_is_refused(house):
    out = make(house).invoke({"action": "add", "title": "X", "start": "2026-03-08 01:00", "end": "02:30"},
                             config=HIM)
    assert "2026-03-08 02:30 doesn't exist that night" in out and house.posts == []


def test_a_short_end_in_the_repeated_autumn_hour_stays_in_that_hour(house):
    t = make(house)
    # the second 01:15 (Eastern standard time) to 01:45: thirty minutes, not a day
    t.invoke({"action": "add", "title": "Second pass", "start": "2026-11-01T01:15:00-05:00", "end": "01:45"},
             config=HIM)
    s, e = instants(house.posts[0])
    assert e - s == timedelta(minutes=30)
    # the first 01:50 (daylight time) to "01:20": the second 01:20, thirty minutes later
    t.invoke({"action": "add", "title": "First pass", "start": "2026-11-01 01:50", "end": "01:20"}, config=HIM)
    s, e = instants(house.posts[1])
    assert e - s == timedelta(minutes=30)


def test_three_in_the_morning_on_the_spring_night_reads_back(house):
    out = make(house).invoke({"action": "add", "title": "Early", "start": "2026-03-08 03:00", "end": "03:30"},
                             config=HIM)
    assert house.posts[0]["start_date_time"] == "2026-03-08T03:00:00-04:00"
    assert out.startswith("Done:") and "3:00 AM to 3:30 AM Eastern" in out


def test_what_she_cannot_read_as_a_time_is_never_sent(house):
    t = make(house)
    for args in ({"action": "add", "title": "X", "start": "next tuesday"},
                 {"action": "add", "title": "X"},
                 {"action": "add", "start": "2026-12-20 10:00"},
                 {"action": "add", "title": "X", "start": "2026-12-20 10:00", "end": "2026-12-20 09:00"},
                 {"action": "add", "title": "X", "start": "2026-12-20 10:00", "end": "2026-12-21"},
                 {"action": "add", "title": "X", "start": "2026-12-20 10:00", "end": "25:00"}):
        assert t.invoke(args, config=HIM).startswith("Not done:"), args
    assert house.posts == []


def test_the_same_event_twice_is_not_added_twice(house):
    t = make(house)
    t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    again = t.invoke({"action": "add", "title": "dentist", "start": "2026-12-20T15:00"}, config=HIM)
    assert again.startswith("Already on the personal test calendar") and len(house.posts) == 1


def test_if_the_calendar_cannot_be_read_first_nothing_is_added(house):
    from aerys_v2.service import _one_loop_outcome
    from aerys_v2.turns import classify_tool_result

    def handle(request):
        return httpx.Response(500) if request.url.path.startswith("/api/calendars/") else house.handle(request)
    out = make(house, client=httpx.Client(transport=httpx.MockTransport(handle))).invoke(
        {"action": "add", "title": "X", "start": "2026-12-20 10:00"}, config=HIM)
    assert out == "Not done: I couldn't read the calendar to check it isn't already there. Nothing was added."
    assert house.posts == []
    assert classify_tool_result(out, None) == "calendar_read_failed" and _one_loop_outcome(out) == "failed"


def test_accepted_but_not_on_the_calendar_is_never_said_as_done():
    from aerys_v2.service import _one_loop_done_kinds

    house = House(keep_created=False)
    out = make(house).invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert out.startswith("Accepted, not seen yet:") and "isn't showing the event yet" in out
    assert "don't add it again" in out
    assert _one_loop_done_kinds("calendar_edit", {"action": "add"}, out) == frozenset()


def test_an_add_whose_place_did_not_land_is_not_done(house):
    house.drop_on_create = ("location",)
    out = make(house).invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00",
                              "where": "Main St office"}, config=HIM)
    assert out.startswith("Accepted, not seen yet:") and "isn't showing the place yet" in out


def test_a_calendar_that_takes_no_new_events_says_so_and_nothing_is_sent():
    house = House(features={CAL: 0})
    out = make(house).invoke({"action": "add", "title": "X", "start": "2026-12-20"}, config=HIM)
    assert out.startswith("Not done:") and "doesn't take new events" in out and house.posts == []


def test_home_assistants_own_refusal_comes_back_and_counts_as_a_failure(house):
    from aerys_v2.service import _one_loop_outcome
    from aerys_v2.turns import classify_tool_result

    def handle(request):
        if request.url.path.startswith("/api/states/"):
            return httpx.Response(500)                                 # features unreadable: HA's write decides
        if request.url.path == "/api/services/calendar/create_event":
            return httpx.Response(400, text="Entity calendar.personal_test does not support this service.")
        return house.handle(request)
    out = make(house, client=httpx.Client(transport=httpx.MockTransport(handle))).invoke(
        {"action": "add", "title": "X", "start": "2026-12-20"}, config=HIM)
    assert out.startswith("Not done: adding the event failed — Home Assistant said (400)") and "does not support" in out
    assert classify_tool_result(out, None) == "ha_write_failed" and _one_loop_outcome(out) == "failed"


# --- no remove -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("action", ["delete", "remove", "cancel", "clear", "remove_event"])
def test_there_is_no_remove_and_nothing_reaches_home_assistant(house, action):
    house.add(CAL, "Dentist", et(2026, 12, 20, 15), et(2026, 12, 20, 16))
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


ADD = {"action": "add", "title": "X", "start": "2026-12-20"}


@pytest.mark.parametrize("config", [
    cfg({"user_id": SAM, "display_name": "Sam"}),                      # someone in the household
    cfg({"user_id": "voice-household"}),                               # a voice nobody placed
    cfg({}),                                                           # no identity at all
    cfg({"user_id": "", "display_name": "?"}),                         # an identity with no id
    {},                                                                # no configurable
])
def test_only_he_writes_on_his_calendar_and_a_caller_with_no_id_is_not_him(house, config):
    out = make(house).invoke(ADD, config=config)
    assert out.startswith("Not done: only Chris can") and house.calls == []


def test_with_no_owner_set_up_nobody_writes(house):
    for owner in ("", None):
        out = make(house, owner=owner).invoke(ADD, config=HIM)
        assert out.startswith("Not done: only Chris can write on his calendar, and no owner is set up")
    assert house.calls == []


def test_an_unsure_voice_must_lean_him_when_someone_else_could_be_speaking(house):
    assumed = {"user_id": OWNER, "voice": True, "voice_owner_assumed": True}
    leaning = {**assumed, "speaker": {"leans_owner": True}}
    out = make(house, unsure_voice=True).invoke(ADD, config=cfg(assumed))
    assert out.startswith("Not done: I'm not sure it's him") and house.calls == []
    assert make(house, unsure_voice=True).invoke(ADD, config=cfg(leaning)).startswith("Done:")
    # with nobody else configured, an unsure clip is his, as everywhere else
    assert make(house, unsure_voice=False).invoke(
        {"action": "add", "title": "Y", "start": "2026-12-21"}, config=cfg(assumed)).startswith("Done:")


def _unattended_configs():
    """Every turn that starts with nobody there, built by the code that builds it: a wake-up (wake_config), her
    own turns outside a wake-up (her_turn_for: the brief, the evening heads-up, a welcome home, the climate watch
    all run wake_config on a thread of their own), and a home job's return (return_identity)."""
    from aerys_v2.wakeups import return_identity, wake_config

    return [wake_config(7, OWNER), wake_config(0, OWNER, thread="brief:morning", house_key="brief:morning"),
            cfg(return_identity(OWNER))]


def test_a_run_he_isnt_in_does_not_write_and_both_fences_hold_it(house):
    from aerys_v2.wakeups import RETURN_FENCE, WAKE_FENCE, _fenced_by

    for config in _unattended_configs():
        for args in (ADD, {"action": "change", "event": "X", "start": "2026-12-21"}):
            out = make(house).invoke(args, config=config)
            assert out.startswith("Not done: I don't write on his calendar from a run he isn't in"), (config, out)
    assert house.calls == [] and house.posts == [] and house.ws_sent == []
    for fence in (WAKE_FENCE, RETURN_FENCE):
        for act in ("add", "change"):
            assert _fenced_by(fence, "calendar_edit", {"action": act})


# --- the outbox, the same write twice, and the uncertain outcome -----------------------------------------------------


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


def test_the_key_is_what_is_written_so_the_same_write_meets_itself(house):
    box = Outbox()
    t = make(house, box=box)
    t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    key = box.rows[1]["key"]
    # the same add, a second tool and a different spelling: the same key, waiting while the first is in flight
    box.rows[1]["status"] = "executing"
    house.events[CAL].clear()
    out = make(house, box=box).invoke({"action": "add", "title": " dentist ", "start": "2026-12-20T15:00:00-05:00"},
                                      config=HIM)
    assert out == "Not done: this same event is already being added right now. Nothing was sent again."
    assert len(house.posts) == 1 and len(box.rows) == 1 and box.rows[1]["key"] == key
    t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 16:00"}, config=HIM)
    assert len(box.rows) == 2 and box.rows[2]["key"] != key                   # another time: another key


def test_a_try_that_died_mid_write_does_not_wedge_its_key(house):
    box = Outbox()
    t = make(house, box=box)
    t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    house.events[CAL].clear()                          # he removed it; and the row was left mid-write
    box.rows[1].update(status="executing", age=5)
    busy = t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert busy.startswith("Not done: this same event is already being added right now") and len(house.posts) == 1
    box.rows[1]["age"] = 20                            # a try that never finished
    out = t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert out.startswith("Done:") and "An earlier try at this never finished, so this was a new try." in out
    assert len(house.posts) == 2 and box.rows[1]["status"] == "succeeded" and len(box.rows) == 1


def test_a_write_taken_but_not_seen_holds_its_twin_for_a_few_minutes():
    box = Outbox()
    house = House(keep_created=False)                  # an outside calendar still syncing
    t = make(house, box=box)
    first = t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert first.startswith("Accepted, not seen yet:")
    assert box.rows[1]["status"] == "succeeded" and box.rows[1]["error"].startswith("accepted, not seen yet")
    again = t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert again.startswith("Not done: Home Assistant took this same event a few minutes ago")
    assert "try again after 9:10 AM Eastern" in again and len(house.posts) == 1
    box.rows[1]["age"] = 11
    t.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert len(house.posts) == 2


def test_when_the_table_fails_the_write_goes_on_and_the_log_says_protection_is_off(house, caplog):
    import logging

    class Broken(Outbox):
        def execute(self, sql, params):
            raise RuntimeError("database down")
    with caplog.at_level(logging.WARNING, logger="aerys_v2.tools.calendar_edit"):
        out = make(house, box=Broken()).invoke({"action": "add", "title": "X", "start": "2026-12-20"}, config=HIM)
    assert out.startswith("Done:")
    assert any(r.levelno == logging.WARNING and "without duplicate protection" in r.getMessage() for r in caplog.records)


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
    slow = make(house, box=box, client=_failing(house, httpx.ReadTimeout))
    out = slow.invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert out.startswith("MAY HAVE GONE: the connection to Home Assistant broke (ReadTimeout)")
    assert "may or may not be on the personal test calendar" in out
    assert len(house.posts) == 1                                         # never retried: she has no remove
    assert _one_loop_outcome(out) == "uncertain"
    assert classify_tool_result(out, None) == "connection_broke_mid_send"
    assert box.rows[1]["status"] == "failed" and box.rows[1]["error"].startswith("sent, no answer")
    # asked again a moment later: the table holds it
    again = make(house, box=box).invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert again.startswith("Not done: this same event was added a few minutes ago with no answer")
    assert again.rstrip().endswith("you can try again after 9:10 AM Eastern.")          # when, not just "later"
    assert len(house.posts) == 1
    # later, with the calendar still not showing it, it may go again (the same row)
    box.rows[1]["age"] = 11
    later = make(house, box=box).invoke({"action": "add", "title": "Dentist", "start": "2026-12-20 15:00"}, config=HIM)
    assert later.startswith("Done:") and len(house.posts) == 2 and len(box.rows) == 1
    assert box.rows[1]["status"] == "succeeded"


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
    return house.add(CAL, "Dentist", et(2026, 12, 20, 15), et(2026, 12, 20, 16, 30), **extra)


def test_a_change_sends_the_whole_event_carrying_over_what_isnt_changed(house):
    _dentist(house, location="Main St office", description="bring the card")
    out = make(house).invoke({"action": "change", "event": "dentist", "day": "2026-12-20",
                              "start": "2026-12-22 10:00"}, config=HIM)
    assert house.ws_sent == [{"type": "calendar/event/update", "entity_id": CAL, "uid": "uid-1",
                              "event": {"summary": "Dentist", "dtstart": "2026-12-22T10:00:00-05:00",
                                        "dtend": "2026-12-22T11:30:00-05:00",          # its length is kept
                                        "location": "Main St office", "description": "bring the card"}}]
    assert out == ("Done: changed on the personal test calendar: Dentist, Sun Dec 20, 2026, 3:00 PM to 4:30 PM "
                   "Eastern is now Dentist, Tue Dec 22, 2026, 10:00 AM to 11:30 AM Eastern. Read back from the calendar.")
    assert house.posts == [] and house.events[CAL][0]["location"] == "Main St office"


def test_a_new_title_alone_keeps_the_time(house):
    _dentist(house)
    out = make(house).invoke({"action": "change", "event": "Dentist", "title": "Dentist (cleaning)"}, config=HIM)
    assert house.ws_sent[0]["event"] == {"summary": "Dentist (cleaning)", "dtstart": "2026-12-20T15:00:00-05:00",
                                         "dtend": "2026-12-20T16:30:00-05:00"}
    assert out.startswith("Done:") and "is now Dentist (cleaning)" in out


def test_a_change_that_only_moves_the_end(house):
    _dentist(house)
    out = make(house).invoke({"action": "change", "event": "Dentist", "end": "17:00"}, config=HIM)
    assert house.ws_sent[0]["event"]["dtend"] == "2026-12-20T17:00:00-05:00"
    assert house.ws_sent[0]["event"]["dtstart"] == "2026-12-20T15:00:00-05:00"
    assert out.startswith("Done:") and "3:00 PM to 5:00 PM Eastern" in out


def test_a_change_the_calendar_doesnt_show_is_never_done(house):
    from aerys_v2.service import _one_loop_done_kinds

    _dentist(house)
    house.apply_updates = False                       # accepted, and the calendar still shows the old event
    for args, what in (({"action": "change", "event": "Dentist", "end": "17:00"}, "the end"),
                       ({"action": "change", "event": "Dentist", "title": "Checkup"}, "the title"),
                       ({"action": "change", "event": "Dentist", "notes": "fasting"}, "the notes")):
        out = make(house).invoke(args, config=HIM)
        assert out.startswith("Accepted, not seen yet:") and f"doesn't show {what} as it was sent" in out, out
        assert _one_loop_done_kinds("calendar_edit", args, out) == frozenset()
    house.apply_updates = True
    house.drop_on_update = ("location",)              # applied, but the place didn't survive
    out = make(house).invoke({"action": "change", "event": "Dentist", "where": "Elm St"}, config=HIM)
    assert out.startswith("Accepted, not seen yet:") and "doesn't show the place as it was sent" in out


def test_a_change_whose_carried_over_values_came_back_different_is_never_done(house):
    # only the start is moved; the place and the notes go along in the update, and the calendar loses the place
    _dentist(house, location="Main St office", description="bring the card")
    house.drop_on_update = ("location",)
    out = make(house).invoke({"action": "change", "event": "Dentist", "start": "2026-12-22 10:00"}, config=HIM)
    assert out.startswith("Accepted, not seen yet:") and "doesn't show the place as it was sent" in out
    assert not out.startswith("Done:")


def test_a_moved_event_keeps_its_real_length_across_the_spring_change(house):
    house.add(CAL, "Overnight", et(2026, 3, 7, 1, 30), et(2026, 3, 7, 3, 30))            # two hours
    out = make(house).invoke({"action": "change", "event": "Overnight", "day": "2026-03-07",
                              "start": "2026-03-08 01:30"}, config=HIM)
    sent = house.ws_sent[0]["event"]
    s, e = datetime.fromisoformat(sent["dtstart"]), datetime.fromisoformat(sent["dtend"])
    assert e - s == timedelta(hours=2) and s.utcoffset() == e.utcoffset()
    assert out.startswith("Done:") and "1:30 AM to 4:30 AM Eastern" in out


def test_an_event_that_spans_the_autumn_change_keeps_its_real_length_when_moved(house):
    # 00:30 to 03:00 on 2026-11-01 is three and a half real hours (the 1 o'clock hour happens twice)
    house.add(CAL, "Night shift", et(2026, 11, 1, 0, 30), et(2026, 11, 1, 3))
    out = make(house).invoke({"action": "change", "event": "Night shift", "day": "2026-11-01",
                              "start": "2026-11-08 00:30"}, config=HIM)
    sent = house.ws_sent[0]["event"]
    s, e = datetime.fromisoformat(sent["dtstart"]), datetime.fromisoformat(sent["dtend"])
    assert e - s == timedelta(hours=3, minutes=30)
    assert out.startswith("Done:") and "12:30 AM to 4:00 AM Eastern" in out


def test_a_change_into_the_spring_forward_hour_is_refused(house):
    house.add(CAL, "Overnight", et(2026, 3, 7, 1, 30), et(2026, 3, 7, 3, 30))
    out = make(house).invoke({"action": "change", "event": "Overnight", "day": "2026-03-07",
                              "start": "2026-03-08 02:15"}, config=HIM)
    assert "doesn't exist that night: the clocks jump from 2 to 3" in out and house.ws_sent == []


def test_a_calendar_that_cannot_change_events_says_only_what_its_features_show():
    for feats, takes in ((GOOGLE_LIKE, True), (0, False)):
        house = House(features={CAL: feats})
        _dentist(house)
        out = make(house, entities=(CAL,)).invoke(
            {"action": "change", "event": "Dentist", "start": "2026-12-22 10:00"}, config=HIM)
        assert out.startswith("Not done: Home Assistant can't change events on the personal test calendar")
        assert ("takes new events" in out) is takes and house.ws_sent == []


def test_home_assistants_refusal_of_a_change_comes_back_as_a_failure():
    from aerys_v2.turns import classify_tool_result

    house = House(features={CAL: GOOGLE_LIKE})
    _dentist(house)

    def handle(request):
        return httpx.Response(500) if request.url.path.startswith("/api/states/") else house.handle(request)
    out = make(house, client=httpx.Client(transport=httpx.MockTransport(handle))).invoke(
        {"action": "change", "event": "Dentist", "start": "2026-12-22 10:00"}, config=HIM)
    assert out == ("Not done: the change failed — Home Assistant said: Calendar does not support event update. "
                   "Nothing was changed.")
    assert classify_tool_result(out, None) == "ha_write_failed"


def test_already_there_says_what_the_calendar_holds_not_what_was_asked(house):
    """12/24: "Dentist, 3 to 5" was answered with "already on it, 3 to 5" while it ended at 4."""
    house.add(CAL, "Dentist", et(2026, 12, 18, 15), et(2026, 12, 18, 16), location="Main St office")
    ask = lambda **kw: make(house).invoke({"action": "add", "title": "Dentist", "start": "2026-12-18 15:00", **kw}, config=HIM)
    out = ask(end="17:00")
    assert out.startswith("Already on the personal test calendar: Dentist, Fri Dec 18, 2026, 3:00 PM to 4:00 PM Eastern, "
                          "at Main St office. Nothing was added.")
    assert "But not as asked (Fri Dec 18, 2026, 3:00 PM to 5:00 PM Eastern): what differs is the end." in out
    out = ask(where="Harbor Rd", notes="bring the card")
    assert "what differs is the place and the notes." in out
    assert "But" not in ask() and "But" not in ask(end="16:00", where="Main St office")
    assert not house.posts


def test_a_change_finds_an_event_months_away_and_still_prefers_the_near_one(house):
    house.add(CAL, "Dentist", et(2027, 3, 9, 15), et(2027, 3, 9, 16))          # NOW is 2026-12-14
    out = make(house).invoke({"action": "change", "event": "Dentist", "start": "2027-03-10 15:00"}, config=HIM)
    assert out.startswith("Done:") and house.ws_sent[0]["uid"] == "uid-1"
    house.add(CAL, "Dentist", et(2026, 12, 20, 15), et(2026, 12, 20, 16))
    out = make(house).invoke({"action": "change", "event": "Dentist", "start": "2026-12-21 15:00"}, config=HIM)
    assert out.startswith("Done:") and house.ws_sent[1]["uid"] == "uid-2"
    gone = make(house).invoke({"action": "change", "event": "Barber", "start": "2026-12-21 15:00"}, config=HIM)
    assert gone.startswith("Not found: nothing called 'Barber' starts on his calendars in the next 366 days.")


def test_two_of_one_title_are_never_guessed_between(house):
    _dentist(house)
    house.add(CAL, "Dentist", et(2026, 12, 27, 15), et(2026, 12, 27, 16))
    house.add(CAL, "Haircut", et(2026, 12, 21, 9), et(2026, 12, 21, 10))
    t = make(house)
    two = t.invoke({"action": "change", "event": "Dentist", "start": "2026-12-22 10:00"}, config=HIM)
    assert two.startswith("Not done: 2 events are called 'Dentist' in the next 31 days") and "Say which day" in two
    picked = t.invoke({"action": "change", "event": "Dentist", "day": "2026-12-27", "start": "2026-12-28 10:00"},
                      config=HIM)
    assert picked.startswith("Done:") and house.ws_sent[0]["uid"] == "uid-2"
    none = t.invoke({"action": "change", "event": "Dentistry", "start": "2026-12-22 10:00"}, config=HIM)
    assert none.startswith("Not found: nothing called 'Dentistry'") and "Haircut" in none and len(house.ws_sent) == 1


def test_two_on_the_named_day_ask_for_the_start_time_not_the_day(house):
    _dentist(house)
    house.add(CAL, "Dentist", et(2026, 12, 20, 17), et(2026, 12, 20, 18))
    t = make(house)
    out = t.invoke({"action": "change", "event": "Dentist", "day": "2026-12-20", "start": "2026-12-22 10:00"},
                   config=HIM)
    assert "Say which by the time it starts now (event_start)" in out and "Say which day" not in out
    out = t.invoke({"action": "change", "event": "Dentist", "day": "2026-12-20", "event_start": "17:00",
                    "start": "2026-12-22 10:00"}, config=HIM)
    assert out.startswith("Done:") and house.ws_sent[0]["uid"] == "uid-2"


def test_an_event_from_the_night_before_is_not_on_the_day(house):
    house.add(CAL, "Party", et(2026, 12, 19, 22), et(2026, 12, 20, 2))
    out = make(house).invoke({"action": "change", "event": "Party", "day": "2026-12-20", "title": "Big party"},
                             config=HIM)
    assert out.startswith("Not found: nothing called 'Party' starts") and house.ws_sent == []


def test_a_day_given_with_an_offset_is_its_day_in_eastern(house):
    house.add(CAL, "Call", et(2026, 12, 21, 9), et(2026, 12, 21, 10))
    # 23:00 Pacific on the 20th is the 21st in Eastern
    out = make(house).invoke({"action": "change", "event": "Call", "day": "2026-12-20T23:00:00-08:00",
                              "title": "Call back"}, config=HIM)
    assert out.startswith("Done:") and house.ws_sent[0]["uid"] == "uid-1"


def test_with_two_writable_calendars_a_change_looks_on_both_and_never_picks(house):
    _dentist(house)
    house.add(WORK, "Dentist", et(2026, 12, 22, 15), et(2026, 12, 22, 16))
    t = make(house)
    out = t.invoke({"action": "change", "event": "Dentist", "title": "Checkup"}, config=HIM)
    assert out.startswith("Not done: 'Dentist' is on more than one of his calendars") and "work test" in out
    assert house.ws_sent == []
    out = t.invoke({"action": "change", "event": "Dentist", "title": "Checkup", "calendar": "work test"}, config=HIM)
    assert out.startswith("Done: changed on the work test calendar") and house.ws_sent[0]["entity_id"] == WORK
    # only on the second calendar: found there with no calendar named
    house.add(WORK, "Standup", et(2026, 12, 23, 9), et(2026, 12, 23, 9, 15))
    out = t.invoke({"action": "change", "event": "Standup", "end": "9:30"}, config=HIM)
    assert out.startswith("Done: changed on the work test calendar")


def test_a_weekly_series_is_said_to_repeat_not_asked_which_day(house):
    for week in range(3):
        d = et(2026, 12, 15, 18) + timedelta(weeks=week)
        house.add(CAL, "Choir", d, d + timedelta(hours=1), uid="series-1", recurrence_id=d.strftime("%Y%m%dT%H%M%S"))
    out = make(house).invoke({"action": "change", "event": "Choir", "start": "2026-12-23 19:00"}, config=HIM)
    assert out.startswith("Not done: 'Choir' repeats") and house.ws_sent == []


def test_a_repeating_event_is_not_changed_from_here(house):
    _dentist(house, rrule="FREQ=WEEKLY")
    house.add(CAL, "Yoga", et(2026, 12, 21, 7), et(2026, 12, 21, 8), recurrence_id="20261221T070000")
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
        if payload["type"] == "calendar/event/update":
            house.ws_sent.append(payload)
        raise TimeoutError("no answer")

    def never(payload):
        raise NotSent("ConnectionRefusedError")

    out = make(house, box=box, ws=timed_out).invoke(
        {"action": "change", "event": "Dentist", "start": "2026-12-22 10:00"}, config=HIM)
    assert out.startswith("MAY HAVE GONE: the connection") and "may or may not have moved" in out
    assert _one_loop_outcome(out) == "uncertain" and len(house.ws_sent) == 1
    out = make(house, box=box, ws=never).invoke(
        {"action": "change", "event": "Dentist", "start": "2026-12-23 10:00"}, config=HIM)
    assert out.startswith("Not done: Home Assistant is unreachable right now (NotSent)")
    assert [r["status"] for r in box.rows.values()] == ["failed", "failed"]


def test_an_all_day_event_moved_to_another_day(house):
    house.add(CAL, "Trip", date(2026, 12, 26), date(2026, 12, 29))
    out = make(house).invoke({"action": "change", "event": "Trip", "start": "2027-01-02"}, config=HIM)
    assert house.ws_sent[0]["event"] == {"summary": "Trip", "dtstart": "2027-01-02", "dtend": "2027-01-05"}
    assert out.startswith("Done:") and "Sat Jan 2, 2027 through Mon Jan 4, 2027, all day" in out


@pytest.mark.parametrize("platform,warned", [("local_calendar", False), ("caldav", True), (None, True)])
def test_a_change_on_a_calendar_from_an_outside_account_says_what_may_not_survive(house, platform, warned):
    _dentist(house)
    house.platform[CAL] = platform
    out = make(house).invoke({"action": "change", "event": "Dentist", "title": "Checkup"}, config=HIM)
    assert out.startswith("Done:") and ("like guests or reminders, may not have survived" in out) is warned


def test_parse_when_reads_a_day_a_time_and_nothing_else():
    from aerys_v2.tools.calendar_edit import NoSuchTime

    assert parse_when("2026-12-20") == (None, date(2026, 12, 20))
    dt, d = parse_when("2026-12-20 15:00")
    assert d is None and dt.tzinfo is UTC and dt.astimezone(EASTERN).hour == 15
    assert parse_when("2026-12-20T9:05")[0].astimezone(EASTERN).hour == 9
    assert parse_when("tomorrow") == (None, None) and parse_when("") == (None, None)
    assert parse_when("20261220") == (None, None) and parse_when("2026-12-20T15") == (None, None)
    with pytest.raises(NoSuchTime):
        parse_when("2026-03-08 02:30")
    # the autumn hour that happens twice is the first of the two
    assert parse_when("2026-11-01 01:30")[0] == datetime(2026, 11, 1, 5, 30, tzinfo=UTC)


# --- the tool as she is handed it -------------------------------------------------------------------------------------


def test_her_arguments_are_hers_and_none_is_reserved(house):
    t = make(house)
    assert set(t.args) == {"action", "title", "start", "end", "calendar", "where", "notes", "event", "day",
                           "event_start"}
    assert "config" not in t.tool_call_schema.model_json_schema().get("properties", {})
    desc = " ".join(t.description.split())
    assert "There is no remove" in desc and "like guests or reminders, may not survive" in desc
    assert "IMMEDIATELY" not in desc and "NEVER" not in desc


def test_the_factory_arms_it_only_with_a_write_list_and_only_on_his_side():
    from aerys_v2.factory import HOUSEHOLD_TOOLS, _action_tools_armed
    from aerys_v2.owner_only import OWNER_ONLY, REFUSAL, refusal_for
    from test_tiering import settings_with

    base = dict(ha_token="ha-token", owner_person_id=OWNER,
                ha_calendar_entities="calendar.personal_test,calendar.holidays")
    names = {t.name for t in _action_tools_armed(settings_with(**base))}
    assert "calendar_events" in names and "calendar_edit" not in names
    armed = settings_with(**base, ha_calendar_write_entities="calendar.personal_test,calendar.not_read")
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


def test_the_factory_hands_the_tool_the_unsure_voice_rule_when_someone_else_is_configured():
    from aerys_v2.factory import _action_tools_armed, second_person
    from test_tiering import settings_with

    base = dict(ha_token="ha-token", owner_person_id=OWNER, ha_calendar_entities=CAL, ha_calendar_write_entities=CAL)
    alone, shared = settings_with(**base), settings_with(**base, house_control_person_ids=SAM)
    assert not second_person(alone) and second_person(shared)
    assumed = cfg({"user_id": OWNER, "voice": True, "voice_owner_assumed": True})
    tool = {t.name: t for t in _action_tools_armed(shared)}["calendar_edit"]
    assert tool.invoke(ADD, config=assumed).startswith("Not done: I'm not sure it's him")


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


def test_the_try_again_time_is_rounded_up_so_it_is_true_when_it_arrives():
    from datetime import datetime, timezone
    from aerys_v2.tools.calendar_edit import _at
    assert _at(datetime(2026, 12, 14, 14, 10, 45, tzinfo=timezone.utc)) == "9:11 AM Eastern"
    assert _at(datetime(2026, 12, 14, 14, 10, 0, tzinfo=timezone.utc)) == "9:10 AM Eastern"


def test_the_search_asks_every_calendar_at_once_and_the_first_that_fails_is_the_one_named(house):
    """Stitch Loop 12/29: one calendar after another. The last to fail is the first in his order, and it is the one told."""
    from test_calendar_tool import last_first

    change = {"action": "change", "event": "Dentist", "title": "Dentist again"}
    broken = last_first((CAL, WORK), {CAL: httpx.Response(500), WORK: httpx.ConnectError("away")})
    out = make(house, client=broken).invoke(change, config=HIM)
    assert "(personal test) to find the event (HTTPStatusError)" in out and out.endswith("Nothing was changed.")
    away = last_first((CAL, WORK), {CAL: httpx.ConnectError("away"), WORK: httpx.Response(500)})
    assert make(house, client=away).invoke(change, config=HIM).startswith(
        "Not done: Home Assistant is unreachable right now (ConnectError), so I couldn't find the event.")
    events = {n: httpx.Response(200, json=[{"summary": "Dentist", "uid": n, "start": {"dateTime": "2026-12-20T15:00:00-05:00"},
                                            "end": {"dateTime": "2026-12-20T16:00:00-05:00"}}]) for n in (CAL, WORK)}
    both = make(house, client=last_first((CAL, WORK), events)).invoke(change, config=HIM)
    assert "on more than one of his calendars (personal test: " in both and both.index("personal test:") < both.index("work test:")
