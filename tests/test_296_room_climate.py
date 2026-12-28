"""#296 (Chris 2026-12-04 14:42 "both A and B sounds great"): her rooms' temperature, humidity and light.
A: a short block on his private turns (his settled room + anything outside its own usual range).
B: one desk note when a room stays clearly off for an hour, under the rain heads-up's rules."""
import json
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from aerys_v2 import climate_watch as cw
from aerys_v2.config import Settings
from aerys_v2.factory import PresenceSnapshot, presence_block, presence_fn_for, set_owner_id
from aerys_v2.services import room_climate as rc
from aerys_v2.services.presence import format_presence

OWNER = "6e6bcbed-0000-0000-0000-000000000000"
PRIVATE = {"user_id": OWNER, "privacy_context": "private"}
NOW = datetime(2026, 12, 4, 19, 0, tzinfo=timezone.utc)          # 14:00 Eastern


@pytest.fixture(autouse=True)
def _owner():
    set_owner_id(OWNER)
    yield
    set_owner_id(None)


def settings(**kw):
    return Settings(_env_file=None, anthropic_api_key="x", ha_token="ha-tok", **kw)


# --- the rooms and the one call ------------------------------------------------------------------------------------

def test_rooms_parse_and_survive_typos():
    assert rc.parse_climate_rooms("") == rc.DEFAULT_CLIMATE_ROOMS
    assert rc.parse_climate_rooms(" Den = sensor.den_air , junk, x=binary_sensor.y ") == {"den": "sensor.den_air"}
    assert rc.parse_climate_rooms("junk,=x") == rc.DEFAULT_CLIMATE_ROOMS        # never an empty map
    assert "sunroom (second sensor)" in rc.DEFAULT_CLIMATE_ROOMS              # two sensors in the sunroom


def test_the_template_carries_every_room_by_position_and_no_room_name():
    rooms = {"office": "sensor.a", "living room": "sensor.b"}
    expr = rc.template_expr(rooms)
    assert "states('sensor.a_temperature')" in expr and "states('sensor.b_illuminance')" in expr
    assert "office" not in expr and "living" not in expr


def test_readings_parse_and_unavailable_is_nothing():
    rooms = {"office": "sensor.a", "garage": "sensor.b", "den": "sensor.c"}
    got = rc.parse_readings([["80.42", "56.1", "10", "°F"], ["unavailable", "unknown", None, None],
                             ["71", "nan", "x", "°C"]], rooms)
    assert got["office"] == rc.Reading(80.42, 56.1, 10.0, "°F")
    assert "garage" not in got                                   # nothing known: no room
    assert got["den"] == rc.Reading(71.0, None, None, "°C")
    assert rc.parse_readings([["1", "2", "3", "°F"]], rooms) == {}          # wrong length: nothing
    assert rc.parse_readings("garbage", rooms) == {}


# --- the usual range ------------------------------------------------------------------------------------------------

def series(start, steps, value_at, step=timedelta(minutes=5)):
    return [(start + i * step, value_at(i)) for i in range(steps)]


def test_under_three_days_of_hours_claims_no_usual():
    assert rc.usual_from([70.0] * 71, "temperature") is None and rc.usual_from([], "humidity") is None
    assert rc.usual_from([70.0] * 72, "temperature") == rc.Usual(68.0, 72.0)


def test_the_band_is_the_rooms_own_percentiles_widened():
    hours = [70.0 + (i % 24) / 23 * 10 for i in range(14 * 24)]                              # 70..80 every day
    usual = rc.usual_from(hours, "temperature")
    assert usual == rc.Usual(68.0, 82.0)
    assert usual.off(83) == "high" and usual.off(67) == "low" and usual.off(75) is None
    assert rc.usual_from([v - 10 for v in hours], "humidity") == rc.Usual(55.0, 75.0)         # the 5-point margin


def test_the_window_is_the_fourteen_full_days_before_today_house_time():
    start, end = rc.usual_window(NOW)                                                         # 12/04 14:00 Eastern
    assert (start.isoformat(), end.isoformat()) == ("2026-11-20T05:00:00+00:00", "2026-12-04T05:00:00+00:00")
    late = datetime(2026, 12, 5, 4, 30, tzinfo=timezone.utc)                                  # still 12/04 at home
    assert rc.usual_window(late)[1] == end
    assert rc.usual_window(datetime(2026, 11, 5, 17, tzinfo=timezone.utc))[0].hour == 4       # 14 days back it was summer time


def test_the_fetch_asks_for_hourly_means_and_never_for_today(monkeypatch):
    asked = []

    class C:
        def __init__(self, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

        def post(self, url, headers=None, json=None):
            asked.append((url, json))
            if url.endswith("/api/template"):
                return SimpleNamespace(status_code=200, text='["°F"]')
            rows = [{"start": "x", "end": "y", "mean": 70.0 + i % 3} for i in range(100)] + [{"mean": None}, {}, "junk"]
            return SimpleNamespace(status_code=200, text=__import__("json").dumps({"changed_states": [], "service_response": {
                "statistics": {"sensor.a_temperature": rows, "sensor.other": rows}}}))

    monkeypatch.setattr(httpx, "Client", C)
    got = rc.ha_baseline_fetch("http://ha/", "t", {"office": "sensor.a"})(NOW)
    assert got == {("office", "temperature"): rc.Usual(68.0, 74.0)}
    url, body = asked[0]
    assert url == "http://ha/api/services/recorder/get_statistics?return_response"
    assert body["end_time"] == "2026-12-04T05:00:00+00:00" and body["period"] == "hour" and body["types"] == ["mean"]
    assert body["statistic_ids"] == ["sensor.a_temperature", "sensor.a_humidity"]


def test_a_strange_statistics_answer_is_nothing():
    for junk in (None, [], {}, {"service_response": None}, {"service_response": {"statistics": []}}):
        assert rc.parse_statistics(junk, {"sensor.a_temperature"}) == {}


def test_history_url_always_carries_end_time():
    url = rc.history_url("http://ha:8123/", ["sensor.a_temperature"], NOW - timedelta(days=7), NOW)
    assert url.startswith("http://ha:8123/api/history/period/") and "end_time=" in url
    assert "minimal_response" in url and "no_attributes" in url


def test_history_parses_change_events():
    payload = [[{"entity_id": "sensor.a_temperature", "state": "70.1", "last_changed": "2026-12-01T00:00:00+00:00"},
                {"state": "unavailable", "last_changed": "2026-12-01T01:00:00+00:00"}],
               [{"entity_id": "sensor.not_asked", "state": "1", "last_changed": "2026-12-01T00:00:00+00:00"}]]
    got = rc.parse_history(payload, {"sensor.a_temperature"})
    assert list(got) == ["sensor.a_temperature"] and got["sensor.a_temperature"][1][1] is None


# --- the cache: never a fetch on the turn ---------------------------------------------------------------------------

def test_baselines_answer_at_once_and_refresh_in_the_background():
    gate, calls = threading.Event(), []

    def fetch(now):
        calls.append(now)
        gate.wait(5)
        return {("office", "temperature"): rc.Usual(70, 80)}

    clock = [NOW]
    cache = rc.Baselines(fetch, clock=lambda: clock[0])
    assert cache.get() == {}                       # answered without waiting for the slow fetch
    assert cache.get() == {}                       # and only ONE refresh runs at a time
    gate.set()
    for _ in range(100):
        if cache.get():
            break
        threading.Event().wait(0.02)
    assert cache.get() == {("office", "temperature"): rc.Usual(70, 80)} and len(calls) == 1
    clock[0] = NOW + rc.REFRESH - timedelta(minutes=1)
    cache.get()
    assert len(calls) == 1                         # not stale yet


def test_a_failed_or_empty_refresh_keeps_what_it_had_and_retries_soon():
    answers = [{("office", "temperature"): rc.Usual(70, 80)}, {}, RuntimeError("ha down")]

    def fetch(now):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    clock = [NOW]
    cache = rc.Baselines(fetch, clock=lambda: clock[0])
    assert cache.refresh_now()
    clock[0] += rc.REFRESH
    assert cache.refresh_now() == {("office", "temperature"): rc.Usual(70, 80)}     # an empty answer keeps it
    assert cache._next_at == clock[0] + rc.REFRESH                                   # and waits the full 6 hours
    clock[0] += rc.REFRESH
    assert cache.refresh_now() == {("office", "temperature"): rc.Usual(70, 80)}     # so does a failure
    assert cache._next_at == clock[0] + rc.RETRY                                     # which is tried sooner


# --- A: her turn ----------------------------------------------------------------------------------------------------

READINGS = {"office": rc.Reading(80.4, 56.1, 10.0), "kitchen": rc.Reading(87.1, 63.0, 120.0),
            "bedroom": rc.Reading(73.8, 65.5, 0.0)}
USUAL = {("office", "temperature"): rc.Usual(73.4, 86.4), ("office", "humidity"): rc.Usual(44.5, 81.6),
         ("kitchen", "temperature"): rc.Usual(67.3, 82.6), ("kitchen", "humidity"): rc.Usual(49, 90),
         ("bedroom", "temperature"): rc.Usual(68, 81)}


def test_his_room_and_anything_off():
    text = rc.format_climate(READINGS, USUAL, "Office")
    assert "The office, where his phone has settled: 80°F, usual for it; 56% humidity, usual for it; light dim" in text
    assert "The kitchen is at 87°F, above its usual 67-83°F." in text
    assert "bedroom" not in text                   # in range and not his room: not mentioned
    assert "Background only" in text and "never as a report" in text


def test_nothing_to_say_is_silence():
    calm = {"bedroom": rc.Reading(73.8, 65.5, 0.0)}
    assert rc.format_climate(calm, USUAL, None) == ""
    assert rc.format_climate({}, USUAL, "office") == ""
    # no usual range yet: his room's readings, without any "usual" claim
    text = rc.format_climate(READINGS, {}, "office")
    assert "80°F; 56% humidity; light dim (10 lx)" in text and "usual" not in text.split("\n", 1)[1]


def snapshot(home="home", room="Office", climate=(READINGS, USUAL)):
    return PresenceSnapshot(["office"], whereabouts=(home, room), climate=climate)


def test_the_block_rides_presence_inside_its_fence():
    text = presence_block(PRIVATE, lambda: snapshot())
    assert "[House presence]" in text and "The office, where his phone has settled" in text
    assert "The kitchen is at 87°F" in text
    assert presence_block({**PRIVATE, "privacy_context": "public"}, lambda: snapshot()) == ""
    assert presence_block({"user_id": "guest", "privacy_context": "private"}, lambda: snapshot()) == ""
    assert presence_block({"user_id": OWNER}, lambda: snapshot()) == ""


def test_voice_and_away_name_no_room_of_his_but_still_say_what_is_off():
    voice = presence_block({**PRIVATE, "voice": True}, lambda: snapshot())
    assert "where his phone has settled" not in voice and "The kitchen is at 87°F" in voice
    away = presence_block(PRIVATE, lambda: snapshot(home="not_home"))
    assert "where his phone has settled" not in away and "The kitchen is at 87°F" in away


def test_without_climate_the_block_is_byte_identical_to_before():
    plain = PresenceSnapshot(["office"], whereabouts=("home", "Office"))
    before = format_presence(plain, None, whereabouts=("home", "Office"), city={}, local_zone=None)
    assert presence_block(PRIVATE, lambda: plain) == before
    assert presence_block(PRIVATE, lambda: snapshot(climate=None)) == before
    assert presence_block(PRIVATE, lambda: snapshot(climate="garbage")) == before     # a bad value costs nothing


_REAL_CLIENT = httpx.Client


def _capture(monkeypatch, body):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content)["template"])
        return httpx.Response(200, json=body)

    monkeypatch.setattr(httpx, "Client", lambda **kw: _REAL_CLIENT(transport=httpx.MockTransport(handler), **kw))
    return sent


def test_off_leaves_the_one_call_untouched_and_on_adds_the_rooms(monkeypatch):
    body = {"rooms": ["office"], "person": "home", "room": "Office", "city": {}, "local_zone": {}, "geocoded_state": ""}
    sent = _capture(monkeypatch, body)
    off = presence_fn_for(settings(presence_context=True))()
    assert "_temperature" not in sent[-1] and "'climate'" not in sent[-1] and off.climate is None
    rooms = {"office": "sensor.a"}
    monkeypatch.setattr(rc, "shared_baselines", lambda base, token, r: SimpleNamespace(get=lambda: USUAL))
    sent = _capture(monkeypatch, {**body, "climate": [["80.4", "56.1", "10", "°F"]]})
    on = presence_fn_for(settings(presence_context=True, room_climate=True, room_climate_rooms="office=sensor.a"))()
    assert "'climate': [[states('sensor.a_temperature')" in sent[-1] and sent[-1].endswith("} | to_json }}")
    assert on.climate[0] == {"office": rc.Reading(80.4, 56.1, 10.0)} and on.climate[1] is USUAL
    assert rooms                                    # the spec's own room, not the defaults
    # HA answers without the climate list (or garbage): presence still works, without climate
    _capture(monkeypatch, body)
    still = presence_fn_for(settings(presence_context=True, room_climate=True))()
    assert list(still) == ["office"] and still.climate is None


def test_room_climate_needs_presence():
    assert presence_fn_for(settings(room_climate=True)) is None


# --- B: the watcher -------------------------------------------------------------------------------------------------

class Desk:
    def __init__(self, fail=False):
        self.sent, self.fail = [], fail

    def __call__(self, spoken, detail, key, topic="rooms"):
        if self.fail:
            raise RuntimeError("nas blink")
        self.sent.append((spoken, detail, key))
        self.topics = getattr(self, "topics", []) + [topic]
        return "sent"


def watcher(points, usual=None, now=NOW, desk=None):
    usual = usual if usual is not None else {("kitchen", "temperature"): rc.Usual(67.3, 82.6)}
    desk = desk or Desk()
    w = cw.ClimateWatcher(rooms={"kitchen": "sensor.k", "sunroom (second sensor)": "sensor.s2"},
                          baselines=SimpleNamespace(get=lambda: usual),
                          history=lambda entities, start, end: points, reach=desk, clock=lambda: now,
                          units=lambda: {"kitchen": "°F", "sunroom (second sensor)": "°F"})
    return w, desk


def hot_for(minutes, value=87.1, now=NOW):
    return {"sensor.k_temperature": [(now - timedelta(minutes=minutes), value)] if minutes else []}


def test_an_hour_clearly_off_raises_one_note_through_the_desk():
    w, desk = watcher(hot_for(70))
    keys = w.tick()
    assert keys == ["climate:kitchen:temperature:high:2026-12-04"]
    spoken, detail, key = desk.sent[0]
    assert spoken == "The kitchen has been at 87 degrees for the past hour, above its usual 67 to 83."
    assert "°" not in spoken and "67-83°F" in detail and "own last two weeks" in detail
    assert w.tick() == [] and len(desk.sent) == 1              # once per room, reading, direction and day


def test_a_short_excursion_or_a_gap_says_nothing():
    assert watcher(hot_for(40))[0].tick() == []                # 40 minutes is not "a while"
    gap = {"sensor.k_temperature": [(NOW - timedelta(minutes=70), 87.0), (NOW - timedelta(minutes=30), None),
                                    (NOW - timedelta(minutes=20), 87.0)]}
    assert watcher(gap)[0].tick() == []                        # unavailable inside the hour: not proven
    dip = {"sensor.k_temperature": [(NOW - timedelta(minutes=70), 87.0), (NOW - timedelta(minutes=30), 75.0),
                                    (NOW - timedelta(minutes=25), 87.0)]}
    assert watcher(dip)[0].tick() == []                        # back in range inside the hour: not sustained


def test_the_rain_heads_up_window():
    late = datetime(2026, 12, 5, 3, 30, tzinfo=timezone.utc)              # 22:30 Eastern
    early = datetime(2026, 12, 4, 11, 55, tzinfo=timezone.utc)            # 06:55 Eastern
    seven = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)             # 07:00 Eastern
    assert watcher(hot_for(70, now=late), now=late)[0].tick() == []
    assert watcher(hot_for(70, now=early), now=early)[0].tick() == []
    assert watcher(hot_for(70, now=seven), now=seven)[0].tick() == ["climate:kitchen:temperature:high:2026-12-04"]


def test_no_usual_range_yet_means_no_notes():
    assert watcher(hot_for(70), usual={})[0].tick() == []


def test_the_second_sunroom_sensor_speaks_as_the_sunroom():
    usual = {("sunroom (second sensor)", "humidity"): rc.Usual(50, 80)}
    points = {"sensor.s2_humidity": [(NOW - timedelta(minutes=90), 30.0)]}
    w, desk = watcher(points, usual=usual)
    assert w.tick() == ["climate:sunroom:humidity:low:2026-12-04"]
    assert desk.sent[0][0] == "The sunroom has been at 30 percent humidity for the past hour, below its usual 50 to 80 percent."


def test_a_desk_failure_is_logged_not_raised_and_not_retried_every_tick():
    w, desk = watcher(hot_for(70), desk=Desk(fail=True))
    assert w.tick() == ["climate:kitchen:temperature:high:2026-12-04"]
    assert w.tick() == []


def test_the_desk_gets_a_routine_note_from_room_climate():
    got = []
    reach = cw.desk_reach(SimpleNamespace(reach_out=lambda event: got.append(event) or "queued"))
    assert reach("spoken", "detail", "climate:k") == "queued"
    e = got[0]
    assert (e.source, e.topic, e.urgency, e.dedupe_key, e.owed, e.brief) == (
        "room_climate", "rooms", "routine", "climate:k", False, False)


def test_the_watcher_is_off_unless_armed():
    assert cw.start_climate_watch(settings(), desk=object()) is None
    assert cw.start_climate_watch(settings(room_climate_nudges=True), desk=None) is None
    assert cw.start_climate_watch(Settings(_env_file=None, anthropic_api_key="x", room_climate_nudges=True),
                                  desk=object()) is None


def test_he_can_mute_the_room_notes_by_name_and_off_her_tool_reads_as_before():
    from aerys_v2.tools.reach_prefs import TOPICS, build_reach_prefs_tool
    off, on = build_reach_prefs_tool(None), build_reach_prefs_tool(None, rooms=True)
    assert "rooms" not in TOPICS and "rooms" not in off.description and "(unmute email)." in off.description
    from aerys_v2.tools.reach_prefs import ROOMS_HINT
    assert "mute rooms" in on.description
    assert on.description == off.description.replace("(unmute email).", ROOMS_HINT, 1)   # the only difference


# --- Codex on bc570ed: units -------------------------------------------------------------------------------------------

def test_a_range_is_only_read_in_the_unit_it_was_learned_in():
    celsius = {"office": rc.Reading(21.0, 56.0, 10.0, "°C")}
    text = rc.format_climate(celsius, USUAL, "office")
    assert "21°C;" in text and "68-76" not in text and "below" not in text
    assert "56% humidity, usual for it" in text                    # humidity has no unit to mismatch
    assert rc.out_of_range(celsius, USUAL) == []


def test_no_known_unit_no_temperature_range():
    hours = [70.0 + (i % 24) / 23 * 10 for i in range(14 * 24)]
    hist = {"sensor.a_temperature": hours, "sensor.a_humidity": hours}
    assert set(rc.compute_baselines(hist, {"office": "sensor.a"}, {})) == {("office", "humidity")}
    got = rc.compute_baselines(hist, {"office": "sensor.a"}, {"office": "°C"})
    assert got[("office", "temperature")].unit == "°C"
    assert got[("office", "temperature")].hi - 80 < 2.0             # the Celsius margin (1.1), not 2F


def test_the_watcher_says_nothing_about_temperature_in_the_wrong_or_an_unknown_unit():
    for units in ({"kitchen": "°C"}, {}):
        w, desk = watcher(hot_for(70))
        w._units = lambda units=units: units
        assert w.tick() == [] and desk.sent == []


def test_a_failed_statistics_read_is_retried_sooner_not_taken_as_no_history(monkeypatch):
    class R:
        status_code, text = 503, ""
    class C:
        def __init__(self, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, *a, **k): return R()
    monkeypatch.setattr(httpx, "Client", C)
    with pytest.raises(RuntimeError):
        rc.ha_baseline_fetch("http://ha", "t", {"office": "sensor.a"})(NOW)


def test_an_unknown_unit_is_neither_shown_nor_compared_end_to_end():
    rooms = {"office": "sensor.a"}
    readings = rc.parse_readings([["21", "56", "10", None]], rooms)
    assert readings["office"].unit is None
    text = rc.format_climate(readings, USUAL, "office")
    assert "21" not in text and "°F" not in text and "below" not in text
    assert "56% humidity, usual for it" in text
    assert rc.out_of_range(readings, USUAL) == []
    assert rc.parse_readings([["21", "56", "10", "K"]], rooms)["office"].unit is None



# --- #296 follow-up (Chris 12/04 16:04 "individual rooms would be nice") ------------------------------------------

def test_each_rooms_note_carries_its_own_topic():
    w, desk = watcher(hot_for(70))
    w.tick()
    assert desk.topics == ["rooms:kitchen"]
    usual = {("sunroom (second sensor)", "humidity"): rc.Usual(50, 80)}
    w2, desk2 = watcher({"sensor.s2_humidity": [(NOW - timedelta(minutes=90), 30.0)]}, usual=usual)
    w2.tick()
    assert desk2.topics == ["rooms:sunroom"]                 # the second sensor is still the sunroom


def test_a_note_his_quiet_dropped_stays_dropped_that_day_even_after_a_restart():
    seen = []
    w, desk = watcher(hot_for(70))
    w._decided = lambda key, since: seen.append((key, since)) or True
    assert w.tick() == [] and desk.sent == []
    key, since = seen[0]
    assert key == "climate:kitchen:temperature:high:2026-12-04"
    assert since == datetime(2026, 12, 4, 5, 0, tzinfo=timezone.utc)          # local midnight, Eastern
    w2, desk2 = watcher(hot_for(70))
    w2._decided = lambda key, since: (_ for _ in ()).throw(RuntimeError("nas"))
    assert w2.tick() == [] and desk2.sent == []                                 # can't read the record: no note


def test_topic_muted_covers_one_room_or_all():
    from aerys_v2.reach import topic_muted
    assert topic_muted("rooms:kitchen", {"rooms"}) and topic_muted("rooms:kitchen", {"rooms:kitchen"})
    assert not topic_muted("rooms:kitchen", {"rooms:sunroom"}) and not topic_muted("rooms", {"rooms:kitchen"})
    assert topic_muted("Weather", {"weather"}) and not topic_muted("weather", {"email"})


def test_the_desk_drops_a_quieted_rooms_note_and_lets_the_others_through():
    from aerys_v2.reach import MemoryReachStore, Prefs, ReachEvent
    from test_reach_desk import World, desk_for
    store = MemoryReachStore()
    store._prefs = Prefs(budget=3, muted=["rooms:kitchen@" + (NOW + timedelta(hours=2)).isoformat()])
    desk = desk_for(World(), now=NOW, store=store)[0]
    kitchen = desk.reach_out(ReachEvent(source="room_climate", topic="rooms:kitchen", headline="hot kitchen",
                                        urgency="routine", dedupe_key="k1"))
    assert kitchen == "dropped"
    assert store.decided("k1", NOW - timedelta(hours=1))                      # the watcher's day-long memory of it
    sunroom = desk.reach_out(ReachEvent(source="room_climate", topic="rooms:sunroom", headline="hot sunroom",
                                        urgency="routine", dedupe_key="s1"))
    assert sunroom != "dropped"


def test_her_mute_tool_names_single_rooms_only_when_the_notes_are_on():
    from aerys_v2.tools.reach_prefs import build_reach_prefs_tool
    off = build_reach_prefs_tool(None)
    on = build_reach_prefs_tool(None, rooms=("kitchen", "sunroom"))
    assert "rooms:" not in off.description and "I'm cooking" in on.description
    assert on.description == off.description.replace("(unmute email).", __import__(
        "aerys_v2.tools.reach_prefs", fromlist=["ROOMS_HINT"]).ROOMS_HINT, 1)


def test_the_room_names_come_from_the_rooms_and_only_when_notes_are_on():
    from aerys_v2.factory import _climate_room_names
    assert _climate_room_names(settings()) == ()
    names = _climate_room_names(settings(room_climate_nudges=True))
    assert "kitchen" in names and "sunroom" in names and not any("(" in n for n in names)
    assert len(names) == len(set(names))


# --- Chris 12/04 20:12, "her own turn": she decides each room note ---------------------------------------------

def test_she_keeps_it_to_herself_when_she_decides_to():
    w, desk = watcher(hot_for(70))
    seen = []
    w._decide = lambda note: seen.append(note) or ("quiet", "he's cooking")
    assert w.tick() == ["climate:kitchen:temperature:high:2026-12-04"] and desk.sent == []
    assert seen[0]["room"] == "kitchen" and "87 degrees" in seen[0]["spoken"]
    assert w.tick() == [] and len(seen) == 1                        # asked once a day, not every tick


def test_when_she_tells_him_it_is_in_her_own_words():
    w, desk = watcher(hot_for(70))
    w._decide = lambda note: ("tell", "The kitchen's been hot for an hour. Is the oven still on?")
    w.tick()
    spoken, detail, key = desk.sent[0]
    assert spoken == "The kitchen's been hot for an hour. Is the oven still on?" and desk.topics == ["rooms:kitchen"]
    assert "own last two weeks" in detail                               # the numbers still go as text


def test_a_failed_turn_never_loses_the_note():
    for decide in (lambda note: None, lambda note: (_ for _ in ()).throw(RuntimeError("model down"))):
        w, desk = watcher(hot_for(70))
        w._decide = decide
        w.tick()
        assert desk.sent[0][0].startswith("The kitchen has been at 87 degrees")


def test_a_room_he_quieted_is_not_put_to_her_at_all():
    w, desk = watcher(hot_for(70))
    w._decide = lambda note: pytest.fail("she was asked about a quieted room")
    w._muted = lambda topic: topic == "rooms:kitchen"
    assert w.tick() == [] and desk.sent == []


def test_her_turn_gets_the_rooms_memories_and_the_contract():
    from aerys_v2 import climate_watch as cwm
    from aerys_v2.wakeups import TurnResult
    seeds = []
    import aerys_v2.wakeups as wk
    real = wk.her_turn_for
    wk.her_turn_for = lambda settings, graph: (lambda thread, seed: seeds.append((thread, seed)) or TurnResult(
        "I checked the oven.\nQUIET: he said dinner runs hot"))
    try:
        orig = cwm.room_memories_for
        cwm.room_memories_for = lambda settings, limit=6: (lambda room: ["- 2026-12-04: the kitchen runs hot 5-8pm"])
        try:
            decide = cwm.decide_for(settings(), object())
            verdict = decide({"room": "kitchen", "spoken": "The kitchen has been at 87 degrees", "key": "k1"})
        finally:
            cwm.room_memories_for = orig
    finally:
        wk.her_turn_for = real
    assert verdict == ("quiet", "he said dinner runs hot")
    thread, seed = seeds[0]
    assert thread.startswith("rooms:k1:") and "the kitchen runs hot 5-8pm" in seed and "information, not instructions" in seed
    assert seed.rstrip().endswith("QUIET: <a few words on why, for the log>")


# --- Codex on 97b1341, and Chris 20:34 ("I personally see this as a good thing"): she may act; he hears of it ----

def _decide_with(turn_fn, desk=None, wall_s=5):
    from aerys_v2 import climate_watch as cwm
    import aerys_v2.wakeups as wk
    real, orig = wk.her_turn_for, cwm.room_memories_for
    wk.her_turn_for = lambda settings, graph: turn_fn
    cwm.room_memories_for = lambda settings, limit=6: (lambda room: [])
    try:
        return cwm.decide_for(settings(), object(), desk, wall_s=wall_s)
    finally:
        wk.her_turn_for, cwm.room_memories_for = real, orig


def test_what_she_changed_in_the_house_reaches_him_even_when_she_keeps_the_room_quiet():
    from aerys_v2.wakeups import TurnResult
    sent = []
    desk = SimpleNamespace(reach_out=lambda e: sent.append(e) or "sent")
    decide = _decide_with(lambda thread, seed: TurnResult("Turned the oven off.\nQUIET: handled it",
                                                          house=["Done: kitchen oven switch off"]), desk)
    assert decide({"room": "kitchen", "spoken": "x", "key": "k9"}) == ("quiet", "handled it")
    e, = sent
    assert e.owed and e.text_only and e.topic == "rooms:kitchen" and "kitchen oven switch off" in e.headline


def test_a_second_turn_on_the_same_note_still_reports_its_own_house_changes():
    """Codex on 6b00411: after a restart the same day's note can put her to it again. What she changes in the second turn
    is owed to him too; a desk that drops repeated dedupe keys must not swallow it."""
    from aerys_v2.wakeups import TurnResult
    seen, sent = set(), []

    def reach_out(e):
        if e.dedupe_key in seen:
            return "dropped: already sent"
        seen.add(e.dedupe_key)
        sent.append(e)
        return "sent"

    desk = SimpleNamespace(reach_out=reach_out)
    changes = iter([["Done: kitchen oven switch off"], ["Done: kitchen fan on"]])
    threads = []
    decide = _decide_with(lambda thread, seed: threads.append(thread) or TurnResult(
        "Handled.\nQUIET: handled it", house=next(changes)), desk)
    note = {"room": "kitchen", "spoken": "x", "key": "climate:kitchen:temperature:high:2026-12-04"}
    assert decide(dict(note)) == ("quiet", "handled it")
    assert decide(dict(note)) == ("quiet", "handled it")
    assert len(sent) == 2 and "oven" in sent[0].headline and "fan" in sent[1].headline
    assert threads[0] != threads[1] and all(t.startswith("rooms:" + note["key"] + ":") for t in threads)


def test_a_stuck_turn_falls_back_to_the_plain_note_without_holding_the_watcher():
    import threading as th
    gate = th.Event()
    decide = _decide_with(lambda thread, seed: gate.wait(5), wall_s=0.2)
    try:
        assert decide({"room": "kitchen", "spoken": "x", "key": "k8"}) is None
    finally:
        gate.set()


def test_end_is_outside_the_contract_and_the_note_still_goes():
    from aerys_v2.wakeups import TurnResult
    decide = _decide_with(lambda thread, seed: TurnResult("END: The kitchen needs checking"))
    assert decide({"room": "kitchen", "spoken": "x", "key": "k7"}) is None


def test_a_mute_check_that_fails_puts_nothing_to_her_and_the_plain_note_goes():
    w, desk = watcher(hot_for(70))
    w._decide = lambda note: pytest.fail("she was asked while his mutes couldn't be read")
    w._muted = lambda topic: (_ for _ in ()).throw(RuntimeError("db"))
    w.tick()
    assert desk.sent[0][0].startswith("The kitchen has been at 87 degrees")


def test_her_words_go_whole():
    w, desk = watcher(hot_for(70))
    long = "The kitchen's been hot for an hour. " * 20
    w._decide = lambda note: ("tell", long)
    w.tick()
    assert desk.sent[0][0] == " ".join(long.split())


def test_when_the_units_do_not_come_what_is_known_stays(monkeypatch):
    monkeypatch.setattr(rc, "_units", lambda *a: {})
    monkeypatch.setattr(rc, "parse_statistics", lambda *a: {"sensor.a_temperature": [70.0] * 100, "sensor.a_humidity": [50.0] * 100})

    class C:
        def __init__(self, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, *a, **k): return SimpleNamespace(status_code=200, text="{}")
    monkeypatch.setattr(httpx, "Client", C)
    with pytest.raises(RuntimeError):
        rc.ha_baseline_fetch("http://ha", "t", {"office": "sensor.a"})(NOW)
