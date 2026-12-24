"""12/24 read-through, her house tools: what happens after a request is sent. A fake Home Assistant that behaves like
the real one does over REST: a service call answers with the list of states it changed (which may be empty, or never
come), and /api/states/<entity> is what the house shows now."""
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

import aerys_v2.tools.alarm as alarm_mod
import aerys_v2.tools.home_control as hc
from aerys_v2 import honesty_judge, service
from aerys_v2.tools.alarm import build_alarm_tool
from aerys_v2.tools.home_control import build_home_control_tool, build_search_entities_tool, may_have_gone
from aerys_v2.tools.music import build_music_tool

OWNER = "owner-uuid"
PANEL = "alarm_control_panel.panel"


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr(alarm_mod, "_LOOK_DELAYS_S", (0.0, 0.0))
    monkeypatch.setattr(hc, "_VERIFY_DELAYS_S", (0.0, 0.0))


class House:
    """services: 'domain/service' -> what the call does: a list (its answer), an int (an HTTP error) or an exception.
    after: entity -> the reading it has once any service was called."""

    def __init__(self, states=None, after=None, services=None, all_states=None):
        self.states, self.after = dict(states or {}), dict(after or {})
        self.services, self.all_states = dict(services or {}), all_states or []
        self.sent, self.read = [], []

    def __call__(self, request):
        path = request.url.path
        if path == "/api/states":
            return httpx.Response(200, json=self.all_states)
        if path.startswith("/api/states/"):
            entity = path.rsplit("/", 1)[-1]
            self.read.append(entity)
            got = self.after.get(entity) if self.sent and entity in self.after else self.states.get(entity)
            if callable(got):
                got = got()
            return httpx.Response(200, json=got) if got else httpx.Response(404)
        name = path.removeprefix("/api/services/")
        self.sent.append((name, json.loads(request.content)))
        does = self.services.get(name, [])
        if isinstance(does, Exception):
            raise does
        if isinstance(does, int):
            return httpx.Response(does, json={"message": "no"})
        return httpx.Response(200, json=does)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))


class Outbox:
    def __init__(self):
        self.closed = []

    def __call__(self):
        return self

    cursor = __call__

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        if sql.startswith("UPDATE"):
            self.closed.append(params[0])

    def fetchone(self):
        return (1,)


def now_iso(seconds=0):
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def judged(name, args, content):
    """What the honesty check is told about this call, through the code that tells it."""
    from langchain_core.messages import AIMessage, ToolMessage

    messages = [AIMessage(content="", tool_calls=[{"id": "c", "name": name, "args": args}]),
                ToolMessage(content=content, name=name, tool_call_id="c")]
    receipts = service._one_loop_receipts(messages)
    return receipts, [(e["did"], e["outcome"]) for e in honesty_judge.this_turn(receipts)]


# ── 1: the alarm ─────────────────────────────────────────────────────────────────────────────────


def arm(house, action="arm_away", outbox=None):
    tool = build_alarm_tool(base_url="http://ha.test", token="t", entity_id=PANEL, owner_person_id=OWNER,
                            client=house.client(), conn_factory=outbox)
    return tool.invoke({"action": action}, config={"configurable": {"identity": {"user_id": OWNER}}})


def panel(state):
    return {"entity_id": PANEL, "state": state, "attributes": {}}


def test_an_empty_200_is_never_an_armed_house():
    house, box = House({PANEL: panel("disarmed")}), Outbox()
    out = arm(house, outbox=box)
    assert out.startswith("Sent, not confirmed:") and "still shows disarmed" in out
    assert box.closed == ["failed"]
    receipts, told = judged("control_alarm", {"action": "arm_away"}, out)
    assert not receipts[0]["ok"] and receipts[0]["done"] == frozenset()
    assert told == [("sent the arm away request to the alarm panel", "completed"),
                    ("confirmed on the panel that arm away took effect", "pending")]


def test_an_empty_200_is_done_once_the_panel_shows_it():
    house, box = House({PANEL: panel("disarmed")}, after={PANEL: panel("arming")}), Outbox()
    out = arm(house, outbox=box)
    assert out == "Alarm arm_away sent — the panel now reports: arming." and box.closed == ["succeeded"]
    assert judged("control_alarm", {"action": "arm_away"}, out)[0][0]["ok"]


def test_a_panel_nobody_can_see_and_one_that_answers_with_the_old_state_are_not_confirmed():
    out = arm(House({PANEL: panel("unavailable")}))
    assert out.startswith("Sent, not confirmed:") and "can't see the panel" in out
    out = arm(House({PANEL: panel("disarmed")},
                    services={"alarm_control_panel/alarm_arm_away": [panel("disarmed")]}))
    assert out.startswith("Sent, not confirmed:")
    assert not judged("control_alarm", {"action": "arm_away"}, "Alarm arm_away sent (HA responded 200).")[0][0]["ok"]


def test_a_slow_panel_is_a_maybe_never_a_failure():
    slow = {"alarm_control_panel/alarm_arm_away": httpx.ReadTimeout("timed out")}
    out = arm(House({PANEL: panel("disarmed")}, services=slow))
    assert out.startswith("MAY HAVE GONE: the connection") and "shows disarmed right now" in out and "FAILED" not in out
    assert judged("control_alarm", {"action": "arm_away"}, out)[0][0]["outcome"] == "uncertain"
    box = Outbox()
    out = arm(House({PANEL: panel("disarmed")}, after={PANEL: panel("armed_away")}, services=slow), outbox=box)
    assert out == "Alarm arm_away sent — the panel now reports: armed_away." and box.closed == ["succeeded"]


def test_a_refused_or_never_sent_arm_is_a_failure_and_says_what_the_panel_shows():
    out = arm(House({PANEL: panel("disarmed")}, services={"alarm_control_panel/alarm_arm_away": 500}))
    assert "FAILED — Home Assistant said" in out and "The panel shows disarmed." in out
    out = arm(House({PANEL: panel("disarmed")},
                    services={"alarm_control_panel/alarm_arm_away": httpx.ConnectError("no route")}))
    assert "FAILED" in out and "MAY HAVE GONE" not in out


def test_which_errors_leave_a_maybe():
    assert may_have_gone(httpx.ReadTimeout("x")) and may_have_gone(httpx.RemoteProtocolError("x"))
    assert not may_have_gone(httpx.ConnectError("x")) and not may_have_gone(httpx.ConnectTimeout("x"))
    r = httpx.Response(500, request=httpx.Request("POST", "http://ha.test"))
    assert not may_have_gone(httpx.HTTPStatusError("x", request=r.request, response=r))


# ── 3 and 6: lights ──────────────────────────────────────────────────────────────────────────────


def lights(house, args, canary="light.a,light.b,switch.x", outbox=None):
    tool = build_home_control_tool(base_url="http://ha.test", token="t", client=house.client(), conn_factory=outbox,
                                   canary_entities=hc.canary_set(canary))
    return tool.invoke(args)


def lamp(state="on", changed=-600, updated=None, **attrs):
    return {"state": state, "last_changed": now_iso(changed),
            "last_updated": now_iso(changed if updated is None else updated), "attributes": attrs}


COLOUR = {"supported_color_modes": ["hs", "color_temp"]}


def test_dimming_a_lamp_that_was_on_is_done_not_already_there():
    house = House({"light.a": lamp(brightness=255)}, after={"light.a": lambda: lamp(brightness=77, updated=5)})
    out = lights(house, {"operation": "set_brightness", "entity_id": "light.a", "brightness_pct": 30})
    assert out.startswith("Done:") and "already" not in out
    assert house.read == ["light.a"], "looked at once, after the write"
    house = House({"light.a": lamp(brightness=77)})
    assert lights(house, {"operation": "set_brightness", "entity_id": "light.a", "brightness_pct": 30}) == (
        "OK (already there): light.a was already on at 30% — nothing to change.")


def test_a_house_clock_a_second_behind_hers_changes_nothing():
    house = House({"light.a": lamp(brightness=255)}, after={"light.a": lambda: lamp(brightness=77, updated=-1)})
    assert lights(house, {"operation": "set_brightness", "entity_id": "light.a", "brightness_pct": 30}).startswith("Done:")


@pytest.mark.parametrize("color", ["red", "#ff0000"])
def test_a_bulb_that_stays_white_is_never_already_red(color):
    white = lamp(brightness=255, color_mode="color_temp", rgb_color=[255, 180, 107], **COLOUR)
    out = lights(House({"light.a": white}), {"operation": "set_color", "entity_id": "light.a", "color": color})
    assert "may not have applied" in out and "light.a rgb(255, 180, 107)" in out
    assert not out.startswith(("Done:", "OK (already"))


@pytest.mark.parametrize("color", ["red", "#ff0000"])
def test_a_colour_that_took_is_done_and_one_that_was_there_is_said_with_its_colour(color):
    before = lamp(brightness=255, color_mode="hs", rgb_color=[0, 0, 255], **COLOUR)
    after = lambda: lamp(brightness=255, color_mode="hs", rgb_color=[255, 10, 0], updated=5, **COLOUR)  # noqa: E731
    out = lights(House({"light.a": before}, after={"light.a": after}),
                 {"operation": "set_color", "entity_id": "light.a", "color": color})
    assert out.startswith("Done:") and "rgb(255, 10, 0)" in out
    still_blue = lights(House({"light.a": before}), {"operation": "set_color", "entity_id": "light.a", "color": color})
    assert "may not have applied" in still_blue and "rgb(0, 0, 255)" in still_blue


def test_a_hex_colour_that_was_already_there_names_the_colour():
    red = lamp(brightness=255, color_mode="hs", rgb_color=[255, 0, 0], **COLOUR)
    out = lights(House({"light.a": red}), {"operation": "set_color", "entity_id": "light.a", "color": "#ff0000"})
    assert out.startswith("OK (already there): light.a was already on and #ff0000")


ROOM = {"operation": "turn_off", "entity_id": "light.a,light.b,switch.x"}


def test_a_room_whose_plug_fails_still_says_the_lamps_went_off():
    off = [{"entity_id": "light.a", "state": "off"}, {"entity_id": "light.b", "state": "off"}]
    house = House(services={"light/turn_off": off, "switch/turn_off": 500})
    out = lights(house, ROOM)
    assert out.startswith("The turn_off on switch.x FAILED — Home Assistant said")
    assert out.endswith("Went through: light.a, light.b.")
    receipts, told = judged("home_control", ROOM, out)
    assert receipts[0]["outcome"] == "failed" and ("turn off on light.a, light.b", "completed") in [
        (d.replace("_", " "), o) for d, o in told]
    line = service._one_loop_with_evidence("Something broke.", receipts)
    assert "part of the house change (light.a, light.b)" in line


def test_one_lamp_that_raises_does_not_make_the_others_a_failure():
    """12/24 review: Home Assistant answers 500 for the whole call when one of its lamps raises."""
    off, on = {"state": "off", "attributes": {}}, {"state": "on", "attributes": {}}
    ask = {"operation": "turn_off", "entity_id": "light.a,light.b"}
    house = House(states={"light.a": on, "light.b": on}, after={"light.a": {**off, "last_changed": now_iso(1)}},
                  services={"light/turn_off": 500})
    out = lights(house, ask)
    assert out.startswith("The turn_off on light.b FAILED") and out.endswith("Went through: light.a.")
    both = House(states={"light.a": on, "light.b": on}, services={"light/turn_off": 500},
                 after={e: {**off, "last_changed": now_iso(1)} for e in ("light.a", "light.b")})
    out = lights(both, ask)
    assert out.startswith("Done:") and "FAILED" not in out and "answered with an error, but the device shows it" in out


def test_a_house_that_answers_nothing_is_asked_once_and_looked_at_side_by_side(monkeypatch):
    """12/24 review: eight devices, one look after the other, held a voice turn for most of a minute."""
    import threading
    import time
    at_once, most, lock = [0], [0], threading.Lock()

    def hung():
        with lock:
            at_once[0] += 1
            most[0] = max(most[0], at_once[0])
        time.sleep(0.05)
        with lock:
            at_once[0] -= 1
        raise httpx.ReadTimeout("hung")
    slow = httpx.ReadTimeout("hung")
    house = House(states={e: hung for e in ("light.a", "light.b", "switch.x")},
                  services={"light/turn_off": slow, "switch/turn_off": slow})
    out = lights(house, ROOM)
    assert most[0] == 2 and [n for n, _ in house.sent] == ["light/turn_off"]
    assert out.startswith("MAY HAVE GONE: the connection") and "switch.x was NOT sent" in out


def test_the_first_kind_failing_does_not_stop_the_second():
    house = House(services={"light/turn_off": 500, "switch/turn_off": [{"entity_id": "switch.x", "state": "off"}]})
    out = lights(house, ROOM)
    assert [n for n, _ in house.sent] == ["light/turn_off", "switch/turn_off"]
    assert "light.a, light.b FAILED" in out and "Went through: switch.x." in out


def test_a_slow_lamp_is_looked_at_before_anything_is_said():
    slow = {"light/turn_off": httpx.ReadTimeout("timed out")}
    box = Outbox()
    house = House({"light.a": lamp()}, after={"light.a": lambda: lamp("off", changed=5)}, services=slow)
    out = lights(house, {"operation": "turn_off", "entity_id": "light.a"}, outbox=box)
    assert out.startswith("Done: turn_off sent to light.a") and box.closed == ["succeeded"]
    out = lights(House({"light.a": lamp()}, services=slow), {"operation": "turn_off", "entity_id": "light.a"}, outbox=box)
    assert out.startswith("MAY HAVE GONE: the connection") and "FAILED" not in out and box.closed[-1] == "failed"
    assert judged("home_control", {"operation": "turn_off"}, out)[0][0]["outcome"] == "uncertain"


def test_a_toggle_that_took_is_seen_by_its_change():
    house = House({"light.a": lamp()}, after={"light.a": lambda: lamp("off", changed=5)},
                  services={"light/toggle": httpx.ReadTimeout("timed out")})
    assert lights(house, {"operation": "toggle", "entity_id": "light.a"}).startswith("Done:")


# ── 7: search ────────────────────────────────────────────────────────────────────────────────────


def test_every_battery_is_listed_and_the_dead_ones_are_named():
    rows = [{"entity_id": f"sensor.{n}_battery", "state": "90" if n != "window_9" else "3",
             "attributes": {"friendly_name": f"{n} Battery", "unit_of_measurement": "%", "device_class": "battery"}}
            for n in [f"door_{i:02d}" for i in range(45)] + ["window_9"]]
    rows.append({"entity_id": "sensor.shed_battery", "state": "unavailable", "attributes": {}})
    tool = build_search_entities_tool(base_url="http://ha.test", token="t", client=House(all_states=rows).client())
    lines = tool.invoke({"query": "battery"}).splitlines()
    assert "sensor.window_9_battery | window_9 Battery | 3 %" in lines and len(lines) == 47
    assert lines[-1] == "Not reporting right now (1): sensor.shed_battery"


def odometer(**stamps):
    return {"entity_id": "sensor.car_odometer", "state": "41200", **stamps,
            "attributes": {"friendly_name": "Car Odometer", "unit_of_measurement": "mi"}}


OLD, FRESH = -5 * 3600, -600


@pytest.mark.parametrize("stamps,age", [
    ({"last_updated": OLD}, "last updated 5 h ago"),
    ({"last_updated": OLD, "last_reported": FRESH}, ""),          # the same value, reported ten minutes ago
    ({"last_updated": FRESH}, ""), ({"last_updated": 24 * OLD}, "last updated 5 days ago"), ({}, "")])
def test_an_old_reading_says_how_old_it_is(stamps, age):
    row = odometer(**{k: now_iso(v) for k, v in stamps.items()})
    search = build_search_entities_tool(base_url="http://ha.test", token="t", client=House(all_states=[row]).client())
    assert search.invoke({"query": "odometer"}) == (
        "sensor.car_odometer | Car Odometer | 41200 mi" + (f" ({age})" if age else ""))
    got = json.loads(lights(House({"sensor.car_odometer": row}),
                            {"operation": "get_state", "entity_id": "sensor.car_odometer"}))
    assert got.get("age", "") == age


# ── 8: history ───────────────────────────────────────────────────────────────────────────────────


def heart(n, peak_at):
    start = datetime(2026, 12, 24, 5, tzinfo=timezone.utc)
    return [{"state": "180" if i == peak_at else str(58 + i % 7),
             "last_changed": (start + timedelta(seconds=40 * i)).isoformat()} for i in range(n)]


@pytest.mark.parametrize("n", [300, 1900])
def test_the_peak_of_a_day_is_always_in_the_answer(n):
    def ha(request):
        if "/history/" in request.url.path:
            return httpx.Response(200, json=[heart(n, 171)])
        return httpx.Response(200, json={"state": "60", "attributes": {"unit_of_measurement": "bpm"}})

    tool = build_home_control_tool(base_url="http://ha.test", token="t", canary_entities=frozenset(),
                                   client=httpx.Client(transport=httpx.MockTransport(ha)),
                                   clock=lambda: datetime(2026, 12, 25, 4, tzinfo=timezone.utc))
    raw = tool.invoke({"operation": "history", "entity_id": "sensor.heart", "hours": 24})
    assert len(raw) <= hc.READ_MAX
    out = json.loads(raw)
    assert out["highest"][1] == "180" and out["highest"] in out["changes"] and out["lowest"][1] == "58"
    assert 60 < out["average_of_the_readings"] < 62
    if n == 300:
        assert len(out["changes"]) == 300 and "note" not in out
    else:
        assert f"{len(out['changes'])} of 1900 changes shown" in out["note"] and len(out["changes"]) > 200


# ── 4, 5, 13, 18: music ──────────────────────────────────────────────────────────────────────────

OFFICE, LIVING = "media_player.office_satellite", "media_player.living_room_speaker"
SONGS = {"tracks": [{"name": "Example Song", "uri": "spotify://track/1", "artists": [{"name": "Example Band"}]},
                    {"name": "Example Song B", "uri": "spotify://track/2", "artists": [{"name": "Other Band"}]}]}


def player(state, title=None, changed=-3600, updated=None):
    return {"state": state, "last_changed": now_iso(changed),
            "last_updated": now_iso(changed if updated is None else updated),
            "attributes": {"media_title": title} if title else {}}


def play_house(play=(), states=None, after=None, library=(), **services):
    house = House({OFFICE: player("idle"), LIVING: player("idle"), **(states or {})}, after)
    house.services = {"music_assistant/play_media": list(play) if isinstance(play, tuple) else play,
                      "music_assistant/search": {"service_response": SONGS},
                      "music_assistant/get_library": (library if isinstance(library, int)
                                                      else {"service_response": {"items": list(library)}}),
                      **{k.replace("__", "/"): v for k, v in services.items()}}
    return house


def dj(house, args, device="dev-office", waits=None, **identity):
    tool = build_music_tool(base_url="http://ha.test", token="t", config_entry_id="e", client=house.client(),
                            players={"dev-office": OFFICE, "dev-living": LIVING},
                            sleep=(waits if waits is not None else []).append)
    return tool.invoke(args, config={"configurable": {"identity": {"user_id": "p1", "device_id": device, **identity}}})


def sent_songs(house):
    return [b["media_id"] for n, b in house.sent if n == "music_assistant/play_media"]


SLOW = httpx.ReadTimeout("timed out")
PLAY = {"operation": "play", "query": "example song"}


def test_a_slow_play_is_never_followed_by_a_second_song():
    house = play_house(SLOW)
    out = dj(house, PLAY)
    assert sent_songs(house) == ["spotify://track/1"]
    assert out.startswith("MAY HAVE GONE: the connection") and "office satellite shows idle" in out
    assert judged("music", PLAY, out)[0][0]["outcome"] == "uncertain"
    house = play_house(SLOW, after={OFFICE: player("playing", "Example Song", changed=1)})
    out = dj(house, PLAY)
    assert out.startswith("Done: playing Example Song by Example Band") and sent_songs(house) == ["spotify://track/1"]


@pytest.mark.parametrize("op", ["add_to_queue", "play_next"])
def test_a_slow_queue_ask_is_sent_once(op):
    house = play_house(SLOW)
    out = dj(house, {"operation": op, "query": "example song"})
    assert sent_songs(house) == ["spotify://track/1"] and out.startswith("MAY HAVE GONE: the connection")


def test_a_real_refusal_still_goes_on_to_the_next():
    house = play_house(500)
    assert "FAILED — Home Assistant said" in dj(house, PLAY)
    assert sent_songs(house) == ["spotify://track/1", "spotify://track/2"]


def test_a_silent_room_is_never_called_playing():
    waits = []
    out = dj(play_house(states={OFFICE: player("unavailable")}), PLAY, waits=waits)
    assert out.startswith("Sent, not confirmed: Example Song by Example Band was sent") and "can't be read" in out
    assert sum(waits) < 6, "inside the time a quiet voice turn has (voice_followup_skip_s)"
    receipts, told = judged("music", PLAY, out)
    assert receipts[0]["done"] == frozenset({"send"})
    assert told == [("sent a play command to the speaker", "completed"),
                    ("confirmed that the play took effect on the speaker", "pending")]
    out = dj(play_house(states={OFFICE: player("playing", "The Old One")}), PLAY)
    assert out.startswith("Sent, not confirmed:") and 'playing "The Old One"' in out


def test_a_song_that_starts_a_moment_later_is_done_and_the_look_stops_there():
    looks = iter([player("idle"), player("playing", "Example Song", changed=1)])
    waits = []
    house = play_house(after={OFFICE: lambda: next(looks)})
    assert dj(house, PLAY, waits=waits).startswith("Done: playing Example Song") and waits == [0.5]


def test_a_stop_in_a_quiet_room_reaches_the_room_that_plays():
    house = play_house(states={LIVING: player("playing", "Loud")})
    real = house.after

    def stopped():
        return player("idle", changed=1) if ("media_player/media_stop", {"entity_id": LIVING}) in house.sent \
            else player("playing", "Loud")
    real[LIVING] = stopped
    out = dj(house, {"operation": "stop"})
    assert out == "Done: stop sent to living room speaker."
    assert [b["entity_id"] for n, b in house.sent] == [OFFICE, LIVING], "its own room first, looked at after"


def test_a_stop_in_its_own_playing_room_stays_there():
    # paused by her listening ten seconds ago: still the one he meant
    house = play_house(states={OFFICE: player("paused", changed=-10), LIVING: player("playing", "Loud")},
                       after={OFFICE: player("idle", changed=-10)})
    assert dj(house, {"operation": "stop"}) == "Done: stop sent to office satellite."
    assert [b["entity_id"] for n, b in house.sent] == [OFFICE]


def test_a_stop_that_changes_nothing_says_so():
    out = dj(play_house(states={OFFICE: player("playing", "Loud")}), {"operation": "stop"})
    assert out.startswith("Sent, not confirmed: stop sent") and 'playing "Loud"' in out
    assert dj(play_house(), {"operation": "stop"}) == (
        "OK (already there): nothing was playing on office satellite or any other speaker.")
    named = play_house(states={LIVING: player("playing", "Loud")})
    assert dj(named, {"operation": "stop", "target": "office"}) == (
        "OK (already there): nothing was playing on office satellite.")
    assert len(named.sent) == 1, "a speaker he named is the only one touched"


def test_a_run_on_her_own_never_stops_a_blocked_speaker_through_the_quiet_room():
    from aerys_v2 import wakeups as wk
    house = play_house(states={LIVING: player("playing", "Loud")})
    try:
        wk.set_autonomy_blocked("living room speaker")
        assert dj(house, {"operation": "stop"}, platform="wake", unattended=True) == wk.NOT_ON_ITS_OWN
    finally:
        wk.set_autonomy_blocked("")
    assert [b["entity_id"] for n, b in house.sent] == [OFFICE]


def test_his_library_being_down_is_logged_and_said(caplog):
    house = play_house(library=500, after={OFFICE: player("playing", "Example Song", changed=1)})
    with caplog.at_level("WARNING"):
        out = dj(house, PLAY)
    assert out.startswith("His library couldn't be read, so this came from the public catalogue. Done: playing Example Song")
    assert "his library couldn't be read (HTTPStatusError)" in caplog.text
    assert judged("music", PLAY, out)[0][0]["ok"]
    from langchain_core.messages import ToolMessage
    note = [ToolMessage(content=out, name="music", tool_call_id="1")]
    said = "Playing Example Song, but I couldn't reach your library just now, so this one is the public version. Sorry."
    assert service._quiet_music_reply(said, note) == said, "by voice she may say it whole"


def test_the_music_tool_doesnt_offer_what_cant_be_done():
    tool = build_music_tool(base_url="http://ha.test", token="t", config_entry_id="e", players={})
    assert "new_playlist:" not in tool.description and "add_to_library:" not in tool.description
    assert "aren't possible" in " ".join(tool.description.split())


# ── 5: the sticky note ───────────────────────────────────────────────────────────────────────────


def sticky(house):
    from aerys_v2.tools.sticky_note import build_sticky_note_tool
    tool = build_sticky_note_tool(base_url="http://ha.test", token="t", entity_id="input_text.sticky", client=house.client())
    return tool.invoke({"message": "Milk is low"})


def test_a_note_is_up_only_when_the_house_holds_it():
    there = {"input_text.sticky": {"state": "Milk is low"}}
    assert sticky(House({}, after=there)) == "Note is up on the sticky displays: Milk is low"
    assert sticky(House({"input_text.sticky": {"state": "old"}})).startswith("Sent, not confirmed:")
    slow = {"input_text/set_value": SLOW}
    assert sticky(House({}, after=there, services=slow)).startswith("Note is up")
    assert sticky(House({}, services=slow)).startswith("MAY HAVE GONE: the connection")


# ── 6, 14, 15: timers ────────────────────────────────────────────────────────────────────────────

KITCHEN, BEDROOM = "dev-kitchen", "dev-bedroom"


class Timers:
    """Home Assistant's timer intents, with its own rules for which timer is meant (components/intent/timers.py): by
    state, then name, then the only one there is, then the one on the asking device."""

    def __init__(self, *rows, slow=(), says=True):
        self.rows = [{"id": f"t{i}", "name": n, "device_id": d, "left": left, "active": active}
                     for i, (n, d, left, active) in enumerate(rows)]
        self.slow, self.says, self.asked = set(slow), says, []

    def __call__(self, request):
        body = json.loads(request.content)
        name, data, device = body["name"], body["data"], body.get("device_id")
        self.asked.append((name, data, device))
        done = {"response_type": "action_done", "speech": {}, "data": {}}
        secs = data.get("hours", 0) * 3600 + data.get("minutes", 0) * 60 + data.get("seconds", 0)
        if name == "HassTimerStatus":
            if self.says:
                done["speech_slots"] = {"timers": [
                    {"id": r["id"], "name": r["name"], "device_id": r["device_id"], "is_active": r["active"],
                     "total_seconds_left": r["left"]} for r in self.rows]}
            return httpx.Response(200, json=done)
        if name == "HassStartTimer":
            self.rows.append({"id": f"s{len(self.asked)}", "name": data.get("name", ""), "device_id": device, "left": secs, "active": True})
        else:
            hits = [r for r in self.rows if name not in ("HassPauseTimer", "HassUnpauseTimer")
                    or r["active"] == (name == "HassPauseTimer")]
            if "name" in data:
                hits = [r for r in hits if r["name"].casefold() == data["name"].casefold()]
            if len(hits) != 1:
                on_device = [r for r in hits if r["device_id"] == device]
                if len(on_device) != 1:
                    said = "Multiple timers matched" if hits else "Timer not found"
                    return httpx.Response(200, json={"response_type": "error", "data": {"code": "failed_to_handle"},
                                                     "speech": {"plain": {"speech": said}}})
                hits = on_device
            hit = hits[0]
            if name == "HassCancelTimer":
                self.rows.remove(hit)
            elif name in ("HassIncreaseTimer", "HassDecreaseTimer"):
                hit["left"] += secs if name == "HassIncreaseTimer" else -secs
                if hit["left"] <= 0:
                    self.rows.remove(hit)
            else:
                hit["active"] = name == "HassUnpauseTimer"
        if name in self.slow:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, json=done)


def timer(ha, args, device=KITCHEN, strip=None, mirror=None):
    from aerys_v2.tools.timer import build_timer_tool
    tool = build_timer_tool(base_url="http://ha.test", token="t", strip_push=strip, mirror=mirror,
                            client=httpx.Client(transport=httpx.MockTransport(ha)),
                            speakers={KITCHEN: "assist_satellite.speaker_a", BEDROOM: "assist_satellite.bedroom_speaker"},
                            room_of={KITCHEN: "kitchen"}.get)
    identity = {"user_id": "p1", **({"device_id": device} if device else {})}
    return tool.invoke(args, config={"configurable": {"identity": identity}})


PASTA, WASH = ("pasta", KITCHEN, 432, True), ("laundry", BEDROOM, 3000, True)


def test_how_long_is_left():
    ha = Timers(PASTA, WASH)
    assert timer(ha, {"action": "status"}) == (
        "Running: 'pasta' timer on this speaker: 7 minutes 12 seconds left; 'laundry' timer on the bedroom speaker: "
        "50 minutes left.")
    assert timer(ha, {"action": "status", "name": "Pasta"}, device=None) == (
        "Running: 'pasta' timer on the kitchen speaker: 7 minutes 12 seconds left.")
    assert timer(ha, {"action": "status", "name": "eggs"}).startswith("No timer called 'eggs' is running. Running: 'pasta'")
    assert timer(ha, {"action": "status", "room": "kitchen"}, device=None).count("left") == 1
    assert timer(Timers(), {"action": "status"}) == "No timers are running."
    assert "can't see the time left" in timer(Timers(says=False), {"action": "status"})


def test_more_time_less_time_pause_and_resume():
    ha = Timers(PASTA, WASH)
    out = timer(ha, {"action": "more", "duration": "5 minutes"})
    assert out == "Timer set for 12 minutes 12 seconds from now 'pasta', with 5 minutes added."
    assert ha.asked[1] == ("HassIncreaseTimer", {"minutes": 5}, KITCHEN)
    assert judged("timer", {"action": "more", "name": "pasta", "duration": "5 minutes"}, out)[1] == [
        ("added 5 minutes to the pasta timer", "completed")]
    assert "2 minutes taken off" in timer(ha, {"action": "less", "duration": "2 minutes", "name": "pasta"})
    assert timer(ha, {"action": "pause", "name": "pasta"}) == (
        "Done: the 'pasta' timer is paused, 10 minutes 12 seconds left.")
    assert "paused" in timer(ha, {"action": "status", "name": "pasta"})
    assert timer(ha, {"action": "resume"}).startswith("Done: the 'pasta' timer is running again")


def test_a_typed_message_finds_the_timer_and_a_room_stands_for_its_speaker():
    ha = Timers(PASTA)
    assert timer(ha, {"action": "cancel", "name": "pasta"}, device=None) == "Done: cancelled the 'pasta' timer."
    assert ha.rows == []
    out = timer(ha, {"action": "start", "duration": "10 minutes", "room": "the kitchen"}, device=None)
    assert out == "Timer set for 10 minutes on the kitchen speaker — starting now."
    assert ha.rows[0]["device_id"] == KITCHEN
    assert "name a room (bedroom speaker, kitchen)" in timer(ha, {"action": "start", "duration": "5 minutes"}, device=None)
    out = timer(ha, {"action": "start", "duration": "5 minutes", "room": "garage"}, device=None)
    assert "I don't know a speaker in 'garage'" in out and "kitchen" in out and len(ha.rows) == 1


def test_a_typed_cancel_clears_the_wall_of_the_speaker_it_ran_on():
    wall = []
    timer(Timers(PASTA), {"action": "cancel"}, device=None, mirror=lambda *a: wall.append(a))
    assert wall == [(KITCHEN, None, "")]


def test_a_room_he_named_never_touches_another_rooms_timer():
    ha = Timers(PASTA)
    out = timer(ha, {"action": "cancel", "room": "bedroom"})
    assert out.startswith("There's no timer on the bedroom speaker") and "pasta" in out and len(ha.rows) == 1


def test_taking_off_more_than_is_left_ends_that_timer_and_no_other():
    wall, strip = [], []
    ha = Timers(("", KITCHEN, 300, True), ("roast", BEDROOM, 1800, True))
    out = timer(ha, {"action": "less", "duration": "10 minutes"}, mirror=lambda *a: wall.append(a), strip=lambda *a: strip.append(a))
    assert out == "Done: 10 minutes taken off, and that was all it had left: the timer has ended."
    assert wall == [(KITCHEN, None, "")] and strip == [(None, "", "", KITCHEN)] and [r["name"] for r in ha.rows] == ["roast"]


def test_another_rooms_timer_is_changed_on_that_rooms_wall_and_said_so():
    wall = []
    out = timer(Timers(PASTA), {"action": "cancel"}, device=BEDROOM, mirror=lambda *a: wall.append(a))
    assert out == "Done: cancelled the timer on the kitchen speaker." and wall == [(KITCHEN, None, "")]
    out = timer(Timers(PASTA), {"action": "more", "duration": "5 more minutes"}, device=BEDROOM)
    assert out == "Timer set for 12 minutes 12 seconds from now 'pasta' on the kitchen speaker, with 5 minutes added."


@pytest.mark.parametrize("said,secs", [("5 more minutes", 300), ("another 5 minutes", 300), ("another minute", 60),
                                       ("in 10 minutes", 600), ("10 min. 30 sec.", 630), ("1.5 hours", 5400), ("an extra five minutes", 300),
                                       ("a few more minutes", None)])
def test_ways_to_say_a_length(said, secs):
    from aerys_v2.tools.timer import parse_duration
    assert parse_duration(said) == secs


def test_two_that_fit_are_named_so_he_can_say_which():
    out = timer(Timers(PASTA, ("eggs", KITCHEN, 60, True)), {"action": "cancel"})
    assert "Multiple timers matched" in out and "'pasta'" in out and "'eggs'" in out
    from aerys_v2.turns import classify_tool_result
    assert classify_tool_result(out, None) is None, "an answer, not a failure"


def test_a_slow_start_is_looked_up_never_called_a_failure():
    ha = Timers(slow={"HassStartTimer"})
    assert timer(ha, {"action": "start", "duration": "10 minutes"}) == "Timer set for 10 minutes — starting now."
    ha = Timers(slow={"HassStartTimer"}, says=False)
    out = timer(ha, {"action": "start", "duration": "10 minutes"})
    assert out.startswith("MAY HAVE GONE: the connection") and "unreachable" not in out
    assert judged("timer", {"action": "start"}, out)[0][0]["outcome"] == "uncertain"


class Strip:
    """The desk panel's /strip: the line it shows now."""

    def __init__(self):
        self.lines = []

    def post(self, url, json=None):
        self.lines.append(json["timer"])


def test_one_timer_cancelled_leaves_the_other_on_the_desk_strip():
    from aerys_v2.panel import TimerStrip
    panel_ = Strip()
    strip = TimerStrip("http://panel.test/strip", client=panel_, async_send=False)
    ha = Timers()
    timer(ha, {"action": "start", "duration": "10 minutes", "name": "pasta"}, strip=strip)
    timer(ha, {"action": "start", "duration": "50 minutes", "name": "laundry"}, device=BEDROOM, strip=strip)
    assert panel_.lines[-1].startswith("Timer 10 minutes 'pasta' - rings"), "the next one to ring"
    timer(ha, {"action": "cancel"}, device=BEDROOM, strip=strip)
    assert panel_.lines[-1].startswith("Timer 10 minutes 'pasta' - rings")
    timer(ha, {"action": "pause", "name": "pasta"}, strip=strip)
    assert panel_.lines[-1] == ""
    timer(ha, {"action": "resume", "name": "pasta"}, strip=strip)
    assert "'pasta'" in panel_.lines[-1]
    timer(ha, {"action": "cancel", "name": "pasta"}, strip=strip)
    assert panel_.lines[-1] == ""


def test_the_strip_moves_on_when_a_timer_has_rung(monkeypatch):
    import aerys_v2.panel as panel_mod
    panel_, now = Strip(), [1_800_000_000.0]
    monkeypatch.setattr(panel_mod.time, "time", lambda: now[0])
    strip = panel_mod.TimerStrip("http://panel.test/strip", client=panel_, async_send=False)
    strip(60, "1 minute", "eggs", KITCHEN)
    strip(600, "10 minutes", "pasta", KITCHEN)
    now[0] += 60 + strip._CLEAR_GRACE_S + 1
    strip._post()                                      # what the pending look-again runs
    assert "'pasta'" in panel_.lines[-1]
    strip(None, "", "", KITCHEN)
    assert panel_.lines[-1] == ""


def test_the_factory_hands_the_timer_tool_the_houses_speakers(monkeypatch):
    from aerys_v2 import factory
    from aerys_v2.config import Settings
    from aerys_v2.tools import timer as timer_mod
    seen = {}
    real = timer_mod.build_timer_tool
    monkeypatch.setattr(timer_mod, "build_timer_tool", lambda **kw: seen.update(kw) or real(**kw))
    factory._action_tools_armed(Settings(_env_file=None, anthropic_api_key="x", ha_token="t", owner_person_id=OWNER,
                                         ha_satellite_map="dev-kitchen=assist_satellite.kitchen"))
    assert seen["speakers"] == {"dev-kitchen": "assist_satellite.kitchen"} and callable(seen["room_of"])


# ── 16: a face the panel missed ──────────────────────────────────────────────────────────────────


def test_a_face_the_panel_missed_is_sent_again(monkeypatch):
    import aerys_v2.panel as panel_mod

    class Busy:
        def __init__(self):
            self.shown, self.down = [], False

        def post(self, url, json=None):
            if self.down:
                raise httpx.ReadTimeout("uploading a face")
            self.shown.append(json["state"])

    pending = []

    class Later:
        def __init__(self, delay, fn, args=()):
            pending.append((delay, fn, args))

        def start(self):
            pass

        cancel = start
    monkeypatch.setattr(panel_mod.threading, "Timer", Later)
    busy = Busy()
    push = panel_mod.FacePusher("http://panel.test/state", client=busy, async_send=False)
    push("working")
    busy.down = True
    push("idle")                                       # she has answered; the panel is busy and misses it
    busy.down = False
    push("idle")
    assert busy.shown == ["thinking", "neutral_idle"], "the same push again is no duplicate of one never shown"
    busy.down = True
    push("working")
    busy.down = False
    delay, again, args = pending[-1]
    again(*args)
    assert delay == push._RETRY_S and busy.shown[-1] == "thinking", "and on its own, once more"
    push("idle")
    count = len(busy.shown)
    again(*args)
    assert len(busy.shown) == count, "never over a newer face"


# ── 17: a failure says so in the words the turn log knows ────────────────────────────────────────


def test_house_failures_are_recorded_as_failures():
    from langchain_core.messages import ToolMessage

    from aerys_v2.tools.house_routines import build_house_routines_tool
    from aerys_v2.tools.timer import build_timer_tool
    from aerys_v2.tools.weather import build_weather_tool
    from aerys_v2.turns import classify_tool_result, degraded_markers

    down = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500, json={"message": "no"})))

    def gone(request):
        raise httpx.ConnectError("no route")
    off = httpx.Client(transport=httpx.MockTransport(gone))
    unsupported = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={
        "response_type": "error", "speech": {"plain": {"speech": "Device does not support timers"}}, "data": {}})))
    base = {"base_url": "http://ha.test", "token": "t"}
    here = {"configurable": {"identity": {"user_id": "p1", "device_id": "dev-office"}}}
    said = []
    for client in (down, off):
        said += [
            build_timer_tool(**base, client=client).invoke({"action": "start", "duration": "5 minutes"}, config=here),
            build_timer_tool(**base, client=client).invoke({"action": "status"}, config=here),
            build_music_tool(**base, config_entry_id="e", players={"dev-office": OFFICE}, client=client).invoke(PLAY, config=here),
            build_weather_tool(**base, entity_id="weather.home", client=client).invoke({"span": "today"}),
            build_house_routines_tool(**base, client=client).invoke({"action": "list"}),
            sticky_with(client),
        ]
    said.append(build_timer_tool(**base, client=unsupported).invoke({"action": "start", "duration": "5 minutes"}, config=here))
    for text in said:
        assert classify_tool_result(text, None) is not None, text
        assert degraded_markers([ToolMessage(content=text, tool_call_id="1", name="x")]), text


def sticky_with(client):
    from aerys_v2.tools.sticky_note import build_sticky_note_tool
    return build_sticky_note_tool(base_url="http://ha.test", token="t", entity_id="input_text.sticky",
                                  client=client).invoke({"message": "hi"})


def test_a_location_read_that_fails_logs_its_type_and_nothing_else(caplog):
    from aerys_v2.tools.whereabouts import build_whereabouts_tool

    def slow(request):
        raise httpx.ReadTimeout("near 1 Example St", request=request)
    tool = build_whereabouts_tool(base_url="http://ha.test", token="t", person_entity="person.him",
                                  geocoded_entity="sensor.him_geocoded", owner_person_id=OWNER,
                                  client=httpx.Client(transport=httpx.MockTransport(slow)))
    him = {"configurable": {"thread_id": "person:o", "identity": {
        "user_id": OWNER, "platform": "discord", "privacy_context": "private", "channel_kind": "dm"}}}
    with caplog.at_level("WARNING"):
        out = tool.invoke({}, config=him)
    assert out.startswith("Current location is unavailable") and "Example St" not in out + caplog.text
    assert "the location read failed (ReadTimeout)" in caplog.text
