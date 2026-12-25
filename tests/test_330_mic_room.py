"""#330 (12/24): an open microphone whose own room was empty. She is told so right beside the words, and only then:
never on a wake word, never for another room, never when the sensor is unknown, late, or only just went quiet."""
from __future__ import annotations

import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from aerys_v2.ambient import AmbientGate
from aerys_v2.factory import AMBIENT_QUIET_ACTION_OVERLAY, AMBIENT_QUIET_OVERLAY, ambient_action_block
from aerys_v2.mic_room import EMPTY_FOR_S, TIMEOUT_S, mic_room_fn_for, room_sensors
from aerys_v2.transports.http_api import build_app
from test_330_heard_cue import HIM, OWNER, ROBIN, settings
from test_lens_surface import action_system

OFFICE, KITCHEN = "a" * 32, "b" * 32
SPEC = f"{OFFICE}=office:binary_sensor.office_occupancy"
LINE = "By its own sensors nobody was in the office, where this microphone is, when this was heard."


class Ha:
    def __init__(self, state="off", quiet_s=600.0, away=0, status=200, fail=None, text=None, wait=0.0):
        self.calls, self.fail, self.status, self.wait = [], fail, status, wait
        self.text = text if text is not None else json.dumps({"state": state, "quiet_s": quiet_s, "away": away})

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.calls.append((url, json, timeout))
        time.sleep(self.wait)
        if self.fail:
            raise self.fail
        return httpx.Response(self.status, text=self.text, request=httpx.Request("POST", url))


def armed(**kw):
    return settings(**{"voice_ambient_room_sensors": SPEC, "ha_token": "tok", "ha_base_url": "http://ha.test:8123", **kw})


def reader(ha, **kw):
    return mic_room_fn_for(armed(), post=ha, **kw)


def test_the_setting_is_read_and_a_bad_entry_is_skipped():
    assert room_sensors(f" {SPEC} , {KITCHEN}=guest room:binary_sensor.guest ") == {
        OFFICE: ("office", "binary_sensor.office_occupancy"), KITCHEN: ("guest room", "binary_sensor.guest")}
    for bad in ("office=office:binary_sensor.x", f"{OFFICE}=binary_sensor.x", f"{OFFICE}=office:light.x",
                f"{OFFICE}=off<ice:binary_sensor.x", "", None):
        assert room_sensors(bad) == {}


def test_off_by_default_and_without_a_token():
    assert mic_room_fn_for(None) is None and mic_room_fn_for(settings(ha_token="tok")) is None
    assert mic_room_fn_for(armed(ha_token=None)) is None


def test_quiet_for_three_minutes_by_home_assistants_own_clock_is_empty():
    ha = Ha(quiet_s=180.0)
    assert reader(ha)(OFFICE) == "office" and EMPTY_FOR_S == 180
    url, body, timeout = ha.calls[0]
    assert url == "http://ha.test:8123/api/template" and "binary_sensor.office_occupancy" in body["template"]
    assert "now()" in body["template"] and "unavailable" in body["template"] and timeout.read == TIMEOUT_S <= 1


@pytest.mark.parametrize("ha", [Ha("on"), Ha(quiet_s=179.0), Ha(quiet_s=151.0), Ha(away=1), Ha("unavailable"), Ha("unknown"),
                                Ha(status=500), Ha(fail=httpx.ReadTimeout("slow")), Ha(text="{}"), Ha(text="[]"),
                                Ha(text="nonsense"),
                                Ha(text='{"state": "off", "quiet_s": null, "away": 0}')])
def test_anything_but_a_surely_empty_room_says_nothing(ha):
    assert reader(ha)(OFFICE) is None


def test_a_slow_answer_is_left_behind_at_the_bound():
    began = time.monotonic()
    assert reader(Ha(wait=0.6), timeout_s=0.1)(OFFICE) is None and time.monotonic() - began < 0.4


def test_another_microphone_is_never_asked_about():
    ha = Ha()
    assert reader(ha)(KITCHEN) is None and reader(ha)(None) is None and ha.calls == []


def test_the_sentence_stands_right_behind_the_open_mic_paragraph_on_both_passes():
    who = {"user_id": "owner-1", "display_name": "Chris", "voice": True, "ambient": True}
    told = action_system({**who, "mic_room_empty": "office"})
    assert (AMBIENT_QUIET_OVERLAY in told or AMBIENT_QUIET_ACTION_OVERLAY in told) and told.count(LINE) == 1
    assert any(f"{o} {LINE}" in told for o in (AMBIENT_QUIET_OVERLAY, AMBIENT_QUIET_ACTION_OVERLAY))
    assert action_system(who) == told.replace(" " + LINE, "")          # nothing else moves
    assert ambient_action_block({**who, "mic_room_empty": "office"}) == f"\n\n{AMBIENT_QUIET_ACTION_OVERLAY} {LINE}"
    assert LINE not in action_system({**who, "ambient": False, "mic_room_empty": "office"})


def door(asked, **kw):
    return TestClient(build_app(lambda text, identity, thread: asked.append(dict(identity)) or "Sure.", "sekrit",
                                owner_person_id=OWNER, settings=armed(voice_ambient_people=kw.pop("people", "")),
                                guest_clock=lambda: 1000.0,
                                ambient_gate=AmbientGate(lambda heard, said, before: 0.9, clock=lambda: 1000.0), **kw))


def say(c, text="what's the weather tomorrow", ambient=True, device=OFFICE, speaker=HIM):
    r = c.post("/ask", headers={"Authorization": "Bearer sekrit"}, json={
        "text": text, "thread_id": "voice:beta", "voice": True, "display_name": "Chris (Voice)", "device_id": device,
        "speaker": speaker, "ambient": ambient})
    assert r.status_code == 200
    return r.json()["reply"]


@pytest.mark.parametrize("ambient,device,state,told", [(True, OFFICE, "off", "office"), (True, OFFICE, "on", None),
                                                       (False, OFFICE, "off", None), (True, KITCHEN, "off", None)])
def test_the_door_as_it_is_built_for_real_tells_her_only_on_an_open_mic_turn_from_that_room(
        monkeypatch, ambient, device, state, told):
    asked, ha = [], Ha(state)
    monkeypatch.setattr(httpx, "post", ha)                  # the settings alone arm it: no reader is handed in
    assert say(door(asked), ambient=ambient, device=device) == "Sure." and asked[0].get("mic_room_empty") == told
    assert bool([c for c in ha.calls if "/api/template" in c[0] and "last_changed" in str(c[1])]) == (
        ambient and device == OFFICE)


def test_the_households_voices_are_told_and_a_guest_who_says_her_name_is_not():
    robin = {"id": "robin", "confidence": 0.8, "scores": {"chris": 0.1, "robin": 0.8}}
    stranger = {"id": "unknown", "confidence": 0.2, "scores": {"chris": 0.2, "robin": 0.1}}
    for who, people, told in ((robin, "robin", True), (robin, "", False), (stranger, "robin", False)):
        asked, rooms = [], []
        say(door(asked, people=people, mic_room_fn=lambda d: rooms.append(d) or "office"),
            text="Aerys, what's the weather tomorrow", speaker=who)
        assert bool(asked and "mic_room_empty" in asked[0]) == told and bool(rooms) == told


def test_the_sensor_is_asked_last_so_it_never_stands_before_a_stop_or_the_heard_cue():
    order = []
    c = TestClient(build_app(lambda *a: order.append("her") or "Sure.", "sekrit", owner_person_id=OWNER, settings=armed(),
                             guest_clock=lambda: 1000.0, heard_cue_fn=lambda d: order.append("cue"),
                             ambient_gate=AmbientGate(lambda heard, said, before: 0.9, clock=lambda: 1000.0),
                             mic_room_fn=lambda d: order.append("room")))
    say(c)
    assert order == ["cue", "room", "her"]
