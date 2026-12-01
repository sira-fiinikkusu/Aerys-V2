"""The wall screen's copy of a room speaker's timers (owner ask 11/30). Offline: a fake Home Assistant on an
httpx.MockTransport that keeps one state, as the real one does."""

import json

import httpx
from pydantic import SecretStr

from aerys_v2.config import Settings
from aerys_v2.tools.home_control import WRITE_OK_PREFIX
from aerys_v2.tools.timer import build_timer_tool
from aerys_v2.tools.timer_mirror import build_timer_mirror, devices_set

KITCHEN, OFFICE = "dev-kitchen", "dev-office"
ENTITY = "sensor.kitchen_timers"
NOW = 1_800_000_000.0


class FakeHA:
    def __init__(self, *, intent_ok: bool = True, states_fail: bool = False):
        self.state = None            # what /api/states/<ENTITY> holds
        self.writes = []
        self.intent_ok = intent_ok
        self.states_fail = states_fail

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/intent/handle":
            if self.intent_ok:
                return httpx.Response(200, json={"response_type": "action_done", "speech": {}, "data": {}})
            return httpx.Response(200, json={"response_type": "error", "data": {"code": "no_valid_targets"},
                                             "speech": {"plain": {"speech": "no timer"}}})
        if path == f"/api/states/{ENTITY}":
            if self.states_fail:
                return httpx.Response(503, text="ha melted")
            if request.method == "GET":
                return httpx.Response(200, json=self.state) if self.state else httpx.Response(404)
            self.state = json.loads(request.content); self.writes.append(self.state)
            return httpx.Response(200, json=self.state)
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def timers(self):
        return (self.state or {}).get("attributes", {}).get("timers")


def make(ha, *, devices=frozenset({KITCHEN}), entity=ENTITY, now=None):
    clock = now or (lambda: NOW)
    mirror = build_timer_mirror(base_url="http://ha.test:8123", token="t0ken", entity=entity, devices=devices,
                                now_fn=clock, client=ha.client())
    tool = build_timer_tool(base_url="http://ha.test:8123", token="t0ken", client=ha.client(), mirror=mirror)
    return tool, mirror


def cfg(device_id=None):
    identity = {"user_id": "person-1", "display_name": "Robin"}
    if device_id:
        identity["device_id"] = device_id
    return {"configurable": {"identity": identity}}


def test_a_kitchen_timer_is_written_with_its_name_and_its_end():
    ha = FakeHA(); tool, _ = make(ha)
    out = tool.invoke({"action": "start", "duration": "5 minutes", "name": "pasta"}, cfg(KITCHEN))
    assert out.startswith("Timer set for 5 minutes 'pasta'")
    assert ha.timers() == [{"name": "pasta", "ends": int(NOW) + 300}]
    assert ha.state["state"] == "1" and ha.state["attributes"]["friendly_name"] == "Kitchen timers"


def test_only_the_configured_room_reaches_the_wall():
    ha = FakeHA(); tool, _ = make(ha)
    tool.invoke({"action": "start", "duration": "5 minutes"}, cfg(OFFICE))
    tool.invoke({"action": "cancel"}, cfg(OFFICE))
    assert ha.writes == []


def test_several_timers_are_kept_soonest_first_and_read_back_from_home_assistant():
    ha = FakeHA(); tool, _ = make(ha)
    tool.invoke({"action": "start", "duration": "1 hour", "name": "roast"}, cfg(KITCHEN))
    tool2, _ = make(ha)                      # a fresh process: the list must come from Home Assistant, not memory
    tool2.invoke({"action": "start", "duration": "90 seconds"}, cfg(KITCHEN))
    assert ha.timers() == [{"name": "", "ends": int(NOW) + 90}, {"name": "roast", "ends": int(NOW) + 3600}]
    assert ha.state["state"] == "2"


def test_a_named_cancel_removes_that_one_and_an_unnamed_cancel_clears_the_list():
    ha = FakeHA(); tool, _ = make(ha)
    for d, n in (("10 minutes", "Pasta"), ("20 minutes", "rice"), ("30 minutes", "")):
        tool.invoke({"action": "start", "duration": d, "name": n}, cfg(KITCHEN))
    out = tool.invoke({"action": "cancel", "name": "pasta"}, cfg(KITCHEN))
    assert out.startswith(WRITE_OK_PREFIX)
    assert [t["name"] for t in ha.timers()] == ["rice", ""]
    tool.invoke({"action": "cancel"}, cfg(KITCHEN))
    assert ha.timers() == [] and ha.state["state"] == "0"


def test_a_start_or_cancel_the_speaker_refused_writes_nothing():
    ha = FakeHA(intent_ok=False); tool, _ = make(ha)
    assert "couldn't start" in tool.invoke({"action": "start", "duration": "5 minutes"}, cfg(KITCHEN))
    assert "couldn't cancel" in tool.invoke({"action": "cancel"}, cfg(KITCHEN))
    assert ha.writes == []


def test_a_timer_with_no_device_never_reaches_the_wall():
    ha = FakeHA(); tool, _ = make(ha)
    tool.invoke({"action": "start", "duration": "5 minutes"}, cfg(None))
    assert ha.writes == []


def test_finished_timers_drop_off_a_minute_after_their_end_and_junk_rows_are_ignored():
    ha = FakeHA()
    ha.state = {"state": "9", "attributes": {"timers": [
        {"name": "long gone", "ends": NOW - 61}, {"name": "just done", "ends": NOW - 30},
        {"name": "bad", "ends": "soon"}, None, {"name": "nan", "ends": "NaN"}, {"name": "inf", "ends": "inf"}, {"ends": NOW + 86400 * 30}]}}
    tool, _ = make(ha)
    tool.invoke({"action": "start", "duration": "2 minutes", "name": "tea"}, cfg(KITCHEN))
    assert ha.timers() == [{"name": "just done", "ends": int(NOW) - 30}, {"name": "tea", "ends": int(NOW) + 120}]
    assert ha.state["state"] == "1"            # only the one still running is counted


def test_a_wall_that_cannot_be_written_never_costs_the_timer():
    ha = FakeHA(states_fail=True); tool, _ = make(ha)
    out = tool.invoke({"action": "start", "duration": "5 minutes"}, cfg(KITCHEN))
    assert out.startswith("Timer set for 5 minutes")
    assert tool.invoke({"action": "cancel"}, cfg(KITCHEN)).startswith(WRITE_OK_PREFIX)

    # the mirror itself swallows a failed write (it does not lean on the tool's own guard)
    _, mirror = make(FakeHA(states_fail=True))
    assert mirror(KITCHEN, 60, "x") is None and mirror(KITCHEN, None, "") is None

    def boom(*a):
        raise RuntimeError("mirror broke")
    t2 = build_timer_tool(base_url="http://ha.test:8123", token="t", client=FakeHA().client(), mirror=boom)
    assert t2.invoke({"action": "start", "duration": "5 minutes"}, cfg(KITCHEN)).startswith("Timer set for 5 minutes")


def test_nothing_is_built_unless_both_the_entity_and_the_devices_are_set():
    kw = dict(base_url="http://ha.test:8123", token="t")
    assert build_timer_mirror(entity=None, devices=frozenset({KITCHEN}), **kw) is None
    assert build_timer_mirror(entity=ENTITY, devices=frozenset(), **kw) is None
    assert devices_set(" a , ,b ") == frozenset({"a", "b"}) and devices_set("") == frozenset() and devices_set(None) == frozenset()


def test_the_settings_arm_it_and_the_default_is_off():
    import aerys_v2.factory as factory
    base = dict(_env_file=None, anthropic_api_key=SecretStr("sk-test"))
    assert factory._timer_mirror_for(Settings(**base)) is None
    assert factory._timer_mirror_for(Settings(ha_token=SecretStr("t"), **base)) is None
    assert factory._timer_mirror_for(Settings(ha_token=SecretStr("t"), ha_timer_mirror_entity=ENTITY, **base)) is None
    armed = factory._timer_mirror_for(Settings(ha_token=SecretStr("t"), ha_timer_mirror_entity=ENTITY,
                                               ha_timer_mirror_devices=KITCHEN, **base))
    assert callable(armed)


def test_names_are_cut_to_a_line_and_the_list_has_a_ceiling():
    ha = FakeHA(); tool, mirror = make(ha)
    mirror(KITCHEN, 60, "x" * 200)
    assert len(ha.timers()[0]["name"]) == 40
    for i in range(12):
        mirror(KITCHEN, 100 + i, f"t{i}")
    assert len(ha.timers()) == 8
