"""#323 (the owner, 12/13): she builds her own routines in the house. She reads every routine; she
makes, changes, switches and removes her own; one that is not hers is read-only for her."""

from __future__ import annotations

import json

import httpx
import pytest

from aerys_v2.tools.house_routines import (OWN_PREFIX, build_house_routines_tool, is_own, never_on_her_own, own_id,
                                           routine_blocked)

autonomy_blocked = routine_blocked


class House:
    """A stand-in for Home Assistant's config editor: the same paths, an upsert on POST, its own refusal."""

    def __init__(self):
        self.store = {"automation": {"kael_office_lights": {"id": "kael_office_lights", "alias": "Office lights",
                                                            "triggers": [], "actions": []},
                                     "1738427640567": {"id": "1738427640567", "alias": "His own", "triggers": [],
                                                       "actions": []},
                                     "aerys_office_wake_chime": {"id": "aerys_office_wake_chime", "alias": "Chime",
                                                                 "triggers": [], "actions": []}},
                      "script": {"restart_wifi_extender": {"alias": "Restart", "sequence": []}}, "scene": {}}
        self.calls, self.services = [], []

    def states(self):
        out = []
        for kind, items in self.store.items():
            for rid, cfg in items.items():
                name = cfg.get("alias") or cfg.get("name") or rid
                attrs = {"friendly_name": name}
                if kind != "script":
                    attrs["id"] = rid
                slug = rid if kind == "script" else name.lower().replace(" ", "_")
                out.append({"entity_id": f"{kind}.{slug}", "state": "on", "attributes": attrs})
        return out

    def handle(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        self.calls.append((method, path))
        if path == "/api/states":
            return httpx.Response(200, json=self.states())
        if path.startswith("/api/services/automation/"):
            self.services.append((path.rsplit("/", 1)[1], json.loads(request.content)))
            return httpx.Response(200, json=[])
        _, _, _, kind, _, rid = path.split("/", 5)
        items = self.store[kind]
        if method == "GET":
            return httpx.Response(200, json=items[rid]) if rid in items else httpx.Response(404, json={"message": "Resource not found"})
        if method == "POST":
            body = json.loads(request.content)
            if kind == "automation" and not isinstance(body.get("triggers", []), list):
                return httpx.Response(400, json={"message": "Message malformed: expected a list at 'triggers'"})
            items[rid] = body
            return httpx.Response(200, json={"result": "ok"})
        if method == "DELETE":
            if rid not in items:
                return httpx.Response(400, json={"message": "Resource not found"})
            del items[rid]
            return httpx.Response(200, json={"result": "ok"})
        return httpx.Response(405)


@pytest.fixture
def house():
    return House()


def routines(house, **kw):
    client = httpx.Client(transport=httpx.MockTransport(house.handle))
    return build_house_routines_tool(base_url="http://ha.test", token="t", client=client, **kw)


MORNING = {"description": "Hall light at sunrise", "triggers": [{"trigger": "sun", "event": "sunrise"}],
           "actions": [{"action": "light.turn_on", "target": {"entity_id": "light.hallway"}}]}


def test_her_ids_are_made_here_and_none_that_existed_before_is_hers():
    assert own_id("Morning hall light!") == OWN_PREFIX + "morning_hall_light"
    assert own_id(OWN_PREFIX + "x") == OWN_PREFIX + "x" and own_id("  ") == ""
    for existing in ("kael_office_lights", "1738427640567", "aerys_office_wake_chime", "aerys_keep_listening_auto_off",
                     "office_satellite_settings_restore", "hallway_chores_sunday_reset", OWN_PREFIX):
        assert not is_own(existing), existing


def test_she_lists_and_reads_every_routine_in_the_house(house):
    t = routines(house)
    listed = json.loads(t.invoke({"action": "list"}))
    assert listed["count"] == 3 and listed["yours"] == 0
    assert {r["id"] for r in listed["routines"]} == {"kael_office_lights", "1738427640567", "aerys_office_wake_chime"}
    read = json.loads(t.invoke({"action": "read", "id": "1738427640567"}))
    assert read["yours"] is False and read["config"]["alias"] == "His own"
    assert json.loads(t.invoke({"action": "list", "kind": "script"}))["routines"][0]["id"] == "restart_wifi_extender"
    assert t.invoke({"action": "read", "id": "nope"}).startswith("Not found")


def test_she_makes_changes_switches_and_removes_her_own(house):
    t = routines(house)
    out = t.invoke({"action": "save", "name": "Morning hall light", "routine": MORNING})
    rid = OWN_PREFIX + "morning_hall_light"
    assert out.startswith("Done:") and "created" in out and house.store["automation"][rid]["id"] == rid
    assert house.store["automation"][rid]["alias"] == "Morning hall light"
    assert json.loads(t.invoke({"action": "list"}))["yours"] == 1
    changed = dict(MORNING, description="Hall light, ten minutes before sunrise")
    out = t.invoke({"action": "save", "id": rid, "routine": changed})
    assert out.startswith("Done:") and "changed" in out and "ten minutes" in house.store["automation"][rid]["description"]
    assert t.invoke({"action": "on", "id": rid}).startswith("Already on") and house.services == []
    house.states = lambda: [{"entity_id": "automation.morning_hall_light", "state": "on", "attributes": {"id": rid}}]
    assert t.invoke({"action": "off", "id": rid}).startswith("Done:") and house.services[-1][0] == "turn_off"
    del house.states
    assert t.invoke({"action": "remove", "id": rid}).startswith("Done:") and rid not in house.store["automation"]
    assert t.invoke({"action": "remove", "id": rid}).startswith("Not found")


def test_a_routine_that_is_not_hers_is_read_only_for_her(house):
    t = routines(house)
    before = json.dumps(house.store, sort_keys=True)
    for rid in ("kael_office_lights", "1738427640567", "aerys_office_wake_chime"):
        for call in ({"action": "save", "id": rid, "routine": MORNING}, {"action": "remove", "id": rid},
                     {"action": "off", "id": rid}, {"action": "on", "id": rid}):
            out = t.invoke(call)
            assert out.startswith("Not done:") and "Kael" in out and "do not try" not in out, (rid, call)
    assert json.dumps(house.store, sort_keys=True) == before and house.services == []
    assert not any(method in ("POST", "DELETE") for method, _ in house.calls)


def test_a_new_routine_can_never_land_on_someone_elses_id(house):
    t = routines(house)
    # She names hers exactly like his: it becomes her own id beside his, and his is untouched.
    out = t.invoke({"action": "save", "name": "kael_office_lights", "routine": dict(MORNING, id="kael_office_lights")})
    assert out.startswith("Done:")
    assert house.store["automation"]["kael_office_lights"]["alias"] == "Office lights"
    assert house.store["automation"][OWN_PREFIX + "kael_office_lights"]["id"] == OWN_PREFIX + "kael_office_lights"


def test_home_assistants_own_refusal_comes_back_to_her_as_it_is(house):
    t = routines(house)
    out = t.invoke({"action": "save", "name": "broken", "routine": {"triggers": "at dawn", "actions": []}})
    assert out.startswith("Not done:") and "expected a list at 'triggers'" in out and "Nothing was saved" in out
    assert OWN_PREFIX + "broken" not in house.store["automation"]


@pytest.mark.parametrize("action", [
    {"action": "lock.unlock", "target": {"entity_id": "lock.front_door"}},
    {"action": "alarm_control_panel.alarm_disarm", "target": {"entity_id": "alarm_control_panel.home"}},
    {"action": "cover.open_cover", "target": {"entity_id": "cover.garage_door"}},
    {"choose": [{"sequence": [{"action": "switch.turn_on", "data": {"entity_id": ["switch.gate_opener"]}}]}]},
    {"action": "switch.toggle", "target": {"entity_id": "switch.garage_door_relay"}},
    {"action": "button.press", "target": {"entity_id": "button.garage_opener"}},
])
def test_his_alarm_locks_garage_ruling_carries_over_to_a_routine(house, action):
    assert never_on_her_own({"actions": [action]}, autonomy_blocked)
    out = routines(house).invoke({"action": "save", "name": "risky", "routine": dict(MORNING, actions=[action])})
    assert out.startswith("Not done:") and "his ruling" in out and house.store["automation"].keys() == {
        "kael_office_lights", "1738427640567", "aerys_office_wake_chime"}


def test_an_ordinary_routine_trips_nothing():
    assert never_on_her_own(MORNING, autonomy_blocked) == []
    assert never_on_her_own({"actions": [{"action": "climate.set_temperature", "data": {"temperature": 72},
                                          "target": {"entity_id": "climate.downstairs"}}],
                             "triggers": [{"trigger": "time", "at": "07:30:00"}]}, autonomy_blocked) == []


def test_scripts_and_scenes_go_the_same_way(house):
    t = routines(house)
    assert t.invoke({"action": "save", "kind": "script", "name": "Movie time",
                     "routine": {"sequence": [{"action": "light.turn_off", "target": {"entity_id": "light.living_room"}}]}}).startswith("Done:")
    assert "id" not in house.store["script"][OWN_PREFIX + "movie_time"]           # a script's id is its key
    assert t.invoke({"action": "save", "kind": "scene", "name": "Reading",
                     "routine": {"entities": {"light.office_lamp": {"state": "on", "brightness": 120}}}}).startswith("Done:")
    assert house.store["scene"][OWN_PREFIX + "reading"]["name"] == "Reading"
    assert t.invoke({"action": "remove", "kind": "script", "id": "restart_wifi_extender"}).startswith("Not done:")
    assert t.invoke({"action": "off", "kind": "script", "id": OWN_PREFIX + "movie_time"}).startswith("Not done: only an automation")


def test_it_never_raises_and_says_what_it_needs(house):
    t = routines(house)
    assert t.invoke({"action": "save", "name": "x"}).startswith("Not done: routine must be")
    assert t.invoke({"action": "save", "name": "!!!", "routine": MORNING}).startswith("Not done: give the routine a name")
    assert t.invoke({"action": "dance"}).startswith("Not done: action must be")
    assert t.invoke({"action": "list", "kind": "blueprint"}).startswith("Not done: kind must be")
    down = build_house_routines_tool(base_url="http://ha.test", token="t", client=httpx.Client(
        transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("down")))))
    assert down.invoke({"action": "list"}).startswith("Not available")
    assert down.invoke({"action": "save", "name": "x", "routine": MORNING}).startswith(("Not available", "Not done"))


def test_her_tool_is_on_his_side_of_the_house_and_names_nobody_in_it():
    import inspect

    import aerys_v2.tools.house_routines as mod
    src = inspect.getsource(mod)
    for word in ("Megan", "Chris", "do not try another way"):
        assert word not in src, word


# --- review 1 ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [
    "by_aerys_/../kael_office_lights", "by_aerys_/../../script/config/restart_wifi_extender", "../../core/config",
    "by_aerys_x?y=1", "by_aerys_x#frag", "by_aerys_x y", "by_aerys_x/", "by_aerys_%2e%2e", "kael_office_lights/..",
    "by_aerys_\u00e9", "by_aerys_x\ny",
])
def test_an_id_that_could_build_a_path_never_reaches_home_assistant(house, bad):
    t = routines(house)
    before = json.dumps(house.store, sort_keys=True)
    for call in ({"action": "remove", "id": bad}, {"action": "read", "id": bad}, {"action": "off", "id": bad},
                 {"action": "save", "id": bad, "routine": MORNING}):
        out = t.invoke(call)
        assert out.startswith("Not done:"), (call, out)
    assert house.calls == [] and json.dumps(house.store, sort_keys=True) == before
    assert not is_own(bad)


def test_one_of_hers_is_used_as_it_is_and_never_slugged_twice(house):
    t = routines(house)
    name = "a" * 59 + " b"
    assert t.invoke({"action": "save", "name": name, "routine": MORNING}).startswith("Done:")
    (rid,) = [k for k in house.store["automation"] if k.startswith(OWN_PREFIX)]
    assert not rid.endswith("_")
    assert "changed" in t.invoke({"action": "save", "id": rid, "routine": dict(MORNING, description="again")})
    assert [k for k in house.store["automation"] if k.startswith(OWN_PREFIX)] == [rid]
    odd = OWN_PREFIX + "ends_"                       # an id of hers Home Assistant holds is hers as written
    house.store["automation"][odd] = {"id": odd, "alias": "odd"}
    assert "changed" in t.invoke({"action": "save", "id": odd, "routine": MORNING}) and odd in house.store["automation"]


@pytest.mark.parametrize("routine", [
    # What a routine only WATCHES is hers to watch.
    dict(MORNING, triggers=[{"trigger": "state", "entity_id": "lock.front_door", "to": "unlocked"}]),
    dict(MORNING, conditions=[{"condition": "state", "entity_id": "alarm_control_panel.home", "state": "disarmed"}]),
    dict(MORNING, triggers=[{"trigger": "state", "entity_id": "cover.garage_door", "to": "open", "for": "00:10:00"}]),
    dict(MORNING, description="Lights when the gate opens and the alarm is off. See gateway.local for notes."),
    # A word inside a name is not the thing itself.
    dict(MORNING, actions=[{"action": "light.turn_on", "target": {"entity_id": "light.garage_overhead"}}]),
    dict(MORNING, actions=[{"action": "switch.turn_off", "target": {"entity_id": "switch.ad_blocker"}}]),
    dict(MORNING, triggers=[{"trigger": "state", "entity_id": "sensor.phone_next_alarm"}],
         actions=[{"action": "notify.notify", "data": {"message": "wall clock: {{ states('sensor.wall_clock') }}"}}]),
    dict(MORNING, actions=[{"action": "cover.close_cover", "target": {"entity_id": "cover.office_blinds"}}]),
    dict(MORNING, actions=[{"action": "switch.turn_off", "target": {"entity_id": "switch.gateway_reboot"}}]),
    dict(MORNING, actions=[{"action": "fan.turn_on", "target": {"entity_id": "fan.garage_exhaust"}}]),
])
def test_watching_is_hers_and_a_word_inside_a_name_is_not_the_thing(house, routine):
    assert never_on_her_own(routine, routine_blocked) == []
    assert routines(house).invoke({"action": "save", "name": "fine", "routine": routine}).startswith("Done:")


def test_his_own_additions_to_the_list_hold_and_the_refusal_says_what_and_why(house):
    his = lambda token: routine_blocked(token, ("pool_pump",))
    t = routines(house, blocked=his)
    out = t.invoke({"action": "save", "name": "pump", "routine": dict(MORNING, actions=[
        {"action": "switch.turn_on", "target": {"entity_id": "switch.pool_pump"}}])})
    assert out.startswith("Not done:") and "switch.pool_pump" in out and "added to that list" in out
    assert "Watching one of them as a trigger is fine" in out
    old_style = {"sequence": [{"service": "lock.lock", "entity_id": "lock.back_door"}]}
    assert never_on_her_own(old_style, routine_blocked) == ["lock.lock", "lock.back_door"]
    scene = {"entities": {"lock.front_door": "unlocked", "light.hall": "on"}}
    assert never_on_her_own(scene, routine_blocked) == ["lock.front_door"]


class Outbox:
    def __init__(self):
        self.rows = {}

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
            self.last = len(self.rows) + 1
            self.rows[self.last] = {"payload": json.loads(params[0]), "status": "executing"}
        else:
            self.rows[params[2]].update(status=params[0], error=params[1])

    def fetchone(self):
        return (self.last,)


def test_every_change_is_written_down_first_and_closed_whatever_happens(house):
    box = Outbox()
    t = routines(house, conn_factory=box)
    rid = OWN_PREFIX + "x"
    t.invoke({"action": "save", "name": "x", "routine": MORNING})
    t.invoke({"action": "save", "name": "bad", "routine": {"triggers": "no", "actions": []}})
    t.invoke({"action": "list"}); t.invoke({"action": "read", "id": rid})
    t.invoke({"action": "save", "id": "kael_office_lights", "routine": MORNING})          # refused: nothing to record
    t.invoke({"action": "remove", "id": rid})
    assert [(r["payload"]["op"], r["status"]) for r in box.rows.values()] == [
        ("routine_save", "done"), ("routine_save", "failed"), ("routine_remove", "done")]
    assert box.rows[1]["payload"] == {"op": "routine_save", "kind": "automation", "id": rid, "existed": False}


def _failing(house, on, error):
    def handle(request):
        if request.method == on[0] and request.url.path.startswith(on[1]):
            raise error("boom", request=request)
        return house.handle(request)
    return httpx.Client(transport=httpx.MockTransport(handle))


def test_when_home_assistant_does_not_answer_she_is_not_told_which_way_it_went(house):
    box = Outbox()
    rid = OWN_PREFIX + "x"
    house.store["automation"][rid] = {"id": rid, "alias": "x"}
    house.states = lambda: [{"entity_id": "automation.x", "state": "on", "attributes": {"id": rid}}]
    for on, call in ((("POST", "/api/config"), {"action": "save", "id": rid, "routine": MORNING}),
                     (("DELETE", "/api/config"), {"action": "remove", "id": rid}),
                     (("POST", "/api/services"), {"action": "off", "id": rid})):
        slow = build_house_routines_tool(base_url="http://ha.test", token="t", conn_factory=box,
                                         client=_failing(house, on, httpx.ReadTimeout))
        out = slow.invoke(call)
        assert out.startswith("Not confirmed:") and "may or may not" in out, (call, out)
        never = build_house_routines_tool(base_url="http://ha.test", token="t", conn_factory=box,
                                          client=_failing(house, on, httpx.ConnectError))
        out = never.invoke(call)
        assert out.startswith("Not done:") and "Nothing was" in out, (call, out)
    assert len(box.rows) == 6 and all(r["status"] == "failed" for r in box.rows.values())      # none left 'executing'


def test_a_switch_tells_unavailable_from_not_found(house):
    rid = OWN_PREFIX + "x"

    def handle(request):
        return httpx.Response(500, json={"message": "down"}) if request.url.path == "/api/states" else house.handle(request)
    t = build_house_routines_tool(base_url="http://ha.test", token="t",
                                  client=httpx.Client(transport=httpx.MockTransport(handle)))
    assert t.invoke({"action": "off", "id": rid}).startswith("Not available")
    assert routines(house).invoke({"action": "off", "id": rid}).startswith("Not found")


def test_a_script_and_a_scene_go_the_whole_way_round(house):
    t = routines(house)
    for kind, first, second in (("script", {"sequence": []}, {"sequence": [{"delay": "00:00:01"}]}),
                                ("scene", {"entities": {}}, {"entities": {"light.hall": "on"}})):
        rid = OWN_PREFIX + "round"
        assert "created" in t.invoke({"action": "save", "kind": kind, "name": "Round", "routine": first})
        mine = [r for r in json.loads(t.invoke({"action": "list", "kind": kind}))["routines"] if r["yours"]]
        assert [r["id"] for r in mine] == [rid], kind                   # the id she is shown is the id that works
        assert json.loads(t.invoke({"action": "read", "kind": kind, "id": rid}))["yours"] is True
        assert "changed" in t.invoke({"action": "save", "kind": kind, "id": rid, "routine": second})
        assert t.invoke({"action": "remove", "kind": kind, "id": rid}).startswith("Done:")
        assert rid not in house.store[kind]


def test_a_guest_is_never_handed_it_and_his_side_of_the_house_is():
    from aerys_v2.factory import _action_tools_armed
    from test_tiering import settings_with

    settings = settings_with(ha_token="ha-token")
    assert "house_routines" in {t.name for t in _action_tools_armed(settings)}
    assert "house_routines" not in {t.name for t in _action_tools_armed(settings, guest=True)}


def test_the_checks_that_read_her_turn_know_what_each_call_did():
    from aerys_v2.honesty_judge import WORDS
    from aerys_v2.service import ONE_LOOP_ACT_WORDS, _one_loop_call_kinds

    assert _one_loop_call_kinds("house_routines", {"action": "list"}) == {"read"}
    assert _one_loop_call_kinds("house_routines", {"action": "read", "id": "x"}) == {"read"}
    for act in ("save", "remove", "on", "off"):
        assert _one_loop_call_kinds("house_routines", {"action": act}) == {"record"}
    assert "house_routines" in ONE_LOOP_ACT_WORDS
    said = WORDS["house_routines"]
    assert said({"action": "on", "id": "by_aerys_x"}) == "switched on her own automation by_aerys_x"
    assert said({"action": "save", "kind": "scene", "name": "Reading"}) == "saved her own scene Reading"
    assert "on on" not in said({"action": "on", "id": "x"})
