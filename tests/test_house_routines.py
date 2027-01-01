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
    kw.setdefault("sleep", lambda s: None)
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


def test_a_routine_is_read_by_the_name_her_search_shows_too(house):
    # 12/31 12:10 (#364): search_entities gave automation.cookbook_by_voice, the editor knows it as aerys_cook_voice.
    house.store["automation"]["aerys_cook_voice"] = {"id": "aerys_cook_voice", "alias": "Cookbook by voice", "triggers": [], "actions": []}
    t = routines(house)
    for name in ("cookbook_by_voice", "automation.cookbook_by_voice", "aerys_cook_voice"):
        read = json.loads(t.invoke({"action": "read", "id": name}))
        assert read["id"] == "aerys_cook_voice" and read["yours"] is False and read["config"]["alias"] == "Cookbook by voice"
    assert t.invoke({"action": "read", "id": "automation.nope"}).startswith("Not found")
    before = json.dumps(house.store, sort_keys=True)
    for call in ({"action": "remove", "id": "cookbook_by_voice"}, {"action": "off", "id": "cookbook_by_voice"}):
        assert t.invoke(call).startswith("Not done:")          # reading is all that got easier
    assert json.dumps(house.store, sort_keys=True) == before and house.services == []


def test_she_makes_changes_switches_and_removes_her_own(house):
    t = routines(house)
    out = t.invoke({"action": "save", "name": "Morning hall light", "routine": MORNING})
    rid = OWN_PREFIX + "morning_hall_light"
    assert out.startswith("Done:") and "created" in out and house.store["automation"][rid]["id"] == rid
    assert house.store["automation"][rid]["alias"] == "Morning hall light"
    assert json.loads(t.invoke({"action": "list"}))["yours"] == 1
    changed = dict(MORNING, description="Hall light, ten minutes before sunrise")
    out = t.invoke({"action": "save", "id": rid, "routine": changed})
    assert out.startswith("Done:") and "changed and saved" in out and "ten minutes" in house.store["automation"][rid]["description"]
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
    # Review 2: the shapes that named none of them by entity.
    {"domain": "lock", "type": "unlock", "device_id": "abc123", "entity_id": "9f8e7d6c5b4a3210"},
    {"domain": "alarm_control_panel", "type": "disarm", "device_id": "abc123"},
    {"action": "cover.open_cover", "target": {"area_id": "garage"}},
    {"action": "cover.toggle", "target": {"area_id": ["kitchen", "front_gate"]}},
    {"action": "script.unlock_front_door"},
    {"action": "script.disarm_alarm"},
    {"action": "button.press", "target": {"entity_id": "button.front_door_lock"}},
    {"action": "scene.turn_on", "target": {"entity_id": "scene.open_garage"}},
    {"if": [{"condition": "sun", "after": "sunset"}], "then": [{"action": "lock.unlock", "target": {"entity_id": "lock.side"}}]},
    # Review 3: plurals, and a label where an area would be.
    {"action": "cover.open_cover", "target": {"entity_id": "cover.driveway_gates"}},
    {"action": "scene.turn_on", "target": {"entity_id": "scene.all_locks_open"}},
    {"action": "cover.open_cover", "target": {"label_id": "garage"}},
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
    for word in ("Chris", "do not try another way"):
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
    # Review 2: looking, from inside the actions, is still looking.
    dict(MORNING, actions=[{"if": [{"condition": "state", "entity_id": "lock.front_door", "state": "unlocked"}],
                            "then": [{"action": "notify.notify", "data": {"message": "Front door is unlocked"}}]}]),
    dict(MORNING, actions=[{"wait_for_trigger": [{"trigger": "state", "entity_id": "cover.garage_door", "to": "closed"}]},
                           {"action": "light.turn_off", "target": {"entity_id": "light.garage_overhead"}}]),
    dict(MORNING, actions=[{"action": "notify.notify", "data": {"message": "Door: {{ states('lock.front_door') }}"}}]),
    dict(MORNING, actions=[{"condition": "state", "entity_id": "alarm_control_panel.home", "state": "armed_away"},
                           {"action": "light.turn_off", "target": {"area_id": "garage"}}]),
    dict(MORNING, actions=[{"choose": [{"conditions": [{"condition": "state", "entity_id": "lock.back_door", "state": "locked"}],
                                        "sequence": [{"action": "light.turn_on", "target": {"entity_id": "light.front_gate"}}]}]}]),
    dict(MORNING, actions=[{"action": "light.turn_on", "target": {"entity_id": "light.garage_door_sconces"}}]),
    dict(MORNING, actions=[{"repeat": {"until": [{"condition": "state", "entity_id": "lock.front_door", "state": "locked"}],
                                       "sequence": [{"delay": "00:01:00"}]}}]),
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
    blueprint = {"alias": "Auto unlock", "use_blueprint": {"path": "x/unlock.yaml", "input": {"door": "lock.front_door"}}}
    assert never_on_her_own(blueprint, routine_blocked) == ["lock.front_door"]
    blueprint["use_blueprint"]["input"]["condition"] = "away"          # review 3: an input named like a test
    blueprint["use_blueprint"]["input"]["message"] = "lock.garage_side is opening"
    assert never_on_her_own(blueprint, routine_blocked) == ["lock.front_door", "lock.garage_side"]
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
            # the real table's CHECK (db/migrations/001): the fake used to take any word, which hid a closing
            # status the database refuses (12/14: every routine row would have stayed "executing")
            assert params[0] in ("pending", "awaiting_confirmation", "executing", "succeeded", "failed", "cancelled",
                                 "expired"), params[0]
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
        ("routine_save", "succeeded"), ("routine_save", "failed"), ("routine_remove", "succeeded")]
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
        slow = build_house_routines_tool(base_url="http://ha.test", token="t", conn_factory=box, sleep=lambda s: None,
                                         client=_failing(house, on, httpx.ReadTimeout))
        out = slow.invoke(call)
        assert out.startswith("MAY HAVE GONE:") and "may or may not" in out, (call, out)
        never = build_house_routines_tool(base_url="http://ha.test", token="t", conn_factory=box, sleep=lambda s: None,
                                          client=_failing(house, on, httpx.ConnectError))
        out = never.invoke(call)
        assert out.startswith("Not done:") and "Nothing was" in out, (call, out)
    assert len(box.rows) == 6 and all(r["status"] == "failed" for r in box.rows.values())      # none left 'executing'


def test_a_switch_tells_unavailable_from_not_found(house):
    rid = OWN_PREFIX + "x"

    def handle(request):
        return httpx.Response(500, json={"message": "down"}) if request.url.path == "/api/states" else house.handle(request)
    t = build_house_routines_tool(base_url="http://ha.test", token="t", sleep=lambda s: None,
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


# --- review 2 ---------------------------------------------------------------------------------------------------


def test_she_reads_a_routine_whose_id_has_capitals_or_hyphens_and_still_changes_none_of_them(house):
    for rid in ("550e8400-e29b-41d4-a716-446655440000", "Office-Lights"):
        house.store["automation"][rid] = {"id": rid, "alias": rid, "triggers": [], "actions": []}
    t = routines(house)
    for rid in ("550e8400-e29b-41d4-a716-446655440000", "Office-Lights"):
        assert json.loads(t.invoke({"action": "read", "id": rid}))["config"]["id"] == rid
        assert t.invoke({"action": "remove", "id": rid}).startswith("Not done:")
        assert t.invoke({"action": "save", "id": rid, "routine": MORNING}).startswith("Not done:")
        assert rid in house.store["automation"] and house.store["automation"][rid]["alias"] == rid
    # hers, typed with capitals, is still hers
    assert t.invoke({"action": "save", "name": "Mine", "routine": MORNING}).startswith("Done:")
    assert t.invoke({"action": "remove", "id": "BY_AERYS_MINE"}).startswith("Done:")


def test_a_long_routine_is_cut_and_says_so(house):
    rid = "kael_office_lights"
    house.store["automation"][rid]["description"] = "x" * 20000
    out = routines(house).invoke({"action": "read", "id": rid})
    assert "[cut: " in out and len(out) < 12200


@pytest.mark.parametrize("result,outcome,backs", [
    ('Done: automation "by_aerys_x" created and loaded.', "completed", True),
    ('MAY HAVE GONE: the connection to Home Assistant broke (ReadTimeout) after the automation "by_aerys_x" was sent', "uncertain", False),
    ("Not done: Home Assistant refused the automation (400): bad. Nothing was saved.", None, False),
    ('Already on: your automation "by_aerys_x" was on before this. Nothing changed.', None, False),
    ("Not available: Home Assistant answered 500. Nothing was changed.", None, False),
])
def test_her_turn_checks_read_each_result_for_what_it_is(result, outcome, backs):
    from aerys_v2.service import _one_loop_done_kinds, _one_loop_outcome
    from aerys_v2.turns import classify_tool_result

    if outcome:
        assert _one_loop_outcome(result) == outcome
    done = _one_loop_done_kinds("house_routines", {"action": "save"}, result)
    assert bool(done) is backs
    if result.startswith("MAY HAVE GONE"):
        assert classify_tool_result(result, None) == "connection_broke_mid_send"       # never logged as ok


def test_his_list_from_settings_reaches_the_tool():
    from aerys_v2.factory import _action_tools_armed
    from test_tiering import settings_with

    tools = {t.name: t for t in _action_tools_armed(settings_with(ha_token="ha-token", autonomy_blocked="pool_pump, Sauna"))}
    out = tools["house_routines"].invoke({"action": "save", "name": "x", "routine": dict(MORNING, actions=[
        {"action": "switch.turn_on", "target": {"entity_id": "switch.sauna_heater"}}])})
    assert out.startswith("Not done:") and "switch.sauna_heater" in out


def test_the_household_and_the_reading_only_sets_do_not_carry_it():
    from aerys_v2.conversation import CONVERSATION_TOOLS
    from aerys_v2.factory import HOUSEHOLD_TOOLS

    assert "house_routines" not in HOUSEHOLD_TOOLS and "house_routines" not in CONVERSATION_TOOLS


# --- the live proof of 12/13: a save answers before Home Assistant has loaded the routine -------------------------


class Clock:
    """Time that moves only when the tool sleeps or a request is slow."""

    def __init__(self):
        self.t, self.naps = 0.0, []

    def now(self):
        return self.t

    def sleep(self, s):
        self.naps.append(s)
        self.t += s


def test_loaded_is_looked_for_before_it_is_said(house):
    clock, late = Clock(), {"left": 3}
    real_states = house.states

    def states():                                   # the new routine appears on the fourth look
        rows = real_states()
        if late["left"] > 0:
            late["left"] -= 1
            return [r for r in rows if "by_aerys" not in json.dumps(r)]
        return rows
    house.states = states
    t = routines(house, sleep=clock.sleep, clock=clock.now)
    out = t.invoke({"action": "save", "kind": "script", "name": "Slow", "routine": {"sequence": []}})
    assert out.startswith("Done:") and "created and loaded" in out and clock.naps == [0.5, 0.5, 0.5]


def test_when_it_never_shows_she_is_told_saved_and_not_yet_loaded(house):
    real_states = house.states
    house.states = lambda: [r for r in real_states() if "by_aerys" not in json.dumps(r)]
    clock = Clock()
    out = routines(house, sleep=clock.sleep, clock=clock.now).invoke(
        {"action": "save", "kind": "scene", "name": "Never", "routine": {"entities": {}}})
    assert out.startswith("Done:") and "created and saved; Home Assistant had not finished loading it" in out
    assert "and loaded" not in out and OWN_PREFIX + "never" in house.store["scene"]
    assert 5.0 <= clock.t <= 6.0                    # the whole wait stays inside its six seconds


def test_a_stalled_home_assistant_cannot_stretch_the_wait(house):
    clock, seen = Clock(), []

    def handle(request):
        if request.url.path == "/api/states" and request.method == "GET" and OWN_PREFIX + "stall" in house.store["script"]:
            seen.append(request.extensions.get("timeout", {}).get("read"))
            clock.t += seen[-1]                     # every look hangs for its whole timeout
            raise httpx.ReadTimeout("stalled", request=request)
        return house.handle(request)
    t = build_house_routines_tool(base_url="http://ha.test", token="t", sleep=clock.sleep, clock=clock.now,
                                  client=httpx.Client(transport=httpx.MockTransport(handle)))
    out = t.invoke({"action": "save", "kind": "script", "name": "stall", "routine": {"sequence": []}})
    assert out.startswith("Done:") and "had not finished loading" in out
    assert clock.t <= 6.5 and seen and max(seen) <= 3.0, (clock.t, seen)


def test_a_change_never_says_loaded_because_the_old_one_is_what_is_listed(house):
    clock = Clock()
    t = routines(house, sleep=clock.sleep, clock=clock.now)
    assert "created and loaded" in t.invoke({"action": "save", "name": "Lamp", "routine": MORNING})
    out = t.invoke({"action": "save", "id": OWN_PREFIX + "lamp", "routine": dict(MORNING, description="later")})
    assert out.startswith("Done:") and "changed and saved" in out and "loaded" not in out and clock.naps == []


def test_a_list_that_fails_says_how(house):
    def handle(request):
        return httpx.Response(401, json={"message": "unauthorized"}) if request.url.path == "/api/states" else house.handle(request)
    t = build_house_routines_tool(base_url="http://ha.test", token="t", sleep=lambda s: None,
                                  client=httpx.Client(transport=httpx.MockTransport(handle)))
    assert t.invoke({"action": "list"}) == "Not available: listing them FAILED — Home Assistant answered 401."


def test_the_wait_ends_even_when_the_clock_never_moves(house):
    real_states = house.states
    house.states = lambda: [r for r in real_states() if "by_aerys" not in json.dumps(r)]
    naps = []
    t = routines(house, sleep=naps.append, clock=lambda: 0.0)
    out = t.invoke({"action": "save", "kind": "script", "name": "Frozen", "routine": {"sequence": []}})
    assert out.startswith("Done:") and "had not finished loading" in out and len(naps) == 13
    looks = sum(1 for method, path in house.calls if path == "/api/states")
    assert looks == 13
