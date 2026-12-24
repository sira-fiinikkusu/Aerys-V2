"""The whole house (Chris 12/14: "13. yeah lets do it"; HA_WHOLE_HOUSE): on his own turns home_control changes anything
Home Assistant has, by its exact id. A fake Home Assistant that behaves like the real one over REST (the 12/24
read-through's); made-up entities only."""
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest

import aerys_v2.tools.home_control as hc
from aerys_v2 import service
from aerys_v2.wakeups import wake_identity, wake_tools
from test_readthrough_1224_house import House, now_iso

OWNER = "00000000-0000-4000-8000-000000000001"
MEMBER = "00000000-0000-4000-8000-000000000002"
#: As his has: a fan, its light twin and a lock among the lights and switches.
KNOWN = "light.desk,switch.desk_fan,switch.garage_lamp,fan.den_tower,light.den_tower,lock.car_door,light.car_dome"
LONG_AGO = "2020-01-01T00:00:00+00:00"
HIS_TEXT = {"user_id": OWNER, "platform": "discord", "channel_kind": "dm"}


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr(hc, "_VERIFY_DELAYS_S", (0.0, 0.0))


def thing(state="off", *, at=LONG_AGO, touched=None, **attrs):
    return {"state": state, "attributes": attrs, "last_changed": at, "last_updated": touched or at}


THINGS = {
    "light.desk": thing(), "switch.desk_fan": thing(), "switch.garage_lamp": thing(friendly_name="Garage Lamp"),
    "light.new": thing(friendly_name="New Garage Light", supported_color_modes=["onoff"]),
    "input_boolean.quiet": thing(),
    "fan.tower": thing(percentage=1, percentage_step=1.0, supported_features=51),
    "fan.three": thing("on", percentage=33, percentage_step=100 / 3, supported_features=1),
    "fan.plain": thing(supported_features=48),
    "cover.blind": thing("closed", device_class="blind", current_position=0, supported_features=15),
    "cover.simple": thing("closed", supported_features=3),
    "climate.hall": thing("heat", temperature=68, hvac_modes=["off", "heat", "cool"], supported_features=385),
    "climate.car": thing("off", friendly_name="Car Climate Control", temperature=72, hvac_modes=["off", "auto"],
                         supported_features=385),
    "climate.basic": thing("heat", temperature=68, supported_features=1),
    "scene.movie": thing("2020-01-01T00:00:00+00:00"), "script.tea": thing(),
    "lock.front": thing("locked"), "alarm_control_panel.panel": thing("disarmed"),
    "cover.big": thing("closed", device_class="garage", supported_features=15),
    "switch.relay": thing(device_class="gate"),
    "cover.side": thing("closed", friendly_name="Garage"), "button.opener": thing("unknown", friendly_name="Gate opener"),
    "script.shut": thing(friendly_name="Lock Up"), "switch.speaker_alarm": thing(), "input_boolean.den_lights_lock": thing(),
    "cover.gateway_shade": thing("closed", supported_features=15),
    "button.chime": thing("unknown", friendly_name="Front Chime"),
    "number.volume": thing("30"), "select.mode": thing("Quiet"),
    "fan.den_tower": thing(friendly_name="Den Fan", percentage=1, percentage_step=1.0, supported_features=51),
    "light.den_tower": thing(friendly_name="Den Fan Light", supported_color_modes=["onoff"]),
    "lock.car_door": thing("locked"), "light.car_dome": thing(),
    "fan.dead": thing("unavailable", supported_features=49), "switch.dead": thing("unavailable"),
    "sensor.temp": thing("70"), "media_player.den": thing("idle"), "automation.night": thing("on"),
}


class Box:
    """The outbox: the intents written before a call, and how each was closed."""

    def __init__(self):
        self.opened, self.closed = [], []

    def __call__(self):
        return self

    cursor = __call__

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.row = ("brain",) if sql.startswith("SELECT holder") else (1,)
        if sql.startswith("INSERT"):
            self.opened.append(params[0])
        elif sql.startswith("UPDATE"):
            self.closed.append(params[0])

    def fetchone(self):
        return self.row


def tools(house, box=None, **kw):
    known = hc.build_home_control_tool(base_url="http://ha.test", token="t", canary_entities=hc.canary_set(KNOWN),
                                       client=house.client(), conn_factory=box, owner_person_id=OWNER, **kw)
    return known, hc.whole_house_tool(known)


def run(tool, op, target, identity=HIS_TEXT, thread="person:x", **args):
    runtime = SimpleNamespace(config={"configurable": {"identity": identity, "thread_id": thread}})
    return tool.func(operation=op, entity_id=target, runtime=runtime if identity is not None else None, **args)


def his(op, target, *, after=None, services=None, **args):
    house, box = House(THINGS, after=after, services=services), Box()
    return run(tools(house, box)[1], op, target, **args), house, box


# ---- each kind, its own service ------------------------------------------------------------------------------


@pytest.mark.parametrize("op,target,value,service_name,field,after", [
    ("open", "cover.blind", None, "cover/open_cover", {}, thing("opening", at="now")),
    ("close", "cover.blind", None, "cover/close_cover", {}, thing("closing", at="now")),
    ("set_position", "cover.blind", 40, "cover/set_cover_position", {"position": 40}, thing("opening", at="now")),
    ("set_speed", "fan.tower", "60", "fan/set_percentage", {"percentage": 60}, thing("on", at="now", percentage=60)),
    ("turn_on", "fan.tower", None, "fan/turn_on", {}, thing("on", at="now")),
    ("set_temperature", "climate.hall", 70.5, "climate/set_temperature", {"temperature": 70.5},
     thing("heat", touched="now", temperature=70.5)),
    ("set_hvac_mode", "climate.hall", "Cool", "climate/set_hvac_mode", {"hvac_mode": "cool"}, thing("cool", at="now")),
    ("turn_off", "climate.hall", None, "climate/turn_off", {}, thing("off", at="now")),
    ("toggle", "input_boolean.quiet", None, "input_boolean/toggle", {}, thing("on", at="now")),
    ("turn_on", "light.new", None, "light/turn_on", {}, thing("on", at="now")),
    ("set_value", "number.volume", 45, "number/set_value", {"value": 45}, thing("45.0", at="now")),
    ("select_option", "select.mode", "Loud", "select/select_option", {"option": "Loud"}, thing("Loud", at="now")),
])
def test_each_kind_goes_by_its_own_service_and_is_read_back(op, target, value, service_name, field, after):
    fresh = {k: (now_iso(1) if v == "now" else v) for k, v in after.items()}
    out, house, box = his(op, target, after={target: fresh}, value=value)
    assert out.startswith(hc.WRITE_OK_PREFIX) and target in out, out
    assert house.sent == [(service_name, {"entity_id": target, **field})]
    assert [json.loads(p) for p in box.opened] == [
        {"operation": op, "entity_id": target, "domain": target.split(".")[0], **field}] and box.closed == ["succeeded"]
    # Home Assistant answering with the state it changed is the same proof, with no look needed after it
    out, house, _ = his(op, target, services={service_name: [{"entity_id": target, **fresh}]}, value=value)
    assert out.startswith(hc.WRITE_OK_PREFIX) and house.read.count(target) == 1, out
    # the same call when the house took it and nothing moved is never "Done"
    out, _, _ = his(op, target, value=value)
    assert not out.startswith(hc.WRITE_OK_PREFIX)


def test_a_scene_a_script_a_button_and_a_stop_are_sent_and_say_they_cannot_be_read_back():
    for op, target, service_name in [("turn_on", "scene.movie", "scene/turn_on"), ("turn_on", "script.tea", "script/turn_on"),
                                     ("turn_off", "script.tea", "script/turn_off"), ("stop", "cover.blind", "cover/stop_cover"),
                                     ("press", "button.chime", "button/press")]:
        out, house, box = his(op, target)
        assert out.startswith(f"Done: {op} sent to {target}") and "can't be read back" in out
        assert house.sent == [(service_name, {"entity_id": target})]
        assert box.closed == ["succeeded"]
        # an error, or no answer, is never a done act, whatever its state shows since
        touched = {target: thing(now_iso(1), at=now_iso(1))}
        out, house, box = his(op, target, services={service_name: 500}, after=touched)
        assert "FAILED — Home Assistant said: no." in out and "Done" not in out and box.closed == ["failed"]
        assert house.read == [target]                                    # the read before; none after
        out, _, _ = his(op, target, services={service_name: httpx.ReadTimeout("slow")}, after=touched)
        assert out.startswith(hc.MAY_HAVE_GONE)


def test_a_list_goes_out_one_call_per_kind_known_things_among_them():
    after = {e: thing("off", at=now_iso(1)) for e in ("light.desk", "fan.tower")}
    out, house, box = his("turn_off", "light.desk, fan.tower", after=after)
    assert [s for s, _ in house.sent] == ["fan/turn_off", "light/turn_off"] and len(box.opened) == 2
    assert out.startswith("Done:")


# ---- what stops a call, before anything is sent or written down ----------------------------------------------


@pytest.mark.parametrize("op,target,value,words", [
    ("turn_off", "lock.front", None, "a lock"),
    ("turn_off", "alarm_control_panel.panel", None, "control_alarm"),
    ("close", "cover.big", None, "a garage door"),
    ("turn_on", "switch.relay", None, "a gate"),                  # by its device class
    ("close", "cover.side", None, "a garage door"),               # by a word of its name: a cover or a button only
    ("press", "button.opener", None, "a gate"),
    ("open", "cover.blind, cover.big", None, "Nothing was sent."),        # one of a list stops the list
    ("turn_off", "light.desk, light.gone", None, "no entity named light.gone. Nothing was sent."),
    ("open", "cover.gone", None, "Home Assistant has no entity named cover.gone"),
    ("turn_on", "sensor.temp", None, "isn't a kind"),
    ("turn_on", "media_player.den", None, "isn't a kind"),
    ("turn_off", "automation.night", None, "isn't a kind"),
    ("turn_on", "fan.dead", None, "fan.dead is not reachable right now"),
    ("turn_on", "button.chime", None, "only: press"),
    ("open", "light.desk", None, "can't take open, only: turn_on"),
    ("set_position", "cover.simple", 50, "only: open, close."),
    ("set_speed", "fan.plain", 50, "can't take set_speed"),
    ("turn_off", "climate.basic", None, "set_hvac_mode"),
    ("set_speed", "fan.tower", None, "needs a number"),
    ("set_speed", "fan.tower", 130, "0-100"),
    ("set_temperature", "climate.hall", "inf", "needs a number"),
    ("set_hvac_mode", "climate.hall", None, "needs a value"),
    ("open", "cover.a/../../services", None, "isn't an entity id"),
    ("open", "the office blinds", None, "Find it with search_entities"),
    ("turn_on", "reading lamp", None, "Find it with search_entities"),
    ("fly", "cover.blind", None, "Unknown operation"),
])
def test_one_plain_line_and_nothing_sent(op, target, value, words):
    out, house, box = his(op, target, value=value)
    assert words in out and "\n" not in out, out
    assert house.sent == [] and box.opened == []
    assert not out.startswith((hc.WRITE_OK_PREFIX, hc.NOOP_OK_PREFIX))


def test_the_words_hold_covers_and_buttons_only_and_only_as_whole_words():
    for op, target in [("turn_on", "light.new"), ("turn_on", "input_boolean.den_lights_lock"), ("turn_on", "switch.speaker_alarm"),
                       ("turn_on", "script.shut"), ("open", "cover.gateway_shade")]:
        _, house, _ = his(op, target)
        assert len(house.sent) == 1, target


def test_a_name_for_two_kinds_is_done_for_what_can_take_it_and_says_what_was_left():
    out, house, box = his("set_speed", "den tower", value=50, after={"fan.den_tower": thing("on", at=now_iso(1), percentage=50)})
    assert house.sent == [("fan/set_percentage", {"entity_id": "fan.den_tower", "percentage": 50})]
    assert out.startswith("Done: set_speed 50 sent to fan.den_tower (Den Fan)")
    assert "Left as is: light.den_tower (Den Fan Light) can't take set_speed" in out
    assert json.loads(box.opened[0])["skipped"] == ["light.den_tower"]
    _, house, _ = his("turn_on", "den tower")                     # both can take this one
    assert [s for s, _ in house.sent] == ["fan/turn_on", "light/turn_on"]
    out, house, _ = his("turn_on", "car")
    assert [b["entity_id"] for _, b in house.sent] == ["light.car_dome"] and "lock.car_door is a lock" in out
    out, house, _ = his("set_speed", "fan.den_tower, light.den_tower", value=50)       # a list is all or nothing
    assert house.sent == [] and out.endswith("Nothing was sent.")


def test_a_house_that_does_not_answer_is_sent_nothing(monkeypatch):
    monkeypatch.setattr(hc, "_READ_RETRY_BACKOFF_S", 0)
    seen = []

    def down(request):
        seen.append((request.method, request.url.path))
        raise httpx.ReadTimeout("slow", request=request)

    house = SimpleNamespace(client=lambda: httpx.Client(transport=httpx.MockTransport(down)))
    out = run(tools(house)[1], "open", "cover.blind, cover.simple")
    assert out.startswith("Not done: Home Assistant is unreachable")
    assert sorted(seen) == [("GET", f"/api/states/cover.{e}") for e in ("blind", "blind", "simple", "simple")]  # one retry


def test_the_reads_before_a_change_go_side_by_side():
    from threading import Barrier

    ids = ["light.new", "fan.tower", "input_boolean.quiet"]
    house, together = House(THINGS), Barrier(len(ids), timeout=5)

    def answer(request):
        if request.method == "GET" and not house.sent:
            together.wait()                     # one after the other would never get past here
        return house(request)

    slow = SimpleNamespace(client=lambda: httpx.Client(transport=httpx.MockTransport(answer)))
    run(tools(slow)[1], "turn_on", ",".join(ids))
    assert len(house.sent) == 3


# ---- the read-back: the traps the big branch's reviews found -------------------------------------------------


def test_a_three_speed_fan_goes_to_one_of_its_speeds_and_she_says_which():
    def at(pct, moved=True):
        return {"fan.three": thing("on", touched=now_iso(1) if moved else LONG_AGO, percentage=pct, percentage_step=100 / 3)}

    out = his("set_speed", "fan.three", value=40, after=at(66))[0]
    assert out.startswith("Done:") and "fan.three is on, at 66." in out
    assert "is on, at 33." in his("set_speed", "fan.three", value=40, after=at(33))[0]
    for asked, after in [(66, at(33)), (33, at(66)), (40, at(66, moved=False)), (45, None)]:     # it didn't take it
        out = his("set_speed", "fan.three", value=asked, after=after)[0]
        assert not out.startswith(("Done", "OK")) and "fan.three is on, at" in out


def test_a_blind_partly_open_is_not_open_yet():
    fifth = thing("open", current_position=20, supported_features=15)
    house = House({"cover.b": fifth})
    out = run(tools(house)[1], "open", "cover.b")
    assert not out.startswith(("Done", "OK")) and "cover.b is open, at 20." in out
    for shows, begins in [(thing("open", touched=now_iso(1), current_position=100), "Done:"),
                          (thing("opening", at=now_iso(1), current_position=25), "Done:")]:
        assert run(tools(House({"cover.b": fifth}, after={"cover.b": shows}))[1], "open", "cover.b").startswith(begins)
    # the state Home Assistant answers with, before it has moved, is no proof either
    said = [{"entity_id": "cover.b", **fifth}]
    out = run(tools(House({"cover.b": fifth}, services={"cover/open_cover": said}))[1], "open", "cover.b")
    assert not out.startswith(("Done", "OK"))


def test_a_thermostat_that_is_off_says_so_beside_the_setpoint_and_by_its_name():
    out = his("set_temperature", "climate.car", value=72)[0]
    assert out.startswith("OK (already there): climate.car (Car Climate Control) was already at 72")
    assert out.endswith("climate.car (Car Climate Control) is off, at 72.")
    out = his("set_temperature", "climate.car", value=75, after={"climate.car": {
        **THINGS["climate.car"], "attributes": {**THINGS["climate.car"]["attributes"], "temperature": 75}, "last_updated": now_iso(1)}})[0]
    assert out.startswith("Done: set_temperature 75 sent to climate.car (Car Climate Control)") and "is off, at 75." in out


def test_a_thing_that_is_not_reachable_is_never_done_or_already_so():
    gone = thing("unavailable", at=now_iso(1))
    for op, target, svc in [("turn_off", "light.desk", "light/turn_off"), ("toggle", "light.desk", "light/toggle"),
                            ("turn_on", "fan.tower", "fan/turn_on"), ("turn_off", "climate.hall", "climate/turn_off")]:
        for services in ({}, {svc: [{"entity_id": target, **gone}]}):
            out, _, _ = his(op, target, after={target: gone}, services=services)
            assert not out.startswith(("Done", "OK")) and "not reachable right now" in out, out
    # the known tool too, switch on or off: a dead switch used to read "already off"
    known = hc.build_home_control_tool(base_url="http://ha.test", token="t", canary_entities=frozenset({"switch.dead"}),
                                       client=House(THINGS).client())
    out = run(known, "turn_off", "switch.dead", None)
    assert out.startswith("Sent turn_off, but switch.dead is not reachable right now")


def test_a_blind_already_moving_proves_nothing_until_it_answers_this_command():
    moving = thing("opening", current_position=20)
    out, _, _ = his("set_position", "cover.blind", value=50, after={"cover.blind": moving})
    assert "does not show the requested state" in out.replace("\n", " ")
    out, _, _ = his("set_position", "cover.blind", value=50, after={"cover.blind": {**moving, "last_updated": now_iso(1)}})
    assert out.startswith("Done:")


def test_already_there_is_said_as_that():
    out, _, _ = his("close", "cover.blind")
    assert out.startswith(hc.NOOP_OK_PREFIX) and "already closed" in out
    out, _, _ = his("set_temperature", "climate.hall", value=68)
    assert out.startswith(hc.NOOP_OK_PREFIX) and "at 68" in out


def test_a_thermostat_still_heating_is_not_off():
    out, _, _ = his("turn_off", "climate.hall")
    assert not out.startswith(("Done", "OK")), out


def test_a_thing_that_vanishes_after_the_command_is_not_done():
    out, _, _ = his("open", "cover.blind", after={"cover.blind": None})
    assert not out.startswith(("Done", "OK")), out


def test_a_line_that_breaks_after_the_command_says_so_first_and_the_checks_read_every_answer():
    from langchain_core.messages import AIMessage, ToolMessage

    def outcome(out):
        call = {"id": "c", "name": "home_control", "args": {"operation": "open", "entity_id": "cover.blind"}}
        return service._one_loop_receipts([AIMessage(content="", tool_calls=[call]),
                                           ToolMessage(content=out, name="home_control", tool_call_id="c")])[0]["outcome"]

    broke = {"cover/open_cover": httpx.ReadTimeout("slow")}
    out, _, box = his("open", "cover.blind", services=broke)
    assert out.startswith(hc.MAY_HAVE_GONE) and box.closed == ["failed"] and outcome(out) == "uncertain"
    out, _, box = his("open", "cover.blind", services=broke, after={"cover.blind": thing("opening", at=now_iso(1))})
    assert out.startswith("Done:") and box.closed == ["succeeded"] and outcome(out) == "completed"
    out, _, box = his("open", "cover.blind", services={"cover/open_cover": 400})
    assert "FAILED — Home Assistant said" in out and box.closed == ["failed"] and outcome(out) != "completed"
    assert outcome(his("close", "cover.big")[0]) == "refused"


# ---- who ----------------------------------------------------------------------------------------------------

VOICE = {"user_id": OWNER, "voice": True, "device_id": "room-1"}
NOT_HIS = {
    "a household member": {**HIS_TEXT, "user_id": MEMBER},
    "a member's voice": {**VOICE, "user_id": MEMBER, "speaker": {"id": "member"}},
    "an unplaced voice": {**VOICE, "user_id": "voice-household"},
    "a voice with no verdict": VOICE,
    "a voice his only by default": {**VOICE, "voice_owner_assumed": True, "speaker": {"id": "unknown"}},
    "a wake-up": wake_identity(OWNER),
    "a job's return": {**wake_identity(OWNER), "home_job_return": True},
    "nobody": {}, "no turn at all (the fast path)": None,
}
HIS = {
    "typed": HIS_TEXT,
    "his voice": {**VOICE, "speaker": {"id": "chris"}},
    "a voice that leans him": {**VOICE, "voice_owner_assumed": True, "speaker": {"id": "unknown", "leans_owner": True}},
    "his glasses": {"user_id": OWNER, "surface": "lens"},
    "his glasses, spoken": {"user_id": OWNER, "surface": "lens", "voice": True, "voice_owner_assumed": True},
    "typed in a server": {**HIS_TEXT, "channel_kind": "guild"},
    "an /ask line with his id": {"user_id": OWNER},
}
CALLS = [("open", "cover.blind"), ("turn_on", "fan.tower"), ("turn_on", "light.new"), ("turn_on", "reading lamp"),
         ("turn_on", "light.desk"), ("fly", "light.desk"), ("get_state", "light.desk"), ("turn_on", "lights")]


@pytest.mark.parametrize("who", NOT_HIS)
def test_every_other_turn_is_the_known_tool_to_the_letter(who):
    for op, target in CALLS:
        (a, b) = (House(THINGS), House(THINGS))
        assert run(tools(a)[0], op, target, NOT_HIS[who]) == run(tools(b)[1], op, target, NOT_HIS[who])
        assert (a.sent, a.read) == (b.sent, b.read)
        assert all(body["entity_id"] == "light.desk" for _, body in b.sent)


@pytest.mark.parametrize("who", HIS)
def test_his_own_turns_reach_the_house(who):
    house = House(THINGS)
    run(tools(house)[1], "open", "cover.blind", HIS[who])
    assert house.sent == [("cover/open_cover", {"entity_id": "cover.blind"})]


def test_kaels_line_carries_his_id_and_is_not_him():
    house = House(THINGS)
    run(tools(house)[1], "open", "cover.blind", {"user_id": OWNER}, thread="kael:line")
    assert house.sent == []


def test_his_known_lights_and_names_take_the_same_road_as_ever():
    for op, target, args in [("turn_on", "light.desk", {}), ("turn_off", "office", {}), ("turn_on", "desk", {}), ("turn_off", "light.desk", {}),
                             ("set_brightness", "light.desk", {"brightness_pct": 30}), ("turn_on", "the lights", {})]:
        a, b = House(THINGS), House(THINGS)
        aliases = {"office": ("light.desk", "switch.desk_fan")}
        assert run(tools(a, aliases=aliases)[0], op, target, **args) == run(tools(b, aliases=aliases)[1], op, target, **args)
        assert (a.sent, a.read) == (b.sent, b.read)         # no read first: a known light is as quick as before


# ---- the switch, and which graphs hold it -------------------------------------------------------------------


def settings(**kw):
    from aerys_v2.config import Settings

    return Settings(_env_file=None, anthropic_api_key="sk-test", owner_person_id=OWNER, ha_token="tok",
                    ha_base_url="http://ha.test", ha_canary_entities=KNOWN, **kw)


def shape(tool):
    return hashlib.sha256(tool.description.encode()).hexdigest()[:16], sorted(tool.args)


#: home_control as she had it at 331dfa3, before the switch existed.
BEFORE = ("d67cb47a11b8c5fb", ["brightness_pct", "color", "entity_id", "hours", "operation"])


def in_graph(graph):
    return graph.nodes["tools"].bound.tools_by_name["home_control"]


def test_off_is_the_tool_as_it_was_and_on_changes_his_main_graph_only():
    from aerys_v2 import factory

    more = dict(wakeups=True, database_url="postgresql://u:p@localhost:1/x", home_job_her_turn=True)
    _, off = factory.action_stack_for(settings(**more), soul="S")
    _, on = factory.action_stack_for(settings(ha_whole_house=True, **more), soul="S")
    house = factory.household_action_graph_for(settings(ha_whole_house=True), soul="S")
    guest = factory.guest_action_graph_for(settings(ha_whole_house=True), soul="S")
    for tool in (in_graph(off), in_graph(off.wake_graph), in_graph(on.wake_graph), in_graph(on.return_graph),
                 in_graph(house), in_graph(guest), on.home_control_tool):
        assert shape(tool) == BEFORE
    assert "value" in in_graph(on).args and on.device_targets == off.device_targets
    assert [t for t in on.nodes["tools"].bound.tools_by_name] == [t for t in off.nodes["tools"].bound.tools_by_name]


def test_what_she_reads_with_it_on_is_true():
    from aerys_v2 import factory

    known = next(t for t in factory.action_tools_for(settings()) if t.name == "home_control")
    text = " ".join(hc.whole_house_tool(known).description.split())
    before = " ".join(known.description.split())
    assert "beta allowlist" in before and "beta allowlist" not in text
    assert "Locks, gates, the garage door and the alarm aren't worked here. If the tool refuses, tell" in text
    assert all(op in text for ops in hc.SERVICES.values() for op in ops)
    assert """can be the car's: if he meant the house and only the car has one, say that instead""" in text
    assert len(text) - len(before) < 1200


def test_inside_a_real_graph_his_call_goes_and_a_wake_ups_does_not():
    """The turn's identity and the value reach the tool the way her graphs hand them over (ToolNode), not a test's."""
    from langchain_core.messages import AIMessage
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    def through(tool, identity, value):
        graph = StateGraph(MessagesState).add_node("tools", ToolNode([tool])).add_edge(START, "tools").compile()
        call = {"id": "c", "name": "home_control",
                "args": {"operation": "set_speed", "entity_id": "fan.tower", "value": value}}
        return graph.invoke({"messages": [AIMessage(content="", tool_calls=[call])]},
                            config={"configurable": {"identity": identity, "thread_id": "t"}})["messages"][-1].content

    for value in (50, "50"):
        house = House(THINGS, after={"fan.tower": thing("on", at=now_iso(1), percentage=50)})
        known, whole = tools(house)
        assert through(whole, HIS_TEXT, value).startswith("Done: set_speed 50 sent to fan.tower")
        assert house.sent == [("fan/set_percentage", {"entity_id": "fan.tower", "percentage": 50})]
    house = House(THINGS)
    known, _ = tools(house)
    assert "Unknown operation" in through(wake_tools([known])[0], wake_identity(OWNER), 50) and house.sent == []


def test_the_fast_path_leaves_a_fan_to_her_specialist_with_the_switch_on():
    command = {"operation": "turn_on", "entity_id": "den tower"}

    def seed(whole, command=command):
        house, record = House(THINGS), {"command": command}
        service.LAST_REFLEX.set(SimpleNamespace(record=record))
        graph = SimpleNamespace(home_control_tool=tools(house)[0], whole_house=whole)
        return service._direct_device_seed(graph, ["asked"]), house, record["device"]["direct"]

    try:
        out, house, direct = seed(True)
        assert out == ["asked"] and house.sent == [] and "executed" not in direct
        out, house, direct = seed(False)                          # off: she is handed the refusal, as before
        assert out[-1].content.startswith(hc.KIND_REFUSED) and house.sent == [] and direct["executed"]
        out, house, _ = seed(True, {"operation": "turn_on", "entity_id": "light.desk"})
        assert len(house.sent) == 1 and len(out) == 3             # a known light is as quick as ever
    finally:
        service.LAST_REFLEX.set(None)


def test_search_says_where_a_thing_is_only_with_the_switch_on():
    states = [{"entity_id": e, **THINGS[e]} for e in ("climate.car", "climate.hall")]
    states.append({"entity_id": "sensor.climate_age", **thing("3")})
    asked = []

    def answer(request):
        if request.url.path == "/api/states":
            return httpx.Response(200, json=states)
        asked.append(json.loads(request.content)["template"])
        return httpx.Response(200, text="climate.car\t\tThe Car\nclimate.hall\tHall\tWall Unit") if ok else httpx.Response(500)

    def search(places):
        tool = hc.build_search_entities_tool(base_url="http://ha.test", token="t", places=places,
                                             client=httpx.Client(transport=httpx.MockTransport(answer)))
        return tool.func(query="climate").splitlines()

    ok = True
    plain = search(False)
    assert asked == []
    lines = search(True)
    assert lines[0] == plain[0] + " | device: The Car" and lines[1] == plain[1] + " | area: Hall, device: Wall Unit"
    assert lines[2] == plain[2] and len(asked) == 1 and "sensor" not in asked[0]
    ok = False
    assert search(True) == plain                                  # no answer costs the extra words, never the search
