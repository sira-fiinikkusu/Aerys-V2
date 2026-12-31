"""#330, 12/29: the living room speaker listens for her name and without it. A turn that began with "hey Aerys" was said
to her, so it is never judged; every other one is, as before. The component's own method runs here, on stand-ins for
Home Assistant's registries."""
import ast
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SRC = Path(__file__).parents[1] / "ha_custom_components/aerys_conversation/conversation.py"
NOW = datetime(2026, 12, 29, 19, 0, tzinfo=timezone.utc)
SWITCH, WOKE = "switch.den_listen_without_wake_word", "sensor.den_last_wake_word"


@pytest.fixture
def ambient(monkeypatch):
    tree = ast.parse(SRC.read_text())
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in ("_ambient", "_named")]
    consts = [n for n in tree.body if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", "").startswith(("AMBIENT_", "LAST_WAKE_", "HER_NAME_"))]
    ns = {"_LOGGER": SimpleNamespace(warning=lambda *a: None)}
    exec(compile(ast.Module(body=[*consts, *fns], type_ignores=[]), str(SRC), "exec"), ns)
    entries: list = []
    er, dt = ModuleType("entity_registry"), ModuleType("dt")
    er.async_get = lambda hass: "registry"
    er.async_entries_for_device = lambda reg, device_id: entries
    dt.utcnow = lambda: NOW
    helpers, util = ModuleType("homeassistant.helpers"), ModuleType("homeassistant.util")
    helpers.entity_registry, util.dt = er, dt
    for name, mod in (("homeassistant", ModuleType("homeassistant")), ("homeassistant.helpers", helpers),
                      ("homeassistant.util", util)):
        monkeypatch.setitem(sys.modules, name, mod)

    def ask(states: dict, off_for: float = 3600, by_id: dict | None = None, **firmware) -> bool:
        entries[:] = [SimpleNamespace(**{"domain": e.split(".")[0], "entity_id": e, "unique_id": "", "original_name": "",
                                         **firmware.get(e.split(".")[0], {}), **(by_id or {}).get(e, {})}) for e in states]
        got = {e: SimpleNamespace(state=s, last_changed=NOW - timedelta(seconds=off_for))
               for e, s in states.items() if s is not None}
        return ns["_ambient"](SimpleNamespace(hass=SimpleNamespace(states=got)), "dev")
    return ask


@pytest.mark.parametrize("order", [1, -1])
def test_her_name_is_never_judged_whatever_the_switch_says(ambient, order):
    for switch in ("on", "off", "unavailable"):
        assert ambient(dict([(SWITCH, switch), (WOKE, "hey Aerys")][::order])) is False


@pytest.mark.parametrize("woke", ["Just talk (Aerys listens)", "unknown", "unavailable", "", None, "Alexa"])
def test_anything_else_is_judged_while_the_switch_is_on(ambient, woke):
    assert ambient({SWITCH: "on", WOKE: woke}) is True


def test_the_other_rooms_are_as_they_were(ambient):
    assert ambient({SWITCH: "on"}) is True
    assert ambient({SWITCH: "off"}) is False
    assert ambient({SWITCH: "off"}, off_for=5) is True          # just switched off: its last sentence may still come
    assert ambient({SWITCH: None}) is True
    assert ambient({}) is False


@pytest.mark.parametrize("known_by", [{"original_name": "Last wake word"}, {"unique_id": "AA:BB/sensor/Last wake word"}])
def test_her_name_still_counts_when_the_sensor_was_renamed(ambient, known_by):
    states = {SWITCH: "on", "sensor.den_last_wake_word_2": "hey Aerys"}
    assert ambient(states) is True                              # any other sensor means nothing
    assert ambient(states, sensor=known_by) is False


@pytest.mark.parametrize("known_by", [{"original_name": "Listen without wake word"},
                                      {"unique_id": "AA:BB/switch/Listen without wake word"}])
def test_a_renamed_switch_is_still_the_switch(ambient, known_by):
    assert ambient({"switch.couch": "on"}) is False
    assert ambient({"switch.couch": "on"}, switch=known_by) is True
    assert ambient({"switch.couch": "off"}, switch=known_by) is False


@pytest.mark.parametrize("order", [1, -1])
def test_two_sensors_never_let_an_old_one_speak_for_the_room(ambient, order):
    """Codex 12/30: a left-over sensor that still reads "hey Aerys" must not pass talk that wasn't for her."""
    left_over, now = "sensor.den_last_wake_word", "sensor.couch"
    ours = {"original_name": "Last wake word"}
    states = dict([(SWITCH, "on"), (left_over, "hey Aerys"), (now, "Just talk (Aerys listens)")][::order])
    assert ambient(states, by_id={now: ours}) is True                          # the firmware's own name decides
    assert ambient(states, by_id={now: ours, left_over: ours}) is True         # both are: they disagree, so it is judged
    assert ambient({**states, now: "hey Aerys"}, by_id={now: ours}) is False
