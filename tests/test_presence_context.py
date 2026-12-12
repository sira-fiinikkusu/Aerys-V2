"""Her gap #101, passive half: which rooms show occupancy, as ambient owner-only context.

The active half (speaking because someone arrived) is deliberately NOT built — each
event would be a new metered turn and a behaviour change (Chris, 2026-09-21).
"""
import json

import httpx
import pytest

from aerys_v2.config import Settings
from aerys_v2.factory import presence_block, presence_fn_for, set_owner_id
from aerys_v2.services.presence import DEFAULT_ROOMS, format_presence, parse_rooms

OWNER = "6e6bcbed-0000-0000-0000-000000000000"


@pytest.fixture(autouse=True)
def _owner():
    set_owner_id(OWNER)
    yield
    set_owner_id(None)


def test_without_a_configured_owner_the_block_stays_shut():
    set_owner_id(None)
    assert presence_block({"user_id": OWNER, "privacy_context": "private"}, lambda: ["office"]) == ""


def settings(**kw):
    return Settings(_env_file=None, anthropic_api_key="x", ha_token="ha-tok", **kw)


# --- the wording is careful on purpose ---------------------------------------

def test_the_block_reports_occupancy_and_refuses_to_name_a_person():
    text = format_presence(["office", "living room"], spoken_from="office")
    assert text.startswith("\n\n[House presence]")
    assert "Rooms showing occupancy right now: office, living room." in text
    assert "He is speaking from the office." in text
    # the limit is stated IN the block: several rooms read occupied at once, and an
    # occupancy sensor cannot tell Chris from Robin from a pet.
    assert "do not say WHO" in text and "never assert where someone is" in text
    assert "Chris is in" not in text


def test_nothing_to_say_is_silence_not_a_claim():
    assert format_presence([], None) == ""
    assert "No room is showing occupancy" in format_presence([], spoken_from="office")


def test_room_spec_parses_and_survives_typos():
    assert parse_rooms("") == DEFAULT_ROOMS and parse_rooms("   ") == DEFAULT_ROOMS
    assert parse_rooms(" Office = binary_sensor.a , broken , =x, den=binary_sensor.b ") == {
        "office": "binary_sensor.a", "den": "binary_sensor.b"}
    assert parse_rooms("all,junk,entries") == DEFAULT_ROOMS   # never an empty map


# --- the gate ------------------------------------------------------------------

def test_presence_is_off_until_armed():
    assert presence_fn_for(settings()) is None                      # flag off
    assert presence_fn_for(Settings(_env_file=None, anthropic_api_key="x",
                                    presence_context=True)) is None  # no HA token


def test_the_owner_gate_lives_in_the_block_not_the_call_site():
    """Presence disclosure is an allowlisted surface: an ambient block must not hand a
    guild member the answer the presence TOOL refuses them."""
    fn = lambda: ["office"]  # noqa: E731
    assert presence_block({"user_id": OWNER, "privacy_context": "public"}, fn) == ""
    assert presence_block({"user_id": "guild-member", "privacy_context": "private"}, fn) == ""
    assert presence_block({"privacy_context": "private"}, fn) == ""
    assert presence_block({"user_id": OWNER, "privacy_context": "private"}, fn).startswith("\n\n[House presence]")
    assert presence_block({"user_id": OWNER, "privacy_context": "private"}, None) == ""


def test_a_dark_house_costs_the_block_never_the_turn():
    def boom():
        raise OSError("HA is down")

    assert presence_block({"user_id": OWNER, "privacy_context": "private"}, boom) == ""


# --- the read ------------------------------------------------------------------

def test_the_whole_house_is_read_in_ONE_request_not_one_per_room():
    """A per-entity loop is N round trips and N timeouts — a slow-but-alive HA would
    add seconds to every turn. One template call answers all of them."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert request.headers["Authorization"] == "Bearer ha-tok"
        assert request.url.path == "/api/template" and request.method == "POST"
        tpl = json.loads(request.content)["template"]
        assert "binary_sensor.office_occupancy" in tpl and "binary_sensor.sunroom_occupancy" in tpl
        return httpx.Response(200, text='{"rooms": ["office", "living room"], "person": "home", "room": "Office"}')

    real = httpx.Client
    try:
        httpx.Client = lambda **kw: real(transport=httpx.MockTransport(handler), **kw)  # type: ignore[misc]
        fn = presence_fn_for(settings(presence_context=True))
        assert fn is not None and fn() == ["office", "living room"]
    finally:
        httpx.Client = real  # type: ignore[misc]
    assert len(calls) == 1, "one request for the whole house"


def test_an_unhappy_home_assistant_is_silence_not_a_guess():
    for resp in (httpx.Response(500, text="nope"), httpx.Response(200, text=""),
                 httpx.Response(200, text="office,living room"), httpx.Response(200, text='{"rooms": 3}')):
        real = httpx.Client
        try:
            httpx.Client = lambda **kw: real(transport=httpx.MockTransport(lambda r: resp), **kw)  # type: ignore[misc]
            fn = presence_fn_for(settings(presence_context=True))
            assert fn() == []
        finally:
            httpx.Client = real  # type: ignore[misc]


# --- his whereabouts (BLE soak, approved 2026-10-03) ---------------------------

NO_TIMES = "This is his state right now; it carries no times, so never say when he arrived or moved."


def home_line():
    return "Chris's own phone says he is home - that is him, so you can say it plainly."

from aerys_v2.services.presence import format_whereabouts  # noqa: E402


def test_home_and_away_are_stated_plainly():
    home = "Chris's own phone says he is home - that is him, so you can say it plainly."
    no_times = "This is his state right now; it carries no times, so never say when he arrived or moved."
    assert format_whereabouts("home", "") == [home, no_times]
    assert format_whereabouts("not_home", "Office") == ["Chris's own phone says he is away from home right now.", NO_TIMES]
    for unknown in ("", None, "unknown", "unavailable"):
        assert format_whereabouts(unknown, "Office") == [], "no person state is silence"


def test_the_office_is_likely_and_every_other_room_is_only_a_hint():
    office = format_whereabouts("home", "Office")
    assert office[1].startswith("His phone has settled in the office, so he is most likely there")
    (_, bedroom, _) = format_whereabouts("home", "Bedroom")
    assert "might be in the bedroom" in bedroom and "never act on it or state it as fact" in bedroom
    assert format_whereabouts("home", "away") == [home_line(), NO_TIMES], "phone not seen: home only"


def test_whereabouts_alone_make_a_block_without_an_empty_occupancy_line():
    text = format_presence([], None, whereabouts=("home", "Office"))
    assert text.startswith("\n\n[House presence]") and "says he is home" in text
    assert "No room is showing occupancy" not in text


def test_the_satellite_he_speaks_through_beats_the_lagging_phone_room():
    text = format_presence(["bedroom"], spoken_from="bedroom", whereabouts=("home", "Office"))
    assert "says he is home" in text and "He is speaking from the bedroom." in text
    assert "office" not in text.lower().replace("occupancy", "")


def test_the_one_request_also_carries_his_person_and_settled_room():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        tpl = json.loads(request.content)["template"]
        seen.append(tpl)
        return httpx.Response(200, text='{"rooms": ["office"], "person": "home", "room": "Office"}')

    real = httpx.Client
    try:
        httpx.Client = lambda **kw: real(transport=httpx.MockTransport(handler), **kw)  # type: ignore[misc]
        fn = presence_fn_for(settings(presence_context=True))
        snapshot = fn()
    finally:
        httpx.Client = real  # type: ignore[misc]
    assert len(seen) == 1 and "states('person.chris')" in seen[0] and "states('sensor.chris_settled_room')" in seen[0]
    # Serialized by HA as JSON (rendered live 10/03: {"rooms":["office"],"person":"home","room":"Office"});
    # a plain-text join would let a room name shift his fields.
    assert seen[0].startswith("{{ {'rooms': [") and seen[0].endswith("} | to_json }}"), seen[0]
    assert "'person': states(" in seen[0] and "'room': states(" in seen[0]
    assert snapshot == ["office"] and snapshot.whereabouts == ("home", "Office")
    set_owner_id(OWNER)        # presence_fn_for re-reads the owner from settings (unset here)
    fn = lambda: snapshot  # noqa: E731
    block = presence_block({"user_id": OWNER, "privacy_context": "private"}, fn)
    assert "most likely there" in block and "Rooms showing occupancy right now: office." in block
    assert presence_block({"user_id": OWNER, "privacy_context": "public"}, fn) == "", "owner + private only"


def test_a_room_name_can_never_shift_his_fields():
    """Codex, 2026-10-03: with a ';;' text format, a room named 'den;;annex' parsed
    'annex' as his person state and told her he was away. JSON carries each field."""
    answer = json.dumps({"rooms": ["den;;annex", "a,b"], "person": "home", "room": "Office"})
    real = httpx.Client
    try:
        httpx.Client = lambda **kw: real(transport=httpx.MockTransport(  # type: ignore[misc]
            lambda r: httpx.Response(200, text=answer)), **kw)
        snapshot = presence_fn_for(settings(presence_context=True, presence_rooms="den;;annex=binary_sensor.x"))()
    finally:
        httpx.Client = real  # type: ignore[misc]
    assert snapshot == ["den;;annex", "a,b"] and snapshot.whereabouts == ("home", "Office")


@pytest.mark.parametrize("answer,rooms,whereabouts", [
    ({"rooms": [], "person": "home", "room": 7}, [], ("", "")),          # a bad room states nothing about him
    ({"rooms": [], "person": None, "room": "Office"}, [], ("", "")),     # a bad person state, likewise
    ({"rooms": ["office", 3, ""], "person": "home", "room": "Office"}, ["office"], ("home", "Office")),
    ({"rooms": "office", "person": "home", "room": "Office"}, [], None),  # not a list: silence, not letters
    ({"rooms": {"office": False}, "person": "home", "room": "Office"}, [], None),
    (["office"], [], None),
])
def test_a_malformed_answer_is_silence_field_by_field(answer, rooms, whereabouts):
    real = httpx.Client
    try:
        httpx.Client = lambda **kw: real(transport=httpx.MockTransport(  # type: ignore[misc]
            lambda r: httpx.Response(200, text=json.dumps(answer))), **kw)
        snapshot = presence_fn_for(settings(presence_context=True))()
    finally:
        httpx.Client = real  # type: ignore[misc]
    assert snapshot == rooms and getattr(snapshot, "whereabouts", None) == whereabouts
    if whereabouts == ("", ""):
        assert format_presence(snapshot, None, whereabouts=snapshot.whereabouts) == ""


def test_only_a_private_owner_turn_hears_where_he_is():
    snapshot_fn = lambda: __import__("aerys_v2.factory", fromlist=["PresenceSnapshot"]).PresenceSnapshot(  # noqa: E731
        [], whereabouts=("home", "Office"))
    for privacy in (None, "", "guild", "public"):
        identity = {"user_id": OWNER} if privacy is None else {"user_id": OWNER, "privacy_context": privacy}
        assert presence_block(identity, snapshot_fn) == "", privacy
    assert "most likely there" in presence_block({"user_id": OWNER, "privacy_context": "private"}, snapshot_fn)


def test_a_voice_turn_keeps_home_and_drops_the_lagging_phone_room():
    from aerys_v2.factory import PresenceSnapshot
    fn = lambda: PresenceSnapshot([], whereabouts=("home", "Office"))  # noqa: E731
    text = presence_block({"user_id": OWNER, "privacy_context": "private", "voice": True}, fn)
    assert "says he is home" in text and "office" not in text.lower()


# --- 12/12: the room of the satellite he is speaking through (spoken_from was never wired from 9/21; from 10/03 a
# voice turn knew no room at all, and she offered "the bedroom lights" while he sat in the office) ---

OFFICE_SAT = "0ff1ce0000000000000000000000a001"
BEDROOM_SAT = "bed0000000000000000000000000b002"


def _snap(room="Bedroom"):
    from aerys_v2.factory import PresenceSnapshot
    return lambda: PresenceSnapshot([], whereabouts=("home", room))


def test_a_voice_turn_names_the_room_of_the_satellite_he_speaks_through():
    asked = []
    room_of = lambda d: asked.append(d) or {OFFICE_SAT: "office"}.get(d)  # noqa: E731
    text = presence_block({"user_id": OWNER, "privacy_context": "private", "voice": True, "device_id": OFFICE_SAT},
                          _snap("Bedroom"), satellite_room_fn=room_of)
    assert "He is speaking from the office." in text
    assert "bedroom" not in text.lower(), "the lagging phone room never contradicts the satellite"
    assert asked == [OFFICE_SAT]


def test_an_unknown_satellite_room_keeps_the_old_home_away_only_answer():
    text = presence_block({"user_id": OWNER, "privacy_context": "private", "voice": True, "device_id": "f" * 32},
                          _snap("Office"), satellite_room_fn=lambda d: None)
    assert "says he is home" in text and "office" not in text.lower() and "speaking from" not in text


def test_a_satellite_lookup_that_raises_costs_only_the_room():
    def boom(_):
        raise RuntimeError("HA down")
    text = presence_block({"user_id": OWNER, "privacy_context": "private", "voice": True, "device_id": OFFICE_SAT},
                          _snap(), satellite_room_fn=boom)
    assert "says he is home" in text and "speaking from" not in text


def test_the_satellite_room_is_only_asked_on_his_private_voice_turns():
    asked = []
    room_of = lambda d: asked.append(d) or "office"  # noqa: E731
    for identity in ({"user_id": "guest", "privacy_context": "private", "voice": True, "device_id": OFFICE_SAT},
                     {"user_id": OWNER, "privacy_context": "public", "voice": True, "device_id": OFFICE_SAT}):
        assert presence_block(identity, _snap(), satellite_room_fn=room_of) == ""
    typed = presence_block({"user_id": OWNER, "privacy_context": "private"}, _snap("Office"), satellite_room_fn=room_of)
    assert "speaking from" not in typed and "most likely there" in typed, "a typed turn keeps his phone's room"
    assert asked == [], "the fence comes first; a typed turn never asks"


def _sat_settings(**kw):
    return settings(ha_satellite_map=f"{OFFICE_SAT}=assist_satellite.office,{BEDROOM_SAT}=assist_satellite.bed", **kw)


def _with_ha(handler, fn):
    real = httpx.post
    try:
        httpx.post = lambda url, **kw: handler(httpx.Request("POST", url, headers=kw.get("headers"),  # type: ignore[misc]
                                                              content=json.dumps(kw.get("json")).encode()))
        return fn()
    finally:
        httpx.post = real  # type: ignore[misc]


def test_satellite_rooms_come_from_home_assistant_once_and_only_for_mapped_satellites():
    from aerys_v2.factory import satellite_room_fn_for
    calls = []

    def handler(request):
        calls.append(json.loads(request.content)["template"])
        assert request.url.path == "/api/template" and request.headers["Authorization"] == "Bearer ha-tok"
        return httpx.Response(200, text="Office\n")

    room_of = satellite_room_fn_for(_sat_settings())
    assert _with_ha(handler, lambda: [room_of(OFFICE_SAT), room_of(OFFICE_SAT)]) == ["office", "office"]
    assert len(calls) == 1 and OFFICE_SAT in calls[0], "asked once, then remembered"
    assert _with_ha(handler, lambda: [room_of("a" * 32), room_of("not-hex'}}{{"), room_of(""), room_of(None)]) == [None] * 4
    assert len(calls) == 1, "an unmapped or malformed device id never reaches the template"


def test_a_failed_satellite_lookup_is_retried_later_not_every_turn():
    from aerys_v2.factory import satellite_room_fn_for
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(500, text="boom")

    room_of = satellite_room_fn_for(_sat_settings())
    assert _with_ha(handler, lambda: [room_of(BEDROOM_SAT), room_of(BEDROOM_SAT)]) == [None, None]
    assert len(calls) == 1, "a failure waits before asking again"


def test_the_presence_reader_carries_the_satellite_lookup_to_every_graph():
    fn = presence_fn_for(_sat_settings(presence_context=True))
    assert fn is not None and callable(getattr(fn, "satellite_room", None))
    assert getattr(presence_fn_for(settings(presence_context=True)), "satellite_room", "missing") is None


def _voice_prompt(build, owner_room="Bedroom"):
    """The system prompt a real graph builds for his private voice turn from the office satellite."""
    from langchain_core.messages import AIMessage, HumanMessage
    from aerys_v2.factory import PresenceSnapshot

    class Recorder:
        def __init__(self):
            self.prompts = []

        def bind_tools(self, *a, **kw):
            return self

        def invoke(self, messages, *a, **kw):
            self.prompts.append(messages)
            return AIMessage(content="reply")

    def reader():
        return PresenceSnapshot([], whereabouts=("home", owner_room))
    reader.satellite_room = lambda d: {OFFICE_SAT: "office"}.get(d)
    model = Recorder()
    graph = build(model, reader)
    identity = {"user_id": OWNER, "privacy_context": "private", "voice": True, "device_id": OFFICE_SAT}
    graph.invoke({"messages": [HumanMessage(content="I'm winding down", id="h")]},
                 {"configurable": {"thread_id": "voice:room-check", "identity": identity,
                                   "action_context_memo": {}}})   # the memoized call site (review 12/12)
    return model.prompts[0][0].content


def test_both_minds_hear_the_room_he_speaks_from_through_the_real_call_sites():
    """The 9/21 line existed and was tested; nothing ever passed the room into it. This drives the CALL SITES."""
    from aerys_v2.factory import build_action_graph, build_graph
    chat = _voice_prompt(lambda m, r: build_graph(m, "SOUL", presence_fn=r))
    tools = _voice_prompt(lambda m, r: build_action_graph(m, "SOUL", [], overlay="", presence_fn=r))
    for system in (chat, tools):
        assert "He is speaking from the office." in system
        assert "bedroom" not in system.lower()


def test_a_failed_house_read_stays_silent_even_with_a_remembered_satellite_room():
    """Review 12/12: HA down = an empty snapshot; a cached room must not turn that into 'no room is showing occupancy'."""
    from aerys_v2.factory import PresenceSnapshot
    text = presence_block({"user_id": OWNER, "privacy_context": "private", "voice": True, "device_id": OFFICE_SAT},
                          lambda: PresenceSnapshot([]), satellite_room_fn=lambda d: "office")
    assert text == ""


def test_a_house_satellite_means_he_is_home_even_while_his_phone_lags_as_away():
    from aerys_v2.factory import PresenceSnapshot
    text = presence_block({"user_id": OWNER, "privacy_context": "private", "voice": True, "device_id": OFFICE_SAT},
                          lambda: PresenceSnapshot([], whereabouts=("not_home", None)),
                          satellite_room_fn=lambda d: "office")
    assert "He is speaking from the office." in text and "away" not in text.lower()
