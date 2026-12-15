"""The household tier (owner 12/05 20:57: "yes unscored voice gets household tier, not mine."; 20:58: a clip that was
scored but leans nobody goes the same way; 21:03: D43 kept).

A voice turn she could not place is nobody's in particular: it takes the household identity on a thread of its own
per device, and a closed graph with the house and the calendars plus a guest's tools. His glasses stay his (11/27), a
clip that clearly leans him stays his (11/30), and a clip right after him on the same speaker stays his (D43).
Placeholder ids and text only."""

from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from aerys_v2.router import RouteDecision
from aerys_v2.state import HOUSEHOLD_VOICE_ID, VOICE_OWNER_ASSUMED_KEY
from aerys_v2.transports.http_api import build_app

OWNER = "11111111-1111-1111-1111-111111111111"
ROBIN = "22222222-2222-2222-2222-222222222222"
HIS = f"person:{OWNER}"


def settings(**kw):
    from aerys_v2.config import Settings
    return Settings(_env_file=None, anthropic_api_key="x", owner_person_id=OWNER,
                    voice_speaker_persons=f"chris={OWNER},robin={ROBIN}", **kw)


class Door:
    def __init__(self, **kw):
        self.now, self.seen = {"t": 1000.0}, []

        def ask(text, identity, thread_id):
            self.seen.append((dict(identity), thread_id))
            return "ok"

        self.c = TestClient(build_app(ask, "sekrit", owner_person_id=OWNER, settings=settings(**kw),
                                      guest_clock=lambda: self.now["t"]))

    def say(self, speaker, device="kitchen", after=0, **extra):
        self.now["t"] += after
        body = {"text": "hi", "thread_id": "voice:beta", "voice": True, "display_name": "Chris (Voice)", **extra}
        if device is not None:
            body["device_id"] = device
        if speaker is not None:
            body["speaker"] = speaker
        r = self.c.post("/ask", json=body, headers={"Authorization": "Bearer sekrit"})
        assert r.status_code == 200, r.text
        return self.seen[-1]


def household(turn):
    identity, thread = turn
    return (identity["user_id"] == HOUSEHOLD_VOICE_ID and identity["display_name"] == "Household (Voice)"
            and thread.startswith(f"person:{HOUSEHOLD_VOICE_ID}:") and not identity.get(VOICE_OWNER_ASSUMED_KEY))


def his(turn):
    return turn[1] == HIS and turn[0]["user_id"] == OWNER


HIM = {"id": "chris", "confidence": 0.8}
LEANS_NOBODY = {"id": "unknown", "confidence": 0.31, "scores": {"chris": 0.28, "robin": 0.31}}
LEANS_HIM = {"id": "unknown", "confidence": 0.31, "scores": {"chris": 0.31, "robin": 0.10}}
STRAY = {"id": "unknown", "confidence": 0.1}


# --- the door -----------------------------------------------------------------------------------------------------------

def test_an_unscored_voice_turn_is_the_households_not_his():
    turn = Door().say(None)
    assert household(turn)
    assert "speaker" not in turn[0]


def test_a_scored_clip_that_leans_nobody_is_the_households():
    for clip in (LEANS_NOBODY,
                 {"id": "unknown", "confidence": 0.31},                                   # no scores sent
                 {"id": "unknown", "confidence": 0.35, "scores": {"chris": 0.05, "robin": "x"}}):   # malformed
        turn = Door().say(clip)
        assert household(turn), clip
        assert turn[0]["speaker"]["household"] is True and turn[0]["speaker"]["demoted"] is False


def test_what_stays_his_stays_his():
    d = Door()
    assert his(d.say(HIM))                                         # a named match
    assert his(d.say(LEANS_HIM, device="office"))                  # unsure, but clearly him (11/30)
    d.say(HIM, device="hall")
    carried = d.say(STRAY, device="hall", after=20)                # D43, kept 21:03
    assert his(carried) and carried[0]["speaker"].get("carried") is True
    # his glasses, untagged: his by device (11/27), by default only as before
    lens = d.say(None, device=None, surface="lens")
    assert his(lens) and lens[0].get(VOICE_OWNER_ASSUMED_KEY) is True


def test_an_unsure_clip_moments_after_him_keeps_the_d43_carry():
    # Stand-in review 12/06: a clearer clip (the unsure band) must not lose the carry a fainter one keeps.
    d = Door()
    d.say(HIM, device="hall")
    carried = d.say(LEANS_NOBODY, device="hall", after=10)
    assert his(carried) and carried[0]["speaker"].get("carried") is True
    assert carried[0].get(VOICE_OWNER_ASSUMED_KEY) is True                # his by default only
    assert not carried[0]["speaker"].get("household")
    # another speaker, or long after, is still the household
    assert d.say(LEANS_NOBODY, device="porch", after=5)[1].startswith(f"person:{HOUSEHOLD_VOICE_ID}:")
    # a named voice is never carried onto him
    named = d.say({"id": "robin", "confidence": 0.2, "scores": {"chris": 0.1, "robin": 0.2}}, device="hall", after=5)
    assert not his(named)


def test_an_untagged_clip_moments_after_him_is_his_by_default():
    # Owner 12/06 10:32 ("2. mine"): a clip too short to score, right after him on the same speaker, is his.
    d = Door()
    d.say(HIM, device="hall")
    turn = d.say(None, device="hall", after=10)
    assert his(turn) and turn[0].get(VOICE_OWNER_ASSUMED_KEY) is True
    # another speaker is still the household, and so is the same speaker once the window has passed
    assert household(d.say(None, device="porch", after=1))
    assert household(d.say(None, device="hall", after=3600))
    # a carried untagged clip never renews the window (Codex 12/06): him at 0, carried at 40, past the window at 70
    d3 = Door(voice_owner_carry_s=60)
    d3.say(HIM, device="den")
    assert his(d3.say(None, device="den", after=40))
    assert household(d3.say(None, device="den", after=30))
    # an untagged clip never opens the window by itself
    d2 = Door()
    d2.say(None, device="hall")
    assert household(d2.say(None, device="hall", after=5))


def test_the_setting_that_sends_unknown_voices_to_him_is_still_honoured():
    assert his(Door(voice_unknown_speaker="owner").say(LEANS_NOBODY))


def test_a_household_turn_never_opens_his_carry_window():
    d = Door()
    d.say(LEANS_NOBODY)
    assert d.say(STRAY, after=5)[1].startswith("person:voice-guest:")   # not carried onto him


def test_other_people_are_unchanged():
    d = Door()
    assert d.say({"id": "robin", "confidence": 0.7})[1] == f"person:{ROBIN}"
    assert d.say(STRAY, device="porch")[1].startswith("person:voice-guest:")


def test_household_threads_are_per_device_and_never_a_guests():
    d = Door()
    a, b = d.say(None, device="kitchen")[1], d.say(None, device="kitchen", after=5)[1]
    c = d.say(None, device="office")[1]
    g = d.say(STRAY, device="kitchen")[1]
    assert a == b and a != c
    assert a.startswith(f"person:{HOUSEHOLD_VOICE_ID}:kitchen:") and g.startswith("person:voice-guest:kitchen:")


def test_a_non_voice_caller_is_byte_for_byte_unchanged():
    d = Door()
    d.c.post("/ask", json={"text": "hi", "thread_id": "glasses:abc", "display_name": "Chris"},
             headers={"Authorization": "Bearer sekrit"})
    identity, thread = d.seen[-1]
    assert identity["user_id"] == OWNER and thread == "glasses:abc"


# --- the tools: a closed list -------------------------------------------------------------------------------------------

def _armed():
    from aerys_v2.config import Settings
    return Settings(
        _env_file=None, anthropic_api_key="sk-test", owner_person_id=OWNER,
        ha_token="tok", ha_base_url="http://ha.test", ha_canary_entities="light.desk,switch.desk_fan",
        embeddings_api_key="emb-test", tavily_api_key="tav-test", firecrawl_api_key="fc-test",
        ha_calendar_entities="calendar.family", ha_calendar_write_entities="calendar.family",
        ha_dinner_calendar="calendar.dinner",
        ha_alarm_entity="alarm_control_panel.house", ha_sticky_note_entity="input_text.sticky",
        ha_todo_lists="groceries=todo.groceries", presence_geocoded_entity="sensor.phone_geocoded",
        presence_person_entity="person.chris",
    )


def test_the_household_tool_list_is_exactly_the_house_the_calendars_and_a_guests():
    from aerys_v2.factory import action_tools_for, household_tools_for

    s = _armed()
    full = {t.name for t in action_tools_for(s)}
    mine = {t.name for t in household_tools_for(s)}
    assert mine == {"home_control", "search_entities", "timer", "get_weather", "calendar_events", "dinners",
                    "analyze_image", "read_document", "youtube_summary", "search_web", "read_web_page", "no_action"}
    # what the main graph has and the household tier must not
    for his_only in ("control_alarm", "where_is_chris_nearby", "sticky_note", "manage_list", "calendar_edit"):
        assert his_only in full and his_only not in mine, his_only


def test_nothing_new_on_the_main_graph_reaches_the_household_unless_named():
    from aerys_v2 import factory

    s = _armed()
    names = {t.name for t in factory.household_tools_for(s)}
    assert names <= factory.HOUSEHOLD_TOOLS


def test_the_household_home_control_is_the_full_house_one_not_the_guests_lights_only_copy():
    from aerys_v2.factory import household_tools_for
    from aerys_v2.tools.home_control import GUEST_LIGHTS_NOT_HERE

    hc = next(t for t in household_tools_for(_armed()) if t.name == "home_control")
    # the guest's copy refuses any call that isn't a voice turn on a room satellite; the household's doesn't
    assert hc.invoke({"operation": "turn_on", "entity_id": "light.nowhere"}) != GUEST_LIGHTS_NOT_HERE


def test_no_house_armed_means_no_household_graph():
    from aerys_v2.config import Settings
    from aerys_v2.factory import household_tools_for

    assert household_tools_for(Settings(_env_file=None, anthropic_api_key="sk-test")) == []


def test_the_overlay_says_who_this_is_not_known_to_be():
    from aerys_v2.factory import household_overlay_for

    text = household_overlay_for(_armed())
    assert "could not be placed" in text and "home_control" in text
    for his_tool in ("add_to_cart_link", "search_memory", "search_history", "message_kael", "send_email"):
        assert his_tool not in text, his_tool


# --- ask() takes the household graph ------------------------------------------------------------------------------------

class StubActionGraph:
    def __init__(self, final):
        self.final, self.calls = final, []

    def invoke(self, inp, config):
        self.calls.append(inp["messages"][-1].content)
        return {"messages": [AIMessage(content=self.final)]}


def _graph():
    from aerys_v2.factory import build_graph
    return build_graph(GenericFakeChatModel(messages=iter([AIMessage(content="never")])), soul="s")


def _route(_t):
    return RouteDecision(route="action", ack="")


# The graph is chosen by the caller's id alone; the voice-only paths (ack, speaking, the parallel start) are out of
# this test's way when the turn isn't flagged as voice.
HOUSEHOLD = {"user_id": HOUSEHOLD_VOICE_ID, "display_name": "Household (Voice)"}


def test_a_household_turn_runs_on_the_household_graph_never_his():
    from aerys_v2.service import ask

    house, guest, hh = StubActionGraph("HIS"), StubActionGraph("GUEST"), StubActionGraph("HOUSEHOLD")
    out = ask(_graph(), "turn on the kitchen lights", identity=HOUSEHOLD, thread_id="t", router=_route,
              action_graph=house, guest_action_graph=guest, household_action_graph=hh,
              action_allowlist=frozenset({OWNER}))
    assert out == "HOUSEHOLD" and house.calls == [] and guest.calls == []


def test_without_a_household_graph_it_falls_to_the_guests():
    from aerys_v2.service import ask

    house, guest = StubActionGraph("HIS"), StubActionGraph("GUEST")
    out = ask(_graph(), "turn on the kitchen lights", identity=HOUSEHOLD, thread_id="t", router=_route,
              action_graph=house, guest_action_graph=guest, action_allowlist=frozenset({OWNER}))
    assert out == "GUEST" and house.calls == []


def test_the_owner_and_strangers_are_unchanged():
    from aerys_v2.service import ask

    house, guest, hh = StubActionGraph("HIS"), StubActionGraph("GUEST"), StubActionGraph("HOUSEHOLD")
    me = {"user_id": OWNER, "display_name": "Chris"}
    assert ask(_graph(), "turn on the light", identity=me, thread_id="t", router=_route, action_graph=house,
               guest_action_graph=guest, household_action_graph=hh, action_allowlist=frozenset({OWNER})) == "HIS"
    other = {"user_id": "stranger:1", "display_name": "x"}
    assert ask(_graph(), "turn on the light", identity=other, thread_id="t2", router=_route, action_graph=house,
               guest_action_graph=guest, household_action_graph=hh, action_allowlist=frozenset({OWNER})) == "GUEST"
    assert hh.calls == []


# --- the people block never queries for a pseudo caller -----------------------------------------------------------------

def test_the_people_block_is_empty_for_a_pseudo_caller():
    from aerys_v2.factory import _PSEUDO_VOICE_IDS, people_knowledge
    from aerys_v2.transports.http_api import GUEST_VOICE_ID

    assert {GUEST_VOICE_ID, HOUSEHOLD_VOICE_ID} == set(_PSEUDO_VOICE_IDS)

    class Ctx:
        @staticmethod
        def people(*_):
            raise AssertionError("a pseudo id must never reach the database")

    for who in (HOUSEHOLD_VOICE_ID, GUEST_VOICE_ID):
        assert people_knowledge(Ctx, {"user_id": who}, [], "is Jordan home?") == ""


# --- music: a voice nobody placed never plays from his library (Codex 12/05) --------------------------------------------

def _music(owner_lib_calls, sent=None, search=None):
    import json

    import httpx

    from aerys_v2.tools.music import build_music_tool

    # Music Assistant's search covers his library too (Codex 12/05 r2): a library hit, a hit marked as the library's
    # provider and one with no URI come back beside the public one.
    public = {"playlists": [{"name": "Private family favorites", "uri": "library://playlist/42"},
                            {"name": "Road trip (his)", "uri": "spotify--cWfubQyw://playlist/x", "provider": "library"},
                            {"name": "No address", "uri": None},
                            {"name": "Favorites Mix (public)", "uri": "spotify--cWfubQyw://playlist/pub"}],
              "tracks": [], "artists": [], "albums": []}

    def handler(request):
        path = request.url.path
        if sent is not None and request.content:
            sent.append((path, json.loads(request.content)))
        if path.endswith("get_library"):
            owner_lib_calls.append(json.loads(request.content).get("media_type"))
            return httpx.Response(200, json={"service_response": {"items": [
                {"name": "My Favorites", "uri": "spotify://playlist/his-private"}]}})
        if path.endswith("/search"):
            return httpx.Response(200, json={"service_response": search if search is not None else public})
        if path.endswith("/play_media") or "/media_player/" in path:
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"state": "idle", "attributes": {}})

    return build_music_tool(base_url="http://ha.test:8123", token="t", config_entry_id="entry-1",
                            players={"dev-kitchen": "media_player.kitchen"}, owner_person_id=OWNER,
                            client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_household_playback_never_reads_or_plays_his_library():
    for op in ("play", "play_next", "add_to_queue"):
        calls, sent = [], []
        out = _music(calls, sent).invoke({"operation": op, "query": "my favorites"}, config={"configurable": {
            "identity": {"user_id": HOUSEHOLD_VOICE_ID, "voice": True, "device_id": "dev-kitchen"},
            "thread_id": f"person:{HOUSEHOLD_VOICE_ID}:dev-kitchen:1"}})
        assert calls == [], op                                   # his library was never even listed
        for private in ("My Favorites", "his-private", "Private family favorites", "Road trip (his)", "No address"):
            assert private not in out, (op, private, out)
        played = [b for p, b in sent if p.endswith("/play_media")]
        assert played and all(b.get("media_id") == "spotify--cWfubQyw://playlist/pub" for b in played), (op, played)


HOUSE = {"configurable": {"identity": {"user_id": HOUSEHOLD_VOICE_ID, "voice": True, "device_id": "dev-kitchen"},
                          "thread_id": f"person:{HOUSEHOLD_VOICE_ID}:dev-kitchen:1"}}


def test_the_household_can_play_an_artist_he_follows_when_it_names_it_exactly():
    # Live 12/06: Music Assistant returns a saved artist ONLY as its library copy (the public one is folded into it).
    calls, sent = [], []
    search = {"artists": [{"name": "Lilith Max", "uri": "library://artist/7"}], "tracks": [], "albums": [],
              "playlists": []}
    out = _music(calls, sent, search).invoke({"operation": "play", "query": "lilith max"}, config=HOUSE)
    played = [b.get("media_id") for p, b in sent if p.endswith("/play_media")]
    assert played and played[0] == "library://artist/7", out
    assert calls == []                                           # still never listed his library


def test_the_household_plays_the_public_catalog_as_music_assistant_names_it():
    # Live 12/06: every public hit's scheme carries the provider instance ("spotify--<id>://"); round 4 caught the
    # allowlist refusing all of them.
    calls, sent = [], []
    search = {"tracks": [{"name": "One More Time", "uri": "spotify--cWfubQyw://track/abc", "artists": [{"name": "X"}]}],
              "artists": [], "albums": [], "playlists": []}
    _music(calls, sent, search).invoke({"operation": "play", "query": "one more time"}, config=HOUSE)
    played = [b.get("media_id") for p, b in sent if p.endswith("/play_media")]
    assert played and played[0] == "spotify--cWfubQyw://track/abc"


def test_a_saved_track_is_never_the_households_even_named_exactly():
    # Its line would name the artist he saved it by ("Hello by ..."), which the household never said.
    calls, sent = [], []
    search = {"tracks": [{"name": "Hello", "uri": "library://track/9", "artists": [{"name": "Obscure Band"}]}],
              "albums": [{"name": "Hello", "uri": "library://album/3"}], "artists": [], "playlists": []}
    out = _music(calls, sent, search).invoke({"operation": "play", "query": "hello"}, config=HOUSE)
    assert "Obscure Band" not in out and not [b for p, b in sent if p.endswith("/play_media")]


def test_the_household_never_sees_a_library_name_it_did_not_say():
    calls, sent = [], []
    search = {"artists": [{"name": "Lilith Maxwell", "uri": "library://artist/8"}],
              "tracks": [{"name": "Lilith Max", "uri": "filesystem://track/1"}],          # a local share is not public
              "playlists": [{"name": "Lilith Max", "uri": "library://playlist/9"}],        # never his playlists
              "albums": []}
    out = _music(calls, sent, search).invoke({"operation": "play", "query": "lilith max"}, config=HOUSE)
    assert "Lilith Maxwell" not in out and "library://" not in out and "filesystem" not in out
    assert not [b for p, b in sent if p.endswith("/play_media")]
    assert "couldn't find" in out


def test_he_still_plays_from_his_own_library():
    calls = []
    _music(calls).invoke({"operation": "play", "query": "my favorites"}, config={"configurable": {
        "identity": {"user_id": OWNER, "voice": True, "device_id": "dev-kitchen"}, "thread_id": HIS}})
    assert calls                                                 # the control: his own ask does read it


def test_the_owner_override_also_keeps_untagged_turns_his():
    # Codex 12/05: voice_unknown_speaker=owner sends unknown voices to him on purpose; an untagged turn too
    d = Door(voice_unknown_speaker="owner")
    turn = d.say(None)
    assert his(turn) and turn[0].get(VOICE_OWNER_ASSUMED_KEY) is True
    assert his(d.say(LEANS_NOBODY))


# --- stand-in review 12/06 ------------------------------------------------------------------------------------------

def test_every_tool_set_from_one_settings_shares_the_timer_strip_and_mirror():
    from types import SimpleNamespace

    from aerys_v2 import factory

    s1, s2 = SimpleNamespace(), SimpleNamespace()
    built = []
    make = lambda: built.append(object()) or built[-1]                       # noqa: E731
    a = factory._shared_timer_helper(s1, "strip", make)
    assert factory._shared_timer_helper(s1, "strip", make) is a              # his, the guest's, the household's: one
    assert factory._shared_timer_helper(s2, "strip", make) is not a          # another settings gets its own
    assert factory._shared_timer_helper(s1, "mirror", make) is not a


def test_household_chat_turns_carry_the_line_and_nobody_elses_do():
    from aerys_v2.factory import HOUSEHOLD_OVERLAY, household_chat_overlay

    conf = lambda uid: {"configurable": {"identity": {"user_id": uid}}}      # noqa: E731
    assert HOUSEHOLD_OVERLAY in household_chat_overlay(conf(HOUSEHOLD_VOICE_ID))
    for uid in (OWNER, ROBIN, "voice-guest", None):
        assert household_chat_overlay(conf(uid)) == ""
    assert household_chat_overlay(None) == ""


def test_no_portable_read_for_a_voice_nobody_placed():
    from aerys_v2.factory import portable_block

    asked = []
    fn = lambda person: asked.append(person) or "x"                          # noqa: E731
    for uid in (HOUSEHOLD_VOICE_ID, "voice-guest"):
        assert portable_block({"user_id": uid, "privacy_context": "private"}, fn) == ""
    assert asked == []


def test_his_vault_is_never_open_to_the_household_or_a_carried_clip():
    # The household tier meets D84's vault reach (merged 12/06): only his own voice, named or clearly leaning him.
    from aerys_v2.state import SPEAKER_LEANS_OWNER
    from aerys_v2.vault_reach import allowed

    voice = frozenset({"voice", "discord_dm"})
    hh = {"user_id": HOUSEHOLD_VOICE_ID, "voice": True, "speaker": {"id": "unknown", "confidence": 0.31, "household": True}}
    untagged_carried = {"user_id": OWNER, "voice": True, VOICE_OWNER_ASSUMED_KEY: True}
    unsure_carried = {"user_id": OWNER, "voice": True, VOICE_OWNER_ASSUMED_KEY: True,
                      "speaker": {"id": "unknown", "confidence": 0.31, "carried": True}}
    named = {"user_id": OWNER, "voice": True, "speaker": {"id": "chris", "confidence": 0.8}}
    leans = {"user_id": OWNER, "voice": True, VOICE_OWNER_ASSUMED_KEY: True,
             "speaker": {"id": "unknown", "confidence": 0.31, SPEAKER_LEANS_OWNER: True}}
    for who in (hh, untagged_carried, unsure_carried):
        assert not allowed(who, "", voice, OWNER), who
    assert allowed(named, "", voice, OWNER) and allowed(leans, "", voice, OWNER)       # the control: his voice opens it
