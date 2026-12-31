"""Offline tests for the music tool (07-01 Play Music reborn, 2026-07-18).

httpx MockTransport stands in for HA: a path-dispatching handler records every
service call and scripts Music Assistant search responses. What these prove:
origin-device targeting (the owner spec — play on the device that heard you),
named-target fuzzy resolution against the player-map allowlist with honest
refusals outside it, search-then-play with category preference and media_type
override, WRITE_OK_PREFIX on writes (the voice silent-success contract — never
talk over the song), reads unprefixed, and honest strings (never raises) on
every failure shape.
"""

import json

import httpx
import pytest

from aerys_v2.tools.home_control import WRITE_OK_PREFIX
from aerys_v2.tools.music import build_music_tool

OFFICE_DEV = "dev-office"
LIVING_DEV = "dev-living"
PLAYERS = {
    OFFICE_DEV: "media_player.office_satellite",
    LIVING_DEV: "media_player.living_room_speaker",
}

SEARCH_RESULTS = {
    "artists": [{"name": "Daft Punk", "uri": "spotify://artist/a1"}],
    "tracks": [
        {
            "name": "One More Time",
            "uri": "spotify://track/t1",
            "artists": [{"name": "Daft Punk"}],
        }
    ],
    "albums": [{"name": "Discovery", "uri": "spotify://album/al1"}],
    "playlists": [{"name": "Focus Beats", "uri": "spotify://playlist/p1"}],
}


class FakeHA:
    """Path-dispatching MockTransport handler that records calls."""

    def __init__(self, search_results=None, fail_play=False):
        self.calls: list[tuple[str, dict]] = []
        self.search_results = SEARCH_RESULTS if search_results is None else search_results
        self.fail_play = fail_play
        self.only = None                # the one speaker that plays, when a test has several
        self.state = "playing"          # what the speakers show; a pause or stop changes it, as the real one's does

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        self.calls.append((path, body))
        if path == "/api/services/music_assistant/search":
            return httpx.Response(200, json={"service_response": self.search_results})
        if path == "/api/services/music_assistant/play_media":
            if self.fail_play:
                return httpx.Response(500, text="boom")
            self.state, self.only = "playing", self.only and body.get("entity_id")
            return httpx.Response(200, json=[])
        if path == "/api/services/music_assistant/get_library":      # an empty library, not a broken one
            return httpx.Response(200, json={"service_response": {"items": []}})
        if path.startswith("/api/services/media_player/"):
            self.state = {"media_pause": "paused", "media_stop": "idle"}.get(path.rsplit("/", 1)[-1], self.state)
            return httpx.Response(200, json=[])
        if path.startswith("/api/states/"):
            return httpx.Response(
                200,
                json={
                    "entity_id": path.rsplit("/", 1)[-1],
                    "state": self.state if self.only in (None, path.rsplit("/", 1)[-1]) else "idle",
                    "attributes": {
                        "media_title": "One More Time",
                        "media_artist": "Daft Punk",
                        "volume_level": 0.35,
                    },
                },
            )
        return httpx.Response(404)


def make_tool(ha: FakeHA, *, default_player=None, players=PLAYERS, room_of=None):
    return build_music_tool(
        base_url="http://ha.test:8123",
        token="t",
        config_entry_id="entry-1",
        players=players,
        default_player=default_player,
        client=httpx.Client(transport=httpx.MockTransport(ha)),
        room_of=room_of,
    )


def cfg(device_id=None):
    identity = {"user_id": "person-1"}
    if device_id:
        identity["device_id"] = device_id
    return {"configurable": {"identity": identity}}


# ---- targeting -------------------------------------------------------------------

def test_play_targets_the_device_that_heard_the_request():
    ha = FakeHA()
    tool = make_tool(ha)
    out = tool.invoke({"operation": "play", "query": "one more time"}, config=cfg(OFFICE_DEV))
    assert out.startswith(WRITE_OK_PREFIX)
    assert "One More Time by Daft Punk" in out
    assert "office satellite" in out
    play = next(b for p, b in ha.calls if p.endswith("/play_media"))
    assert play["entity_id"] == "media_player.office_satellite"


def test_named_target_overrides_origin_device():
    ha = FakeHA()
    tool = make_tool(ha)
    out = tool.invoke(
        {"operation": "play", "query": "daft punk", "target": "living room"},
        config=cfg(OFFICE_DEV),
    )
    assert out.startswith(WRITE_OK_PREFIX)
    play = next(b for p, b in ha.calls if p.endswith("/play_media"))
    assert play["entity_id"] == "media_player.living_room_speaker"


def test_unknown_target_refuses_and_lists_speakers():
    ha = FakeHA()
    tool = make_tool(ha)
    out = tool.invoke(
        {"operation": "play", "query": "x", "target": "bathroom"}, config=cfg(OFFICE_DEV)
    )
    assert "don't have a speaker called 'bathroom'" in out
    assert "office satellite" in out and "living room speaker" in out
    assert ha.calls == []  # nothing was played


def test_no_device_no_default_asks_for_a_speaker():
    ha = FakeHA()
    tool = make_tool(ha)
    out = tool.invoke({"operation": "play", "query": "x"}, config=cfg())
    assert "no default speaker" in out
    assert ha.calls == []


def test_no_device_falls_back_to_default_player():
    ha = FakeHA()
    tool = make_tool(ha, default_player="media_player.office_satellite")
    out = tool.invoke({"operation": "play", "query": "one more time"}, config=cfg())
    assert out.startswith(WRITE_OK_PREFIX)
    play = next(b for p, b in ha.calls if p.endswith("/play_media"))
    assert play["entity_id"] == "media_player.office_satellite"


# ---- speakers by their rooms (#353) -----------------------------------------------------------------------------

KITCHEN_DEV = "dev-kitchen"
BY_ROOM = {OFFICE_DEV: "media_player.office_satellite",
           KITCHEN_DEV: "media_player.home_assistant_voice_0925b6_media_player_2"}
ROOMS = {OFFICE_DEV: "office", KITCHEN_DEV: "kitchen"}


@pytest.mark.parametrize("target", ["kitchen", "the kitchen", "in the kitchen", "Kitchen speaker"])
def test_a_room_finds_its_speaker_whatever_its_entity_is_called(target):
    ha = FakeHA()
    out = make_tool(ha, players=BY_ROOM, room_of=ROOMS.get).invoke(
        {"operation": "play", "query": "one more time", "target": target}, config=cfg(OFFICE_DEV))
    assert out.startswith(WRITE_OK_PREFIX) and "on kitchen speaker" in out and "0925b6" not in out
    assert next(b for p, b in ha.calls if p.endswith("/play_media"))["entity_id"] == BY_ROOM[KITCHEN_DEV]


def test_an_unknown_room_lists_the_rooms_there_are():
    ha = FakeHA()
    tool = make_tool(ha, players=BY_ROOM, room_of=ROOMS.get)
    for target in ("bathroom", "the speaker"):
        out = tool.invoke({"operation": "play", "query": "x", "target": target}, config=cfg(OFFICE_DEV))
        assert f"don't have a speaker called '{target}'" in out and "kitchen speaker, office speaker" in out
    assert ha.calls == []


def test_a_room_that_cannot_be_read_costs_only_the_name():
    ha = FakeHA()
    out = make_tool(ha, players=BY_ROOM, room_of=lambda d: None).invoke(
        {"operation": "play", "query": "one more time", "target": "office"}, config=cfg(KITCHEN_DEV))
    assert out.startswith(WRITE_OK_PREFIX) and "office satellite" in out


SCREEN_DEV = "dev-screen"
TWO = {**BY_ROOM, SCREEN_DEV: "media_player.aerys_kitchen"}          # 12/31: the kitchen got a screen beside its speaker


@pytest.mark.parametrize("target", ["kitchen", "the kitchen", "in the kitchen", "kitchen speaker"])
@pytest.mark.parametrize("said_from, playing, goes_to", [
    (OFFICE_DEV, None, KITCHEN_DEV), (SCREEN_DEV, None, SCREEN_DEV), (KITCHEN_DEV, None, KITCHEN_DEV), (OFFICE_DEV, "media_player.aerys_kitchen", SCREEN_DEV)])
def test_a_room_with_two_speakers_never_makes_him_choose(target, said_from, playing, goes_to):
    ha = FakeHA()
    tool = make_tool(ha, players=TWO, room_of=(ROOMS | {SCREEN_DEV: "kitchen"}).get)
    ha.only = playing or "none of them"
    out = tool.invoke({"operation": "now_playing" if playing else "play", "query": "one more time", "target": target}, config=cfg(said_from))
    assert "more than one" not in out and "0925b6" not in out, out
    if not playing:
        assert next(b for p, b in ha.calls if p.endswith("/play_media"))["entity_id"] == TWO[goes_to]
    else:
        assert "aerys kitchen" in out


def test_his_never_on_her_own_list_holds_under_the_room_name_too():
    from aerys_v2 import wakeups as wk

    ha = FakeHA()
    tool = make_tool(ha, players=BY_ROOM, room_of=ROOMS.get)
    alone = {"configurable": {"identity": {"user_id": "person-1", "platform": "wake", "unattended": True}}}
    try:
        for word in ("kitchen", "0925b6"):
            wk.set_autonomy_blocked(word)
            assert tool.invoke({"operation": "volume", "target": "kitchen", "query": "20"}, config=alone) == wk.NOT_ON_ITS_OWN
    finally:
        wk.set_autonomy_blocked("")


# ---- play resolution -------------------------------------------------------------

def test_play_prefers_tracks_and_reports_resolved_name():
    ha = FakeHA()
    tool = make_tool(ha)
    tool.invoke({"operation": "play", "query": "one more time"}, config=cfg(OFFICE_DEV))
    plays = [b for p, b in ha.calls if p.endswith("/play_media")]
    # the song alone first (11/14: shuffle can't bury it), then its radio after it, so a single-track
    # ask keeps the music going (owner call, 2026-07-18)
    assert plays[0] == {"entity_id": "media_player.office_satellite", "media_id": "spotify://track/t1",
                        "media_type": "track", "enqueue": "replace"}
    assert plays[1] == {**plays[0], "enqueue": "add", "radio_mode": True}


def test_playlist_play_keeps_natural_scope_no_radio_mode():
    ha = FakeHA()
    tool = make_tool(ha)
    tool.invoke(
        {"operation": "play", "query": "focus", "media_type": "playlist"},
        config=cfg(OFFICE_DEV),
    )
    play = next(b for p, b in ha.calls if p.endswith("/play_media"))
    assert "radio_mode" not in play


def test_media_type_override_picks_that_category():
    ha = FakeHA()
    tool = make_tool(ha)
    out = tool.invoke(
        {"operation": "play", "query": "focus", "media_type": "playlist"},
        config=cfg(OFFICE_DEV),
    )
    assert "Focus Beats" in out
    play = next(b for p, b in ha.calls if p.endswith("/play_media"))
    assert play["media_id"] == "spotify://playlist/p1"
    assert play["media_type"] == "playlist"


def test_no_results_is_honest():
    ha = FakeHA(search_results={})
    tool = make_tool(ha)
    out = tool.invoke(
        {"operation": "play", "query": "gibberishband"}, config=cfg(OFFICE_DEV)
    )
    assert "couldn't find anything" in out


def test_failed_play_media_is_honest_never_raises():
    ha = FakeHA(fail_play=True)
    tool = make_tool(ha)
    out = tool.invoke({"operation": "play", "query": "one more time"}, config=cfg(OFFICE_DEV))
    assert "FAILED" in out and "One More Time" in out


def test_empty_query_asks_what_to_play():
    ha = FakeHA()
    tool = make_tool(ha)
    out = tool.invoke({"operation": "play"}, config=cfg(OFFICE_DEV))
    assert "what to play" in out.lower()


# ---- transport + volume + read ---------------------------------------------------

def test_pause_hits_media_player_service_with_ok_prefix():
    ha = FakeHA()
    tool = make_tool(ha)
    out = tool.invoke({"operation": "pause"}, config=cfg(OFFICE_DEV))
    assert out.startswith(WRITE_OK_PREFIX)
    assert ha.calls[0][0] == "/api/services/media_player/media_pause"
    assert ha.calls[0][1]["entity_id"] == "media_player.office_satellite"


def test_next_and_resume_map_to_the_right_services():
    ha = FakeHA()
    tool = make_tool(ha)
    tool.invoke({"operation": "next"}, config=cfg(OFFICE_DEV))
    tool.invoke({"operation": "resume"}, config=cfg(OFFICE_DEV))
    assert ha.calls[0][0].endswith("/media_next_track")
    assert ha.calls[1][0].endswith("/media_play")


def test_volume_clamps_and_converts_to_level():
    ha = FakeHA()
    tool = make_tool(ha)
    out = tool.invoke({"operation": "volume", "query": "150"}, config=cfg(OFFICE_DEV))
    assert out.startswith(WRITE_OK_PREFIX) and "100%" in out
    assert ha.calls[0][1] == {
        "entity_id": "media_player.office_satellite",
        "volume_level": 1.0,
    }


def test_volume_garbage_is_honest():
    ha = FakeHA()
    tool = make_tool(ha)
    out = tool.invoke({"operation": "volume", "query": "loud"}, config=cfg(OFFICE_DEV))
    assert "0-100" in out
    assert ha.calls == []


def test_now_playing_reads_without_ok_prefix():
    ha = FakeHA()
    tool = make_tool(ha)
    out = tool.invoke({"operation": "now_playing"}, config=cfg(OFFICE_DEV))
    assert not out.startswith(WRITE_OK_PREFIX)
    assert "One More Time" in out and "Daft Punk" in out and "35%" in out


def test_unknown_operation_lists_valid_ones():
    ha = FakeHA()
    tool = make_tool(ha)
    out = tool.invoke({"operation": "unknown_example"}, config=cfg(OFFICE_DEV))
    assert "Unknown operation" in out and "now_playing" in out


def test_ha_unreachable_is_honest_never_raises():
    def down(_request):
        raise httpx.ConnectError("refused")

    tool = build_music_tool(
        base_url="http://ha.test:8123",
        token="t",
        config_entry_id="entry-1",
        players=PLAYERS,
        client=httpx.Client(transport=httpx.MockTransport(down)),
    )
    out = tool.invoke({"operation": "play", "query": "x"}, config=cfg(OFFICE_DEV))
    assert "FAILED — Home Assistant said: refused" in out      # the words turns.py records as a failure (12/24)


# ---- 2026-09-19: the owner named an ARTIST; radio mode had nothing to give ------

def make_tool_with(handler):
    return build_music_tool(
        base_url="http://ha.test:8123", token="t", config_entry_id="ce1", players=PLAYERS,
        default_player="media_player.office_satellite",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_a_query_that_names_the_artist_plays_the_artist_not_the_first_track():
    ha = FakeHA()
    out = make_tool_with(ha).invoke({"operation": "play", "query": "Daft Punk", "device_id": OFFICE_DEV})
    plays = [b for p, b in ha.calls if p.endswith("/play_media")]
    assert plays == [{"entity_id": "media_player.office_satellite", "media_id": "spotify://artist/a1", "media_type": "artist"}]
    assert out.startswith(WRITE_OK_PREFIX) and "Daft Punk" in out


def test_failed_radio_mode_retries_the_plain_track_then_the_next_candidate():
    class RadioDead(FakeHA):
        def __call__(self, request):
            path = request.url.path
            body = json.loads(request.content) if request.content else {}
            if path.endswith("/play_media") and body.get("radio_mode"):
                self.calls.append((path, body))
                return httpx.Response(500, text="MediaNotFoundError: There is nothing to play here.")
            return super().__call__(request)
    ha = RadioDead()
    out = make_tool_with(ha).invoke({"operation": "play", "query": "one more time", "device_id": OFFICE_DEV})
    plays = [b for p, b in ha.calls if p.endswith("/play_media")]
    assert plays[0] == {"entity_id": "media_player.office_satellite", "media_id": "spotify://track/t1",
                        "media_type": "track", "enqueue": "replace"}
    assert plays[1].get("radio_mode") is True and len(plays) == 2      # radio failed: the song still plays
    assert out.startswith(WRITE_OK_PREFIX) and "just the song" in out


def test_every_candidate_failing_is_one_honest_line_with_what_was_tried():
    ha = FakeHA(fail_play=True)
    out = make_tool_with(ha).invoke({"operation": "play", "query": "one more time", "device_id": OFFICE_DEV})
    assert out.startswith("Starting music on") and "FAILED" in out and "Tried:" in out
    assert "One More Time" in out and "Daft Punk" in out


def test_d54_a_run_he_isnt_in_never_changes_a_speaker_on_his_blocklist():
    # Codex 11/15: the blocklist was checked on the raw target only, so music was never checked at
    # all. Now it's checked on the speaker the target RESOLVED to, named or picked as the one playing.
    from aerys_v2 import wakeups as wk

    ha = FakeHA()
    tool = make_tool(ha)
    wake = {"configurable": {"identity": {"user_id": "person-1", "platform": "wake", "unattended": True}}}
    try:
        wk.set_autonomy_blocked("office satellite")
        assert tool.invoke({"operation": "pause", "target": "office"}, config=wake) == wk.NOT_ON_ITS_OWN
        assert tool.invoke({"operation": "volume", "target": "office satellite", "query": "20"},
                           config=wake) == wk.NOT_ON_ITS_OWN
        assert not any(p.startswith("/api/services/media_player/") and "office" in str(b.get("entity_id"))
                       for p, b in ha.calls)
        assert tool.invoke({"operation": "now_playing", "target": "office"}, config=wake).find("One More Time") >= 0
        assert tool.invoke({"operation": "pause", "target": "office"}, config=cfg()).startswith(WRITE_OK_PREFIX)
    finally:
        wk.set_autonomy_blocked("")
