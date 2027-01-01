"""Someone else at home plays from their own Spotify (config.music_accounts). Offline; every name is made up.

The fake answers as the real thing did when its shapes were captured (12/24, Music Assistant 2.11.1 through Home
Assistant 2026.12.2): library items carry library:// addresses and nothing that says whose they are, catalogue hits carry
the account ("spotify--<id>://"), each user sees the sources shared with them, and an unknown username is a 400. So a call
that forgets whom it is for gets the other person's music back, and the test fails. An address the asker's account can't
open is refused here; the real one is worse, it plays the first thing it finds for the address read as a name.
"""
import json
import logging
from pathlib import Path

import httpx
import pytest

from aerys_v2 import dj
from aerys_v2.config import Settings, music_account_map
from aerys_v2.dj import DJWatcher, MemoryDJStore, resume_listener, set_listener
from aerys_v2.state import HOUSEHOLD_VOICE_ID
from aerys_v2.tools.music import build_music_tool

HIM, SAM = "person-owner", "person-sam"
HIS_ID, SAMS_ID = "spotify--HisAcct1", "spotify--SamAcct2"
ACCOUNTS = {SAM: ("sam", SAMS_ID)}
KITCHEN, OFFICE = "media_player.kitchen", "media_player.office"


def playlist(n, name):
    return {"media_type": "playlist", "uri": f"library://playlist/{n}", "name": name, "version": "", "image": None,
            "favorite": None, "explicit": None}


def track(uri, name, artist):
    return {"media_type": "track", "uri": uri, "name": name, "version": "", "image": None, "favorite": True,
            "explicit": False, "artists": [{"media_type": "artist", "uri": "library://artist/1" + uri[-1], "name": artist,
                                            "version": "", "image": None}]}


BUILTIN = [playlist(1, "All favorited tracks")]            # Music Assistant's own: everyone sees it
LIB = {"": {"playlist": BUILTIN + [playlist(2, "Liked Songs Owner"), playlist(3, "Sunday Cooking")],
            "track": [track("library://track/21", "Paper Lantern", "The Placeholders")], "artist": []},
       "sam": {"playlist": BUILTIN + [playlist(7, "Liked Songs Sam"), playlist(8, "Sunday Cooking")],
               "track": [track("library://track/71", "Glass Harbor", "Example Choir")], "artist": []}}


class House:
    """Home Assistant with Music Assistant behind it."""

    def __init__(self):
        self.calls, self.library = [], {u: dict(v) for u, v in LIB.items()}
        self.library_down, self.signed_out, self.play_fails = set(), set(), False      # down: (user, kind of thing)
        self.stays, self.slow, self.catalogue = None, False, {}     # stays: what a speaker shows whatever is sent
        self.search_as = {"": HIS_ID, "sam": SAMS_ID}
        self.state = {KITCHEN: {"state": "idle", "attributes": {}}, OFFICE: {"state": "idle", "attributes": {}}}

    def __call__(self, request):
        path, body = request.url.path, json.loads(request.content) if request.content else {}
        if path.startswith("/api/states/"):
            return httpx.Response(200, json=self.state[path.rsplit("/", 1)[-1]])
        act = path.rsplit("/", 1)[-1]
        self.calls.append((act, body))
        user = body.get("username", "")
        if user not in self.library:
            return httpx.Response(400, json={"message": f"The username {user} does not exist on the Music Assistant server"})
        if act == "get_library":
            if (user, body["media_type"]) in self.library_down:
                return httpx.Response(500, text="Error during service call")
            items = self.library[user][body["media_type"]]
            return httpx.Response(200, json={"service_response": {"items": items, "limit": 100, "offset": 0}})
        if act == "search":
            song = self.catalogue.get(body["name"].lower(), ("t1", body["name"], "Catalogue Band"))
            hits = [] if user in self.signed_out else [track(f"{self.search_as[user]}://track/{song[0]}", *song[1:])]
            return httpx.Response(200, json={"service_response": {"artists": [], "albums": [], "tracks": hits,
                                                                  "playlists": [], "radio": []}})
        if act == "play_media":
            if self.play_fails or not self.opens(user, body["media_id"]):
                return httpx.Response(500, text="Error during service call")
            if self.stays:
                self.state[body["entity_id"]] = self.stays
            elif user not in self.signed_out and not body.get("enqueue") == "add":
                self.state[body["entity_id"]] = {"state": "playing", "attributes": {"media_content_id": body["media_id"]}}
            if self.slow:
                raise httpx.ReadTimeout("no answer", request=request)
            return httpx.Response(200, json=[])
        if act == "media_play":
            self.state[body["entity_id"]] = {"state": "playing", "attributes": {}}
        return httpx.Response(200, json=[])

    def opens(self, user, uri):
        """May this user's sources open the address? (Music Assistant 2.11.1, _handle_verify_item_uri)"""
        scheme = uri.split("://")[0]
        if scheme == "library":
            return any(uri == i["uri"] for kind in self.library[user].values() for i in kind)
        return scheme in ("spotify", self.search_as[user])

    def of(self, act):
        return [b for a, b in self.calls if a == act]


class NeverMA:
    """Music Assistant's own connection signs in as him: nothing Sam asks may reach it."""

    def call(self, name, **_):
        raise AssertionError(f"{name} went out over his connection")


def tool(house, accounts=ACCOUNTS, **kw):
    return build_music_tool(base_url="http://ha.test", token="t", config_entry_id="entry", owner_person_id=HIM,
                            players={"dev-kitchen": KITCHEN, "dev-office": OFFICE}, accounts=accounts,
                            client=httpx.Client(transport=httpx.MockTransport(house)), sleep=lambda s: None, **kw)


def says(person, device="dev-kitchen", sure=True, **ident):
    name = {HIM: "owner", SAM: "sam"}.get(person, "unknown")
    speaker = {"id": name, "confidence": 0.8, **({} if sure else {"unsure": True})}
    return {"configurable": {"thread_id": f"person:{person}", "identity": {
        "user_id": person, "voice": True, "privacy_context": "private", "device_id": device, "speaker": speaker, **ident}}}


def ask(t, person, operation="play", query="", **kw):
    config = kw.pop("config", None) or says(person)
    return t.invoke({"operation": operation, "query": query, **kw}, config=config)


# --- whose music plays ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("first", [HIM, SAM])
def test_the_same_words_play_each_persons_own_playlist_whoever_asked_first(first):
    # Both have a "Sunday Cooking". One cache for both would hand the second one the first one's.
    house = House()
    t = tool(house)
    want = {HIM: ("library://playlist/3", KITCHEN), SAM: ("library://playlist/8", OFFICE)}
    for person in (first, SAM if first == HIM else HIM):
        out = ask(t, person, query="sunday cooking",
                  config=says(person, "dev-kitchen" if person == HIM else "dev-office"))
        assert out.startswith("Done: playing Sunday Cooking"), out
        body = house.of("play_media")[-1]
        assert (body["media_id"], body["entity_id"]) == want[person]
        assert body.get("username") == (None if person == HIM else "sam")
    assert house.state[KITCHEN]["state"] == house.state[OFFICE]["state"] == "playing"      # neither stopped the other


def test_my_liked_songs_and_a_saved_song_are_sams():
    house = House()
    t = tool(house)
    ask(t, SAM, query="my liked songs")
    ask(t, SAM, query="glass harbor")
    first, song, radio = house.of("play_media")
    assert first["media_id"] == "library://playlist/7" and song["media_id"] == "library://track/71"
    assert radio["radio_mode"] is True
    assert [b.get("username") for b in (first, song, radio)] == ["sam"] * 3


def test_a_catalogue_ask_is_searched_and_played_on_sams_account():
    for op in ("play", "play_next", "add_to_queue"):
        house = House()
        out = ask(tool(house), SAM, op, "a brand new song")
        assert out.startswith("Done:"), out
        assert [b.get("username") for b in house.of("search")] == ["sam"]
        assert {(b["media_id"], b.get("username")) for b in house.of("play_media")} == {(f"{SAMS_ID}://track/t1", "sam")}


def test_more_like_this_carries_on_from_sams_account():
    house = House()
    store = MemoryDJStore()
    on_air(house, f"{SAMS_ID}://track/t1")
    assert ask(tool(house, dj_store=store), SAM, "more_like_this").startswith("Done:")
    assert house.of("play_media") == [{"entity_id": KITCHEN, "media_id": f"{SAMS_ID}://track/t1", "media_type": "track",
                                       "radio_mode": True, "username": "sam"}]
    assert marked(store) == SAM


def on_air(house, uri, title="Northern Lights", artist="Example Choir, The Placeholders"):
    house.state[KITCHEN] = {"state": "playing", "attributes": {
        "media_content_id": uri, "media_title": title, "media_artist": artist}}


def marked(store, player=KITCHEN):
    mark = store.get("listener:" + player) or {}
    return "" if mark.get("quiet") else mark.get("who") or ""


@pytest.mark.parametrize("person,on,sent", [
    (SAM, f"{HIS_ID}://track/abc", f"{SAMS_ID}://track/abc"),          # the same song, through the asker's account
    (HIM, f"{SAMS_ID}://track/abc", "spotify://track/abc"),
    (SAM, "library://track/71", "library://track/71"),                 # already the asker's
    (HIM, "library://track/21", "library://track/21"),
    (HIM, "library://track/99", "library://track/99"),                 # in nobody's list: as it always was
    (HIM, f"{HIS_ID}://track/abc", f"{HIS_ID}://track/abc"),
    (SAM, "library://track/21", f"{SAMS_ID}://track/n1"),              # from the other's library: found by name
    (HIM, "library://track/71", f"{HIS_ID}://track/n1"),
    (SAM, "spotify_connect://whatever", f"{SAMS_ID}://track/n1"),
])
def test_more_like_this_on_the_other_persons_song_is_opened_by_the_asker(person, on, sent):
    house = House()
    house.library[""]["track"] = LIB[""]["track"] + ([track(on, "Older Song", "X")] if on.endswith("/99") else [])
    house.catalogue["northern lights example choir the placeholders"] = ("n1", "Northern Lights", "Example Choir")
    on_air(house, on)
    out = ask(tool(house), person, "more_like_this")
    assert out.startswith("Done:"), out
    assert [b["media_id"] for b in house.of("play_media")] == [sent]


@pytest.mark.parametrize("person,on", [(SAM, "library://track/21"), (HIM, "library://track/71")])
def test_more_like_this_that_cant_be_found_for_the_asker_says_so(person, on):
    house = House()                                    # a search by name finds some other song
    house.catalogue["northern lights example choir the placeholders"] = ("n2", "Northern Lights", "Someone Unrelated")
    on_air(house, on)
    out = ask(tool(house), person, "more_like_this")
    assert out.startswith("Not done:") and "someone else's library" in out and house.of("play_media") == []


# --- his library is never played by itself in place of Sam's -----------------------------------------------------------

def nothing_played_and_his_offered(house, out):
    from aerys_v2.service import _one_loop_done_kinds

    assert house.of("play_media") == [], out
    assert out.startswith("Not done: your own Spotify") and 'library="house"' in out and "Nothing was played" in out
    assert not _one_loop_done_kinds("music", {"operation": "play"}, out)          # backs no "it's playing"
    for private in ("Paper Lantern", "Liked Songs Owner"):
        assert private not in out


def test_no_such_user_yet():
    house = House()
    del house.library["sam"]
    nothing_played_and_his_offered(house, ask(tool(house), SAM, query="sunday cooking"))


def test_only_the_username_message_means_not_set_up():
    house = House()
    del house.library["sam"]
    assert "isn't set up" in ask(tool(house), SAM, query="sunday cooking")
    other = lambda r: httpx.Response(400, json={"message": "Invalid config entry"})          # noqa: E731
    out = ask(tool(other), SAM, query="sunday cooking")
    assert "isn't set up" not in out and "couldn't be read" in out


@pytest.mark.parametrize("kind", ["playlist", "track", "artist"])
def test_sams_library_down_never_becomes_a_public_search(kind):
    from aerys_v2.turns import classify_tool_result

    house = House()
    house.library_down.add(("sam", kind))
    out = ask(tool(house), SAM, query="glass jar")
    nothing_played_and_his_offered(house, out)
    assert house.of("search") == [] and classify_tool_result(out, "success") == "music_failed"


def test_his_library_down_is_not_sams_trouble():
    from aerys_v2.turns import classify_tool_result

    house = House()
    house.library_down.add(("", "playlist"))
    out = ask(tool(house), SAM, query="sunday cooking")            # never compared: nobody knows whose this is
    assert out.startswith("Not done: Chris's library couldn't be read") and house.of("play_media") == []
    assert "library=" not in out and classify_tool_result(out, "success") == "music_failed"
    house.library_down.clear()
    t = tool(house)
    assert ask(t, SAM, query="sunday cooking").startswith("Done:")
    house.library_down.add(("", "playlist"))
    expire(t)
    assert ask(t, SAM, query="sunday cooking").startswith("Done:")          # the last comparison stands
    assert house.of("play_media")[-1]["username"] == "sam"


def expire(t):
    """Five minutes later, for a tool's lists."""
    fn = t.func
    while "library_cache" not in (cells := dict(zip(fn.__code__.co_freevars, fn.__closure__))):
        fn = cells["_read_again"].cell_contents if "_read_again" in cells else cells["music"].cell_contents.func
    cells["library_cache"].cell_contents.clear()


def test_signed_up_but_spotify_not_connected_and_it_works_once_it_is():
    house = House()
    house.library["sam"] = {"playlist": BUILTIN, "track": [], "artist": []}
    t = tool(house)
    nothing_played_and_his_offered(house, ask(t, SAM, query="sunday cooking"))
    house.library["sam"] = LIB["sam"]                       # connected a minute later: no five-minute wait
    assert ask(t, SAM, query="sunday cooking").startswith("Done:")


def not_apart(*pairs):
    """A house where a source is open to someone it isn't for: the first of a pair also sees all of the second's."""
    house = House()
    for seer, seen in pairs:
        house.library[seer] = {k: v + [i for i in LIB[seen][k] if i not in v] for k, v in LIB[seer].items()}
    return house


OPEN = {"his": [("sam", "")], "sams": [("", "sam")], "both": [("sam", ""), ("", "sam")]}


@pytest.mark.parametrize("which", OPEN)
def test_two_libraries_that_are_not_kept_apart_are_never_used(which, caplog):
    house = not_apart(*OPEN[which])
    t = tool(house)
    with caplog.at_level(logging.WARNING, logger="aerys_v2.tools.music"):
        for _ in range(3):
            out = ask(t, SAM, query="sunday cooking")
            nothing_played_and_his_offered(house, out)
            assert "isn't kept apart" in out
    assert caplog.text.count("NOT KEPT APART") == 1
    for op in ("my_playlists", "my_taste"):
        out = ask(t, SAM, op)
        assert out.startswith("Not done:") and "Cooking" not in out and "Placeholders" not in out
    house.library = {u: dict(v) for u, v in LIB.items()}                    # put right: the next ask works
    assert ask(t, SAM, query="sunday cooking").startswith("Done:")


def test_a_partly_synced_leak_is_still_a_leak():
    house = House()
    house.library["sam"]["playlist"] = LIB["sam"]["playlist"] + [playlist(2, "Liked Songs Owner")]     # not all of his
    nothing_played_and_his_offered(house, ask(tool(house), SAM, query="my liked songs"))


@pytest.mark.parametrize("which", ["his", "sams"])
@pytest.mark.parametrize("query,uri", [("my liked songs", "library://playlist/2"), ("sunday cooking", "library://playlist/3"),
                                       ("all favorited tracks", "library://playlist/1")])
def test_his_requests_work_as_today_while_the_accounts_are_not_apart(which, query, uri):
    house = not_apart(*OPEN[which])
    t = tool(house)
    ask(t, SAM, query=query)
    assert ask(t, HIM, query=query).startswith("Done:")
    assert [(b["media_id"], b.get("username")) for b in house.of("play_media")] == [(uri, None)]


def test_a_hit_from_another_account_is_not_sams():
    house = House()
    house.search_as["sam"] = HIS_ID
    nothing_played_and_his_offered(house, ask(tool(house), SAM, query="a brand new song"))


def test_signed_out_is_said_in_plain_words():
    from aerys_v2.turns import classify_tool_result

    house = House()
    house.signed_out.add("sam")
    t = tool(house)
    out = ask(t, SAM, query="a brand new song")
    nothing_played_and_his_offered(house, out)
    assert "your own Spotify isn't answering" in out and classify_tool_result(out, "success") == "music_failed"
    # Their saved song is still listed, the play is taken, and the speaker stays quiet.
    out = ask(t, SAM, query="glass harbor")
    assert out.startswith("Sent, not confirmed:") and "signing in again" in out and 'library="house"' in out
    assert all(b["username"] == "sam" for b in house.of("play_media"))
    house.play_fails = True
    out = ask(t, SAM, query="glass harbor")
    assert "FAILED" in out and "signing in again" in out


@pytest.mark.parametrize("shows,looks", [("off", 0), ("unavailable", 0), ("idle", 1)])
def test_a_speaker_that_is_off_explains_the_silence_by_itself(shows, looks):
    house = House()
    house.stays = {"state": shows, "attributes": {}}
    out = ask(tool(house), SAM, query="sunday cooking")
    assert out.startswith("Sent, not confirmed:") and "signing in again" not in out         # signed in, and says nothing else
    assert len(house.of("search")) == looks


def test_the_extra_look_is_a_short_one():
    waits = []

    class Client(httpx.Client):
        def post(self, url, **kw):
            if "love songs" in str((kw.get("json") or {}).get("name")):
                waits.append(kw.get("timeout"))
            return super().post(url, **kw)

    house = House()
    house.stays = {"state": "idle", "attributes": {}}
    build_music_tool(base_url="http://ha.test", token="t", config_entry_id="entry", owner_person_id=HIM, accounts=ACCOUNTS,
                     players={"dev-kitchen": KITCHEN}, client=Client(transport=httpx.MockTransport(house)),
                     sleep=lambda s: None).invoke({"operation": "play", "query": "sunday cooking"}, config=says(SAM))
    assert waits and max(waits) <= 2.0


def test_a_refused_play_offers_his_library_and_a_yes_plays_it_as_today():
    house = House()
    house.play_fails = True
    t = tool(house)
    out = ask(t, SAM, query="sunday cooking")
    assert "FAILED" in out and 'library="house"' in out and "signing in again" not in out
    assert all(b["username"] == "sam" for b in house.of("play_media"))
    house.play_fails, house.calls = False, []
    out = ask(t, SAM, query="sunday cooking", library="house")
    assert out.startswith("Playing from Chris's library: Done: playing Sunday Cooking")
    today = House()
    ask(tool(today, accounts=None), SAM, query="sunday cooking")
    assert house.of("play_media") == today.of("play_media") == [
        {"entity_id": KITCHEN, "media_id": "library://playlist/3", "media_type": "playlist"}]


def test_what_plays_from_his_library_for_sam_always_says_so():
    from langchain_core.messages import ToolMessage

    from aerys_v2.service import _music_writes_only, _one_loop_done_kinds

    def says_so(house, op="play", query="sunday cooking", person=SAM):
        return ask(tool(house), person, op, query, library="house")

    for op, lead in (("play", "Playing"), ("add_to_queue", "Queued"), ("play_next", "Queued"), ("more_like_this", "Playing")):
        house = House()
        on_air(house, "library://track/21")
        out = says_so(house, op)
        assert out.startswith(f"{lead} from Chris's library: Done:"), out
        assert _one_loop_done_kinds("music", {"operation": op}, out) == {"device"}              # it did play
        # A plain "Done:" may be answered in silence, or cut to a few words: this one never is.
        assert not _music_writes_only([ToolMessage(out, name="music", tool_call_id="1")])
        assert "from Chris's library" not in says_so(House(), "play", person=HIM)
    for slow in (False, True):
        house = House()
        house.stays, house.slow = {"state": "idle", "attributes": {}}, slow
        assert "It's from Chris's library" in says_so(house)
    house = House()
    house.library_down |= {("", "playlist")}
    out = says_so(house)
    assert out.startswith("Playing from Chris's library: His library couldn't be read")
    assert _one_loop_done_kinds("music", {"operation": "play"}, out) == {"device"}


@pytest.mark.parametrize("said,whose", [("", SAM), ("mine", SAM), ("Their own", SAM), ("my library", SAM), ("house", HIM),
                                        ("his", HIM), ("Chris's library", HIM), ("The House", HIM), ("Chris\u2019s", HIM)])
def test_the_obvious_words_for_a_library(said, whose):
    house = House()
    ask(tool(house), SAM, query="sunday cooking", library=said)
    assert [b.get("username") for b in house.of("play_media")] == [None if whose == HIM else "sam"]


@pytest.mark.parametrize("said", ["party", "spotify premium", "his and mine", "not his"])
def test_any_other_word_names_the_valid_ones(said):
    house = House()
    out = ask(tool(house), SAM, query="sunday cooking", library=said)
    assert out.startswith("Not done:") and said in out and '"house"' in out and house.calls == []
    assert ask(tool(house), HIM, query="sunday cooking", library=said).startswith("Done:")     # it means nothing for him


# --- whose listening is read back ---------------------------------------------------------------------------------------

def test_sams_playlists_and_taste_are_sams_and_his_are_his():
    house = House()
    t = tool(house, ma=NeverMA())
    assert "Liked Songs Sam" in ask(t, SAM, "my_playlists") and "Owner" not in ask(t, SAM, "my_playlists")
    taste = ask(t, SAM, "my_taste")
    assert taste.startswith("Your own library: 1 saved songs") and "Example Choir" in taste and "Placeholders" not in taste
    his = ask(t, HIM, "my_taste")
    assert his.startswith("His library:") and "Placeholders" in his and "Example Choir" not in his
    assert ask(t, SAM, "my_playlists", library="house") == "His library is his: only he can ask me what's in it."


@pytest.mark.parametrize("op", ["my_playlists", "my_taste"])
@pytest.mark.parametrize("wrong,words", [("no user", "your own Spotify isn't set up"), ("down", "your own Spotify couldn't"),
                                         ("not connected", "your own Spotify isn't connected")])
def test_a_read_that_cant_be_answered_has_its_own_words(op, wrong, words):
    house = House()
    if wrong == "no user":
        del house.library["sam"]
    elif wrong == "down":
        house.library_down.add(("sam", "playlist"))
    else:
        house.library["sam"] = {"playlist": BUILTIN, "track": [], "artist": []}
    out = ask(tool(house), SAM, op)
    assert out.startswith("Not done: " + words)
    assert "played" not in out and "library=" not in out and "Chris" not in out and "their" not in out.lower()


@pytest.mark.parametrize("config", [says(SAM, sure=False), says(SAM, privacy_context="public")])
def test_reading_sams_library_back_follows_his_rule(config):
    from aerys_v2.service import _one_loop_done_kinds

    house = House()
    out = ask(tool(house), SAM, "my_playlists", config=config)
    assert "Sunday" not in out and house.calls == []
    assert not _one_loop_done_kinds("music", {"operation": "my_playlists"}, out)


@pytest.mark.parametrize("op", ["recently_played", "queue", "like", "add_to_playlist"])
def test_what_only_his_connection_can_do_is_never_done_for_sam(op):
    house = House()
    assert ask(tool(house, ma=NeverMA()), SAM, op, "glass harbor", playlist="Sunday Cooking").startswith("Not done:")
    assert house.calls == []


def test_dj_breaks_stay_his_switch():
    store = MemoryDJStore()
    ask(tool(House(), dj_store=store), SAM, "dj", "off")
    assert store.get("control") is None


# --- nobody else changes ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("person", [HIM, HOUSEHOLD_VOICE_ID, "voice-guest", "person-other"])
@pytest.mark.parametrize("op,query", [("play", "sunday cooking"), ("play", "a brand new song"), ("my_playlists", ""),
                                      ("add_to_queue", "paper lantern"), ("recently_played", "")])
def test_everyone_without_an_account_gets_exactly_what_they_got(person, op, query):
    with_it, without = House(), House()
    assert ask(tool(with_it), person, op, query) == ask(tool(without, accounts=None), person, op, query)
    assert with_it.calls == without.calls
    assert not any("username" in b for _, b in with_it.calls)


def test_nobody_with_an_account_is_the_same_tool():
    from langchain_core.utils.function_calling import convert_to_openai_tool

    plain, empty, with_it = tool(House(), accounts=None), tool(House(), accounts={}), tool(House())
    assert "library" not in empty.args and "their own spotify" not in empty.description.lower()
    # Byte for byte what the model was given at 331dfa3, before anyone could have an account (1/1: plus the audiobook lines).
    before = json.loads((Path(__file__).parent / "fixtures" / "music_tool_331dfa3.json").read_text(encoding="utf-8"))
    assert convert_to_openai_tool(empty) == convert_to_openai_tool(plain) == before
    assert with_it.name == "music" and set(with_it.args) == set(plain.args) | {"library"}
    assert with_it.description.startswith(plain.description)


def test_the_setting():
    def parsed(text):
        return music_account_map(Settings(_env_file=None, anthropic_api_key="test", owner_person_id=HIM, music_accounts=text))

    assert parsed("") == {}
    assert parsed(f" {SAM} = sam/{SAMS_ID} ,") == ACCOUNTS
    assert parsed(f"{HIM}=boss/{HIS_ID}") == {}                                 # his asks stay as they are
    for bad in (SAM, f"{SAM}=sam", f"{SAM}=/{SAMS_ID}", f"=sam/{SAMS_ID}", f"{SAM}=sam/spotify"):
        assert parsed(bad) == {}, bad


def test_the_setting_reaches_the_tool_she_holds():
    from aerys_v2.factory import action_tools_for

    def music(text):
        settings = Settings(_env_file=None, anthropic_api_key="test", ha_token="t", ha_base_url="http://ha.test",
                            ha_music_config_entry="entry",
                            ha_music_players=f"dev-kitchen={KITCHEN}", owner_person_id=HIM, music_accounts=text)
        return next(t for t in action_tools_for(settings) if t.name == "music")

    assert "library" in music(f"{SAM}=sam/{SAMS_ID}").args and "library" not in music("").args


# --- the DJ breaks ------------------------------------------------------------------------------------------------------

HERS = [{"name": "Song b", "uri": "b", "artists": [{"name": "Example Artist"}]}]


class Booth:
    """A DJ watcher over one speaker, and what it said, to whom. Songs are one letter; "b" is one Sam saved."""

    def __init__(self, saved_for=lambda who: HERS if who == SAM else []):
        self.store, self.now, self.seeds, self.kept, self.reads = MemoryDJStore(), [1_800_000_000.0], [], [], 0
        self.show("a")
        get = self.store.get

        def counted(key, default=None):
            self.reads += key.startswith("listener:")
            return get(key, default)

        def turn(seed):
            self.seeds.append(seed)
            return f"TELL: Line {len(self.seeds)}."

        self.store.get = counted
        self.dj = DJWatcher(store=self.store, players={"d": KITCHEN}, satellites={"d": "assist_satellite.kitchen"},
                            read=lambda e: self.speaker if e == KITCHEN else {"state": "idle"}, turn=turn,
                            announce=lambda *a: None, record=lambda *a: self.kept.append(a), saved=lambda: [],
                            clock=lambda: self.now[0], saved_for=saved_for)
        self.dj.tick()

    def show(self, song, status="playing"):
        self.speaker = {"state": status, "attributes": {} if status == "idle" else {
            "media_content_id": song, "media_title": f"Song {song[-1]}", "media_artist": "Example Artist"}}

    def after(self, seconds, song="", status=None):
        """That much later the speaker shows this, and the watcher looks."""
        self.now[0] += seconds
        self.show(song, status or ("playing" if song else "idle"))
        self.dj.tick()

    def sam_asks(self):
        self.store.put("listener:" + KITCHEN, {"who": SAM, "at": self.now[0]})

    def said_to(self, song, after=1000):
        """Who the line at this change of song is kept with."""
        self.store.put("previous:" + KITCHEN, False)
        lines = len(self.kept)
        self.after(after, song)
        assert len(self.kept) == lines + 1
        return self.kept[-1][2] if len(self.kept[-1]) > 2 else HIM

    def owner(self):
        return self.dj.listener(KITCHEN, {"id": "x"}) or HIM


def test_a_line_about_sams_music_is_kept_with_sam_and_his_with_him():
    b = Booth()
    assert b.said_to("b") == HIM
    assert '"saved_song": false' in b.seeds[0] and '"saved_song": true' not in b.seeds[0] and "listener" not in b.seeds[0]
    b.sam_asks()
    assert b.said_to("a") == SAM
    assert '"saved_song": true' in b.seeds[1]                                   # "b" is one of Sam's, not of his
    assert "this is not Chris" in b.seeds[1] and "Line 1." not in b.seeds[1]    # what she said to him stays out of it
    assert b.said_to("c") == SAM and "Line 2." in b.seeds[2]                    # and what she said to Sam is remembered
    b.store.put("listener:" + KITCHEN, {})
    assert b.said_to("d") == HIM
    assert "Line 1." in b.seeds[3] and "Line 2." not in b.seeds[3] and "Line 3." not in b.seeds[3]


def test_sams_queue_is_sams_again_after_a_pause_or_a_stop():
    b = Booth()
    b.sam_asks()
    b.after(100, "b"), b.after(5, "b", "paused"), b.after(40)                   # a paused speaker goes idle by itself
    assert b.owner() == HIM                                                     # silent: nobody's for now
    b.after(3000)
    b.after(5, "b")                                                             # carried on, by hand or by asking
    assert b.owner() == SAM and b.said_to("c") == SAM


def test_asking_her_to_carry_on_keeps_sams_queue_sams():
    b = Booth()
    b.sam_asks()
    b.after(100, "b"), b.after(5)
    real, dj.time.time = dj.time.time, lambda: b.now[0]
    try:
        resume_listener(b.store, KITCHEN)
    finally:
        dj.time.time = real
    b.after(5, "c")                                                             # the next song came up at once
    assert b.owner() == SAM


@pytest.mark.parametrize("quiet_after", [20, 100])
def test_music_started_by_hand_later_is_nobodys(quiet_after):
    b = Booth()
    b.sam_asks()
    b.after(5, "b"), b.after(quiet_after)                 # 20 s: still inside the first minute, looked at again later
    b.after(70), b.after(3600)
    b.after(5, "y")
    assert b.store.get("listener:" + KITCHEN) == {} and b.said_to("z") == HIM


def test_a_queue_stopped_in_its_first_minute_is_still_sams_when_it_carries_on():
    b = Booth()
    b.sam_asks()
    b.after(5, "b"), b.after(20), b.after(70)             # too new to judge at first: looked at again once it isn't
    b.after(600), b.after(5, "b")
    assert b.owner() == SAM


def test_an_ask_still_loading_is_not_forgotten():
    b = Booth()
    b.after(5)
    b.sam_asks()                                          # on a quiet speaker
    b.after(5), b.after(20), b.after(5, "b")
    assert b.owner() == SAM


def test_a_mark_ends_after_half_a_day_and_the_app_is_nobodys_ask():
    b = Booth()
    b.sam_asks()
    assert b.owner() == SAM and b.dj.listener(KITCHEN, {"id": "spotify_connect://y"}) == ""
    b.now[0] += 12 * 3600 - 1
    assert b.owner() == SAM
    b.now[0] += 1
    assert b.owner() == HIM


def test_a_quiet_house_costs_no_reads():
    b = Booth()
    b.after(5)
    reads = b.reads
    for _ in range(20):
        b.after(5)
    assert b.reads == reads
    off = Booth(saved_for=None)
    set_listener(off.store, KITCHEN, SAM)
    reads = off.reads
    assert off.said_to("b") == HIM and off.reads == reads


# --- who the tool marks ---------------------------------------------------------------------------------------------------

def test_asking_marks_the_speaker_and_his_ask_takes_it_back():
    store = MemoryDJStore()
    t = tool(House(), dj_store=store)
    ask(t, SAM, query="sunday cooking")
    assert marked(store) == SAM
    assert [i["name"] for i in store.saved_tracks_for(SAM)] == ["Glass Harbor"]
    assert [i["name"] for i in store.saved_tracks()] == ["Paper Lantern"]
    ask(t, SAM, query="sunday cooking", library="house")
    assert marked(store) == ""                                                  # his music, whoever asked for it
    ask(t, SAM, query="sunday cooking")
    ask(t, HIM, query="sunday cooking")
    assert marked(store) == ""


@pytest.mark.parametrize("starter,adds", [(HIM, SAM), (SAM, HIM)])
@pytest.mark.parametrize("op", ["add_to_queue", "play_next"])
def test_a_song_added_belongs_to_whoevers_queue_it_is(starter, adds, op):
    store = MemoryDJStore()
    t = tool(House(), dj_store=store)
    ask(t, starter, query="sunday cooking")
    before = store.get("listener:" + KITCHEN)
    ask(t, adds, op, "a brand new song")
    assert store.get("listener:" + KITCHEN) == before and marked(store) == ("" if starter == HIM else SAM)


def test_a_slow_answer_that_did_play_is_marked():
    house, store = House(), MemoryDJStore()
    house.slow = True
    assert "The answer was slow" in ask(tool(house, dj_store=store), SAM, query="sunday cooking")
    assert marked(store) == SAM


@pytest.mark.parametrize("slow", [False, True])
def test_a_play_that_never_starts_leaves_no_mark(slow):
    house, store = House(), MemoryDJStore()
    house.stays, house.slow = {"state": "idle", "attributes": {}}, slow
    assert not ask(tool(house, dj_store=store), SAM, query="sunday cooking").startswith("Done:")
    assert not store.get("listener:" + KITCHEN)


def test_a_play_that_didnt_take_over_leaves_the_music_that_is_on_with_its_owner():
    house, store = House(), MemoryDJStore()
    t = tool(house, dj_store=store)
    ask(t, SAM, query="sunday cooking")
    on_air(house, "library://track/71", "Glass Harbor")
    house.stays = house.state[KITCHEN]                    # his song never comes on: Sam's keeps playing
    assert ask(t, HIM, query="paper lantern").startswith("Sent, not confirmed:")
    assert marked(store) == SAM


def test_resume_gives_the_queue_back_to_its_owner():
    house, store = House(), MemoryDJStore()
    store.put("listener:" + KITCHEN, {"who": SAM, "at": 1.0, "quiet": 2.0, "song": None})
    assert ask(tool(house, dj_store=store), HIM, "resume").startswith("Done:")
    assert marked(store) == SAM


def test_his_plays_write_nothing_when_nobody_else_is_marked():
    store, wrote = MemoryDJStore(), []
    put = store.put
    store.put = lambda key, value: (wrote.append(key), put(key, value))
    t = tool(House(), dj_store=store)
    ask(t, HIM, query="sunday cooking"), ask(t, HIM, query="paper lantern")
    assert not [k for k in wrote if k.startswith("listener:")]


def test_the_watcher_is_given_sams_saved_songs(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from pydantic import SecretStr

    store = MemoryDJStore()
    tool(House(), dj_store=store)
    settings = SimpleNamespace(
        ha_music_players=f"d={KITCHEN}", ha_satellite_map="d=assist_satellite.kitchen", ha_music_config_entry="entry",
        ha_token=SecretStr("example"), owner_person_id=HIM, ha_base_url="http://ha.test", ha_tts_engine="tts.example",
        dj_announce_volume=None, dj_breaks=True, dj_cooldown_s=900)
    thread = Mock()
    monkeypatch.setattr(dj.threading, "Thread", thread)
    dj.start_dj(settings, Mock(), SimpleNamespace(dj_store=store), Mock(), "Example voice")
    watcher = thread.call_args.kwargs["target"].__self__
    assert [i["name"] for i in watcher.saved_for(SAM)] == ["Glass Harbor"]


def test_a_line_kept_for_sam_lands_in_sams_thread(monkeypatch):
    import aerys_v2.thread_lock as lock
    from aerys_v2.transports.discord_gateway import person_thread_key

    kept = []
    monkeypatch.setattr(lock, "locked_update_state", lambda graph, config, *a, **k: kept.append(config["configurable"]))
    record = dj.history_recorder(object(), HIM)
    record(KITCHEN, "One."), record(KITCHEN, "Two.", SAM)
    assert [c["thread_id"] for c in kept] == [person_thread_key(HIM), person_thread_key(SAM)]
