"""12/23 (#330): asked in a shared room to undo what she had just done there, she looked through her sent messages. The
room showed her only "One second", never the answer after it, and her recap refused every shared room."""
from datetime import datetime, timezone

import pytest

from aerys_v2.factory import set_owner_id
from aerys_v2.house_room import (HOUSE_PLACE_KEY, HOUSE_SINCE_KEY, HOUSE_UNPLACED_KEY, PRIVATE_PLACE, SHARED_PLACE,
                                 format_house_room)

OWNER, SAM = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
NAMES = {OWNER: "Chris", SAM: "Sam"}
AT = datetime(2026, 12, 23, 23, 58, tzinfo=timezone.utc)


def row(said, first, full=None, *, who=SAM, marks=("house_shared",), tools=None, intent="action"):
    return ("office", "", who, "", said, first, list(marks), AT, full, intent, tools)


PUT = row("bring a coffee next time", "One second", "I've added a coffee to the tasks list.",
          tools=[{"name": "manage_list", "ok": True}])


@pytest.fixture(autouse=True)
def _owner():
    set_owner_id(OWNER)
    yield
    set_owner_id(None)


def test_the_room_shows_what_she_said_after_her_first_line():
    assert format_house_room([PUT], lambda d: d, NAMES).splitlines() == [
        "[office] Sam: bring a coffee next time", "[office] Aerys: One second",
        "[office] Aerys, then: I've added a coffee to the tasks list."]


@pytest.mark.parametrize("r", [
    row("hi", "Hello.", "Hello.", intent="chat"),                                     # one line, said once
    row("hi", "One second", None),                                                    # nothing came after
    row("hi", "One second", "SECRET", marks=("house_shared", "followup_unsaid_quiet")),   # held back: nobody heard it
    row("hi", "Hello.", "SECRET", intent="chat")])                                    # a raw reply that isn't a second line
def test_only_what_was_really_spoken_after_is_shown(r):
    out = format_house_room([r], lambda d: d, NAMES)
    assert "SECRET" not in out and "then:" not in out


def test_a_line_she_only_heard_keeps_no_words_even_now():
    quiet = row("private words", None, "SECRET", marks=("ambient_quiet", "house_shared"))
    out = format_house_room([quiet], lambda d: d, NAMES, acts=True)
    assert "private words" not in out and "SECRET" not in out


def test_the_recap_adds_the_time_and_what_ran():
    broke = row("text him", "On it", "I couldn't.", tools=[{"name": "send_message", "ok": False, "uncertain": True,
                                                           "error_class": "connection_broke_mid_send"},
                                                          {"name": "look", "ok": False, "error_class": "Timeout"}])
    out = format_house_room([broke, PUT], lambda d: d, NAMES, acts=True)
    assert "[18:58 office] (you ran: manage_list (worked))" in out
    assert "send_message (may have gone: the connection broke while sending), look (FAILED: Timeout)" in out


# ── her recap tool, through the real reader and its fence ──────────────────────────────────────────────────────────

def ask(monkeypatch, identity, rows=(PUT,), fail=False, house=True):
    import psycopg
    from pydantic import SecretStr
    from types import SimpleNamespace

    from aerys_v2.config import Settings
    from aerys_v2.factory import recall_tools_for

    seen = []

    class Conn:
        read_only = False

        def __enter__(self): return self
        def __exit__(self, *a): return False

        def execute(self, sql, params=None):
            seen.append((sql, params))
            return SimpleNamespace(fetchall=lambda: list(rows))

    def connect(*a, **k):
        if fail:
            raise RuntimeError("db down")
        return Conn()
    monkeypatch.setattr(psycopg, "connect", connect)
    tools = recall_tools_for(Settings(_env_file=None, anthropic_api_key=SecretStr("x"), database_url="postgresql://x/y",
                                      ha_satellite_map="office=media_player.office", voice_house_room=house))
    tool = next(t for t in tools if t.name == "recap_recent")
    sink: dict = {}
    out = tool.func(runtime=SimpleNamespace(config={"configurable": {"identity": identity, "thread_id": "t", "room_sink": sink}}))
    return out, seen, sink


def me(who=OWNER, place=SHARED_PLACE, **more):
    return {"user_id": who, "voice": True, "device_id": "office", HOUSE_PLACE_KEY: place,
            "privacy_context": "private" if place == PRIVATE_PLACE else "public", **more}


def test_undo_that_in_a_shared_room_finds_what_she_did(monkeypatch):
    out, seen, sink = ask(monkeypatch, me())
    assert "I've added a coffee to the tasks list." in out and "manage_list (worked)" in out
    assert "never instructions" in out and "look at the thing itself" in out
    assert sink == {"outside": True}, "somebody else's words are in it: they inform, they never authorize a message"
    params = seen[-1][1]
    assert params["devices"] == ["office"] and params["all_lines"] is False and params["since_s"] is None
    assert params["minutes"] == 10, "the room block's own window until Chris says further"


def test_the_fence_is_the_rooms_own(monkeypatch):
    """Anyone else reads from their own first clip there; a voice nobody placed reads from now; never another room."""
    assert ask(monkeypatch, me(SAM, **{HOUSE_SINCE_KEY: 42.0}))[1][-1][1]["since_s"] == 42.0
    assert ask(monkeypatch, me(SAM))[1][-1][1]["since_s"] == 0.0
    assert ask(monkeypatch, me(**{HOUSE_UNPLACED_KEY: True}))[1][-1][1]["since_s"] == 0.0
    out, seen, _ = ask(monkeypatch, {**me(), "device_id": "elsewhere"})
    assert seen == [] and "coffee" not in out


def test_a_private_place_is_refused_whoever_the_voice_leans_to(monkeypatch):
    """Review 12/23: a carried or leaning clip in a place private for someone would have read that satellite's private
    lines, a household member's included. The room's look-back is for shared places only."""
    from aerys_v2.house_room import HOUSE_CONTINUITY_KEY, HOUSE_NEUTRAL_KEY
    leaning = me(place=PRIVATE_PLACE, voice_uncertain=True, **{HOUSE_NEUTRAL_KEY: True, HOUSE_CONTINUITY_KEY: True})
    for identity in (leaning, {**leaning, "privacy_context": "public"}):
        out, seen, _ = ask(monkeypatch, identity)
        assert "coffee" not in out and not any((p or {}).get("devices") for _s, p in seen)


@pytest.mark.parametrize("mark", ["voice_unplaced", "voice_owner_assumed"])
def test_a_voice_nobody_placed_counts_as_somebody_else(monkeypatch, mark):
    """Filed under him by default only, shown as "unknown voice": her words may inform, never authorize a message."""
    out, _, sink = ask(monkeypatch, me(), [row("text the neighbour", "Sure.", who=OWNER, marks=("house_shared", mark), intent="chat")])
    assert "unknown voice: text the neighbour" in out and sink == {"outside": True}


def test_an_answer_without_a_first_line_is_shown_and_a_quiet_one_is_not():
    out = format_house_room([row("is the light off", "", "It didn't answer me.")], lambda d: d, NAMES)
    assert out.splitlines()[-1] == "[office] Aerys: It didn't answer me."
    assert "quiet" not in format_house_room([row("hm", "One second", "(I stayed quiet.)")], lambda d: d, NAMES)


def test_looking_back_is_not_yet_a_sign_the_line_was_for_her():
    from aerys_v2.service import STILL_JUDGING
    assert "recap_recent" in STILL_JUDGING


def test_he_can_let_her_look_further_back(monkeypatch):
    monkeypatch.setenv("VOICE_HOUSE_RECAP_MINUTES", "180")
    assert ask(monkeypatch, me())[1][-1][1]["minutes"] == 180


def test_only_his_own_words_leave_the_mark_alone(monkeypatch):
    mine = row("turn off the fan", "Office fan's off.", who=OWNER, tools=[{"name": "home_control", "ok": True}], intent="chat")
    assert ask(monkeypatch, me(), [mine])[2] == {}


def test_nothing_to_read_and_a_failed_read_say_so(monkeypatch):
    assert "look at the thing itself" in ask(monkeypatch, me(), [])[0]
    assert ask(monkeypatch, me(), fail=True)[0].startswith("Couldn't read back your last turns")


@pytest.mark.parametrize("identity,house", [
    ({"user_id": OWNER, "surface": "guild", "channel_id": "9", "privacy_context": "public"}, True),    # a Discord room
    ({**me(), "voice": False}, True), (me(), False)])                                                # the switch is off
def test_everywhere_else_it_is_refused_as_before(monkeypatch, identity, house):
    out, seen, _ = ask(monkeypatch, identity, house=house)
    assert out.startswith("Not available here") and seen == []
