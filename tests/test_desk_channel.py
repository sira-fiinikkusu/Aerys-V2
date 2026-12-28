"""A turn typed at his desk is recorded and shown as the desk (the owner, 11/28: "go ahead and do the label on the
desk turns"). It used to fall through to its thread's prefix and be written as 'person', the same as his glasses
and the panel: the turn record, the router's surface label and her look back could not tell them apart."""

from __future__ import annotations

from aerys_v2.kael_line import _OWNER_LAST_SURFACE_SQL
from aerys_v2.service import _reflex_surface
from aerys_v2.services.recall_search import SEARCHABLE_CHANNELS, RecallScope, room_label
from aerys_v2.services.room_context import PUBLIC_CHANNELS
from aerys_v2.turns import DESK_CHANNEL, build_turn_row, surface_channel
from aerys_v2.welcome import TOLD_CHANNELS

OWNER = "11111111-1111-1111-1111-111111111111"
THREAD = f"person:{OWNER}"


def desk(**extra):
    return {"user_id": OWNER, "display_name": "Owner (desk)", "privacy_context": "private", "surface": "desk", **extra}


def test_a_desk_turn_is_the_desk_everywhere_a_channel_is_decided():
    assert surface_channel(desk(), THREAD) == DESK_CHANNEL == "desk"
    assert _reflex_surface(desk(), THREAD) == "desk"
    row = build_turn_row(thread_id=THREAD, identity=desk(), input_text="hi", latency_ms=5, raw_reply="hello",
                         emitted_reply="hello")
    assert row["channel"] == "desk" and row["person_id"] == OWNER


def test_nothing_else_becomes_the_desk_and_nothing_else_changed():
    plain = {"user_id": OWNER, "privacy_context": "private"}                     # an /ask caller, the panel
    lens = {**plain, "surface": "lens"}
    dm = {**plain, "platform": "discord", "channel_kind": "dm"}
    assert surface_channel(plain, THREAD) == "person" and surface_channel(lens, THREAD) == "person"
    assert surface_channel(dm, THREAD) == "discord_dm"
    assert surface_channel({**plain, "platform": "discord", "channel_kind": "guild"}, THREAD) == "guild"
    assert surface_channel({**plain, "platform": "telegram", "channel_kind": "dm"}, THREAD) == "telegram_dm"
    assert surface_channel(plain, "kael:aerys-line") == "kael" and surface_channel(plain, "http:default") == "http"
    assert surface_channel(None, "cli") == "cli"
    assert surface_channel({**plain, "surface": "DESK"}, THREAD) == "person"     # only the door's exact word
    for identity in (plain, lens, dm):
        assert _reflex_surface(identity, THREAD) == surface_channel(identity, THREAD)


def test_the_desk_is_typed_so_a_voice_flag_is_voice_and_the_desk_never_selects_the_voice_model():
    assert surface_channel(desk(voice=True), THREAD) == "voice"
    assert _reflex_surface(desk(voice=True), THREAD) == "voice"
    assert _reflex_surface(desk(), THREAD) != "voice"                            # the plan, not the metered model
    assert _reflex_surface({"user_id": OWNER}, "voice:beta") == "voice"           # the legacy voice thread still is


def test_her_look_back_finds_desk_turns_and_names_them():
    assert "desk" in SEARCHABLE_CHANNELS and "desk" not in PUBLIC_CHANNELS       # his own line, never a public room
    scope = RecallScope(person_id=OWNER, own=True, levels=("private", "public"), display_name="Owner")
    assert room_label({"channel": "desk", "channel_id": None}, scope) == "your desk window"
    assert room_label({"channel": "person", "channel_id": None}, scope) == "glasses or panel"


def test_a_line_typed_at_his_desk_counts_as_told_and_as_him_being_there():
    assert "desk" in TOLD_CHANNELS
    assert "'desk'" not in _OWNER_LAST_SURFACE_SQL                                # not excluded: a desk turn is him


def test_where_a_reach_out_goes_after_a_desk_turn_is_his_discord(monkeypatch):
    """The desk door has no way to push to him, so after a desk turn her own messages go to his Discord."""
    import aerys_v2.kael_line as kl

    class Conn:
        read_only = False

        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, *_a):
            class R:
                @staticmethod
                def fetchone(): return ("desk", None, 5.0)
            return R()

    import psycopg
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: Conn())
    settings = type("S", (), {"owner_person_id": OWNER, "database_url": "postgresql://x/y"})()
    monkeypatch.setattr(kl, "patterns_for", lambda _s: [], raising=False)
    assert kl._owner_last_surface(settings) == ("discord", None)


def test_a_fact_kept_at_the_desk_is_marked_as_from_the_desk():
    from unittest.mock import Mock

    from aerys_v2.tools.remember import CURRENT_TURN_TEXT, KEPT_PREFIX, build_remember_tool

    def kept_from(identity):
        writer = Mock(return_value="insert")
        tool = build_remember_tool(writer, key_labeler=lambda fact: "event.pool_service")
        CURRENT_TURN_TEXT.set("remember that the pool service comes on Tuesdays")
        reply = tool.invoke({"fact": "the pool service comes on Tuesdays"}, config={"configurable": {"identity": identity}})
        assert reply.startswith(KEPT_PREFIX)
        return writer.call_args.args[0]

    record = kept_from(desk())
    assert record["source_platform"] == "desk" and record["privacy_level"] == "private" and record["person_id"] == OWNER
    assert kept_from({"user_id": OWNER, "privacy_context": "private"})["source_platform"] == "unknown"
    assert kept_from({"user_id": OWNER, "privacy_context": "private", "platform": "discord"})["source_platform"] == "discord"


# --- after the review: the fences and the model choice, exercised and not only listed ---------------------------

def test_the_turn_record_and_the_router_label_never_disagree_about_voice():
    for identity, thread in ((desk(), "voice:beta"), (desk(voice=True), THREAD), ({"user_id": OWNER}, "voice:beta")):
        assert surface_channel(identity, thread) == _reflex_surface(identity, thread) == "voice"
        assert build_turn_row(thread_id=thread, identity=identity, input_text="x", latency_ms=1)["channel"] == "voice"
    assert surface_channel(desk(), THREAD) == _reflex_surface(desk(), THREAD) == "desk"


def test_a_desk_turn_reaches_him_and_never_a_public_room_or_someone_else():
    from aerys_v2.services.recall_search import scope_for, turn_allowed

    row = {"channel": "desk", "channel_id": None, "person_id": OWNER, "input_text": "the garage code changed", "degraded": []}
    mine = scope_for(desk(), THREAD)
    assert mine is not None and mine.own is True and "private" in mine.levels
    assert turn_allowed(row, mine) is True
    room = RecallScope(person_id=OWNER, own=False, levels=("public",), room_channel="guild", room_id="42")
    assert turn_allowed(row, room) is False                                     # his own ask from a public room
    other = RecallScope(person_id="22222222-2222-2222-2222-222222222222", own=True, levels=("private", "public"))
    assert turn_allowed(row, other) is False                                    # another person's private scope


def test_the_desk_label_picks_the_plan_model_not_the_metered_voice_one():
    from aerys_v2.factory import SurfaceSplitToolModel
    from aerys_v2.reflex import REFLEX_SURFACE

    class Named:
        def __init__(self, name): self.name = name
        def invoke(self, messages, **_k): return self.name

    split = SurfaceSplitToolModel(Named("plan"), Named("metered"))
    for label, want in ((_reflex_surface(desk(), THREAD), "plan"), ("discord_dm", "plan"), ("voice", "metered")):
        token = REFLEX_SURFACE.set(label)
        try:
            assert split.invoke([]) == want, label
        finally:
            REFLEX_SURFACE.reset(token)


def test_a_desk_turn_is_him_for_the_follow_ups_and_private_for_her_memory():
    from aerys_v2.followups import PLAN_MINER_TURNS_SQL
    from aerys_v2.kael_line import _OWNER_REPLIED_SQL
    from aerys_v2.workers.extraction import V2_TURNS_SQL

    for sql in (_OWNER_REPLIED_SQL, PLAN_MINER_TURNS_SQL):
        assert "NOT IN ('kael', 'sentinel', 'http')" in sql and "desk" not in sql   # an exclusion list the desk is not on
    # every channel but a public guild room is private, and the channel itself is the memory's source
    assert "CASE WHEN t.channel IN ('guild', 'telegram_group') THEN 'public' ELSE 'private' END AS privacy_level" in V2_TURNS_SQL
    assert "ELSE t.channel END AS source_platform" in V2_TURNS_SQL
