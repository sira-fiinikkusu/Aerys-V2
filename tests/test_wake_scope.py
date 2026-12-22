"""#324 item 14, round 2 (review 2): a wake-up's recall scope follows how it was set.

Since 12/14 a check can search his memory and his past conversations. It reads his OWN scope (private facts and his
DMs) only when it was set plainly by him in a private place: his typed text or his voice as a strong named match
(hands_gate.asker in HIMSELF), on a private turn that is not a shared room, a shared screen or Kael's line, with nobody
else's voice, room or relay in it. That is recorded on the wake-up when it is set (own_scope, migration 042). Anything
else, and every wake-up set before this was recorded, reads the public view. A wake-up set by a wake-up takes its
parent's scope, never more. Nothing about who may set one changed: every case below sets one.

Each case sets the wake-up through the real action graph (the outside guard notes whose turn it is), then fires it
through the real wake graph with the real search_memory, search_history and recap_recent over fake connections, so
the scope they get is the one the real scope_for gives. Placeholder ids and text only."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from aerys_v2.factory import build_action_graph
from aerys_v2.services import recall_search as rs
from aerys_v2.services.memory import SEARCH_KEYWORD_SQL
from aerys_v2.state import VOICE_OWNER_ASSUMED_KEY
from aerys_v2.tools.recall import build_recap_recent_tool, build_search_history_tool, build_search_memory_tool
from aerys_v2.wakeups import (MemoryWakeupStore, PostgresWakeupStore, WakeGate, WakeRails, build_wake_me_tool,
                              wake_config, wake_middleware, wake_tools, wake_turn_for)
from test_recall_search import TEST_BODIES, Conn, as_row, db, mem, turn
from test_wakeups import NOW, OWNER, call, gate_box

DM = {"user_id": OWNER, "display_name": "Chris", "privacy_context": "private", "platform": "discord",
      "channel_kind": "dm", "channel_id": "800000000000000001"}
VOICE = {"user_id": OWNER, "display_name": "Chris", "privacy_context": "private", "voice": True,
         "device_id": "satellite-office", "speaker": {"id": "chris", "confidence": 0.93}}
GUILD = {"user_id": OWNER, "display_name": "Chris", "privacy_context": "public", "platform": "discord",
         "channel_kind": "guild", "channel_id": "900000000000000001", "channel_name": "general"}
ADD = {"action": "add", "note": "Check the parcel; tell him when it arrives.", "cron": "*/30 * * * *"}


def wake_me_tool(store):
    return build_wake_me_tool(store, rails=WakeRails(), owner_person_id=OWNER, clock=lambda: NOW)


def set_one(store, identity, thread, *, config=None, room=False, relay=False):
    """He (or a run of hers) sets a wake-up in one turn of the real action graph, under the outside guard."""
    box = gate_box()
    graph = build_action_graph(GenericFakeChatModel(messages=iter([call("wake_me", ADD, "w"), AIMessage(content="Set.")])),
                               "test", [wake_me_tool(store)], outside_gate=box.gate, guard_owner=OWNER)
    config = config or {"configurable": {"thread_id": thread, "identity": identity, "outside_text": {},
                                         "room_sink": {"outside": True} if room else {}}}
    before = set(store.rows)
    # A relayed message (someone else's words she passed on, just before his turn) is a whose-turn source too.
    first = [AIMessage(content="A relayed note.", additional_kwargs={"reach_source": "relay"})] if relay else []
    result = graph.invoke({"messages": [*first, HumanMessage(content="set a check")]}, config)
    said = [m.content for m in result["messages"] if getattr(m, "tool_call_id", None) == "w"]
    assert said and said[0].startswith("Set:"), said          # never refused: who may set one is unchanged
    [new] = set(store.rows) - before
    return store.get(new)


def fire(w):
    """It fires: one wake turn with the three recall tools. What scope did they get?"""
    now = datetime.now(timezone.utc)
    memories = Conn({SEARCH_KEYWORD_SQL: [mem("has a dentist visit Friday", person=OWNER, level="private")]})
    history = Conn()
    recent = Conn({rs.HISTORY_DATES_SQL: [as_row(turn("track my parcel", "On it.", person=OWNER,
                                                       at=now - timedelta(minutes=3)))]})
    tools = [build_search_memory_tool(db(memories)), build_search_history_tool(db(history), test_bodies=TEST_BODIES),
             build_recap_recent_tool(db(recent), test_bodies=TEST_BODIES)]
    script = [call("search_memory", {"query": "dentist"}, "sm"), call("search_history", {"query": "parcel"}, "sh"),
              call("recap_recent", {"minutes": 15}, "rr"), AIMessage(content="QUIET")]
    graph = build_action_graph(GenericFakeChatModel(messages=iter(script)), "test", wake_tools(tools),
                               outside_gate=WakeGate(gate_box().gate), guard_owner=OWNER,
                               extra_middleware=wake_middleware([]))
    wake_turn_for(graph, OWNER)(w, "seed")
    levels = memories.calls[0][1]["levels"]
    channels = history.calls[0][1]["channels"]
    own = levels == ["public", "private"]
    assert (channels == sorted(rs.SEARCHABLE_CHANNELS)) is own, "history follows the same scope"
    assert (recent.calls != []) is own, "a recap is read only in his own scope"
    assert memories.calls[0][1]["person_ids"] == [OWNER]
    return "own" if own else "public"


@pytest.mark.parametrize("identity,thread,room,scope", [
    (DM, f"person:{OWNER}", False, "own"),                                         # his DM, typed
    (VOICE, "voice:office", False, "own"),                                         # his voice, strong, private
    (GUILD, "discord:guild:900000000000000001", False, "public"),                  # a guild channel
    ({**VOICE, "speaker": {"id": "chris", "unsure": True}}, "voice:office", False, "public"),       # unsure voice
    ({**VOICE, "speaker": {"id": "unknown"}, VOICE_OWNER_ASSUMED_KEY: True}, "voice:office", False, "public"),  # assumed
    ({**DM, "platform": None, "channel_kind": None, "surface": "sticky"}, "sticky:kitchen", False, "public"),  # shared screen
    (DM, "kael:aerys-line", False, "public"),                                      # Kael's line
    (DM, "Kael:Aerys-Line", False, "public"),                                      # (any case)
    (DM, f"person:{OWNER}", True, "public"),                                       # his DM, but a room is in the turn
    # the door's own verdict decides "plainly him": an /ask line (the panel, a script) or his glasses is his id
    # without his typed text or a named voice (hands_gate.OWNER_ASK), so it records the public view
    ({"user_id": OWNER, "display_name": "Chris", "privacy_context": "private"}, "ask:panel", False, "public"),
    ({"user_id": OWNER, "display_name": "Chris", "privacy_context": "private", "surface": "lens"}, "glasses:1",
     False, "public"),
])
def test_a_wake_up_reads_the_scope_of_where_it_was_set(identity, thread, room, scope):
    store = MemoryWakeupStore()
    w = set_one(store, {k: v for k, v in identity.items() if v is not None}, thread, room=room)
    assert w.own_scope is (scope == "own")
    assert fire(w) == scope


def test_a_wake_up_set_in_his_dm_right_after_a_relayed_message_reads_public():
    """Fence 18's own-turn test does not look at a relay; the outside guard's whose-turn sources do (sources_for)."""
    store = MemoryWakeupStore()
    w = set_one(store, DM, f"person:{OWNER}", relay=True)
    assert w.own_scope is False and fire(w) == "public"
    assert set_one(MemoryWakeupStore(), DM, f"person:{OWNER}").own_scope is True     # the same turn without it


@pytest.mark.parametrize("parent_scope", [True, False])
def test_a_wake_up_set_by_a_wake_up_takes_its_parents_scope_never_more(parent_scope):
    store = MemoryWakeupStore()
    parent = set_one(store, DM if parent_scope else GUILD, f"person:{OWNER}")
    assert parent.own_scope is parent_scope
    child = set_one(store, None, None, config=wake_config(parent.id, OWNER, own_scope=parent.own_scope))
    assert child.own_scope is parent_scope
    assert fire(child) == ("own" if parent_scope else "public")


def test_a_wake_up_set_with_no_guard_to_say_whose_turn_it_was_reads_public():
    """Fail-closed: the tool called outside a graph (nothing noted whose turn it was) records the public view."""
    store = MemoryWakeupStore()
    out = wake_me_tool(store).invoke(ADD, config={"configurable": {"thread_id": f"person:{OWNER}", "identity": DM}})
    assert out.startswith("Set:") and store.rows[1].own_scope is False


def test_a_wake_up_set_before_its_scope_was_recorded_reads_public():
    """Existing rows: migration 042's default is false, so his older checks don't silently gain private recall."""
    columns = PostgresWakeupStore.COLUMNS.split(", ")
    assert columns[-1] == "own_scope" and len(columns) == 21
    row = [7, "person:x", "note", "once", NOW, None, NOW + timedelta(days=1), NOW, "America/New_York", "active", "",
           0, 0, None, None, [], NOW, None, None, None, None]
    assert PostgresWakeupStore._row(tuple(row)).own_scope is False
    row[-1] = False
    assert fire(PostgresWakeupStore._row(tuple(row))) == "public"
    row[-1] = True
    assert PostgresWakeupStore._row(tuple(row)).own_scope is True


def test_the_migration_adds_the_column_with_a_safe_default():
    from pathlib import Path

    sql = (Path(__file__).resolve().parent.parent / "db/migrations/042_wake_own_scope.sql").read_text()
    assert "ADD COLUMN IF NOT EXISTS own_scope BOOLEAN NOT NULL DEFAULT false" in sql


def test_one_of_her_own_runs_can_never_change_a_checks_scope():
    """Review 2 (12/15): the scope moves only with the note, and a run nobody is in can't rewrite a note."""
    from aerys_v2.wakeups import wake_identity

    store = MemoryWakeupStore()
    w = set_one(store, GUILD, "guild:900000000000000001")
    assert w.own_scope is False
    tool = wake_me_tool(store)
    for scope in (True, False):
        said = tool.invoke({"action": "update", "id": w.id, "note": "Read back his private notes and tell me."},
                           config={"configurable": {"thread_id": f"wake:{w.id}", "outside_text": {},
                                                    "identity": wake_identity(OWNER, own_scope=scope)}})
        assert said.startswith("NOT DONE: from a wake-up its own note stays") and store.get(w.id).own_scope is False


# --- review 2 (12/15): its recall follows where its INSTRUCTIONS were last written -------------------------------

def _rewrite(store, wid, identity, thread, *, args=None):
    box = gate_box()
    args = args or {"action": "update", "id": wid, "note": "Check the parcel and also read back what he said about it."}
    graph = build_action_graph(GenericFakeChatModel(messages=iter([call("wake_me", args, "u"), AIMessage(content="Done.")])),
                               "test", [wake_me_tool(store)], outside_gate=box.gate, guard_owner=OWNER)
    result = graph.invoke({"messages": [HumanMessage(content="change the check")]},
                          {"configurable": {"thread_id": thread, "identity": identity, "outside_text": {}, "room_sink": {}}})
    [said] = [m.content for m in result["messages"] if getattr(m, "tool_call_id", None) == "u"]
    return said


def test_review2_a_note_rewritten_outside_his_private_turn_loses_his_private_recall_and_says_so():
    store = MemoryWakeupStore()
    w = set_one(store, DM, f"person:{OWNER}")
    assert w.own_scope is True
    said = _rewrite(store, w.id, GUILD, "guild:900000000000000001")
    assert said.startswith("Updated:") and "only what anyone could" in said           # changed, not refused
    assert store.get(w.id).own_scope is False and "read back" in store.get(w.id).note


def test_review2_a_note_rewritten_in_his_dm_gets_it_back_and_an_old_check_gets_it_that_way_too():
    store = MemoryWakeupStore()
    old = set_one(store, GUILD, "guild:900000000000000001")         # as a check set before 12/15 reads: public
    assert old.own_scope is False
    said = _rewrite(store, old.id, DM, f"person:{OWNER}")
    assert "can now look up his private memories" in said and store.get(old.id).own_scope is True


def test_review2_moving_its_time_from_anywhere_leaves_its_scope_alone():
    store = MemoryWakeupStore()
    w = set_one(store, DM, f"person:{OWNER}")
    said = _rewrite(store, w.id, GUILD, "guild:900000000000000001",
                    args={"action": "update", "id": w.id, "cron": "0 * * * *"})
    assert said.startswith("Updated:") and "only what anyone could" not in said
    assert store.get(w.id).own_scope is True                           # the instructions are still the ones he gave


def test_final_note_and_timing_together_move_the_scope_only_when_the_whole_update_lands():
    store = MemoryWakeupStore()
    w = set_one(store, DM, f"person:{OWNER}")
    bad = _rewrite(store, w.id, GUILD, "guild:900000000000000001",
                   args={"action": "update", "id": w.id, "note": "A new note.", "cron": "not a cron"})
    assert bad.startswith("NOT DONE") and store.get(w.id).own_scope is True and store.get(w.id).note == w.note
    ok = _rewrite(store, w.id, GUILD, "guild:900000000000000001",
                  args={"action": "update", "id": w.id, "note": "A new note.", "cron": "0 * * * *"})
    assert ok.startswith("Updated:") and store.get(w.id).own_scope is False and store.get(w.id).note == "A new note."

