"""#330, the last layer (Chris 12/20: "Aerys herself under the LangChain watch mode could determine not to respond if it
doesnt make sense"). On a turn the room's no-wake-word path let in, she may answer with the quiet marker: nothing is
spoken, nothing lands in her thread, no mic reopens, no follow-up window opens, and the receipt keeps no words. A
wake-word, typed or lens turn never gets the option. Placeholder ids and text only."""

from __future__ import annotations

import json

from aerys_v2 import factory
import aerys_v2.service as service
from aerys_v2.ambient import AMBIENT_QUIET_MARKER, QUIET_MARKER, chose_quiet, without_quiet
from aerys_v2.factory import AMBIENT_QUIET_OVERLAY, build_graph
from aerys_v2.service import VOICE_STREAM_SINK, ask
from test_330_ambient import Door
from test_action_orchestration import CHRIS, chat_router, fake_model, wait_until
from test_lens_surface import action_system
from test_voice_stream import ScriptedLoop

HEARD = "and then the guy at the counter said twelve"
QUIET_HEAD = AMBIENT_QUIET_OVERLAY[:50]


def turn(monkeypatch, loop, *, ambient=True, sink=True, handoff_s=5.0, thread="voice:quiet"):
    monkeypatch.setattr(service, "VOICE_HANDOFF_S", handoff_s)
    graph = build_graph(fake_model("never spoken"), soul="s")
    followups, turns, said = [], [], []
    identity = {**CHRIS, "device_id": "dev-office", "voice": True}
    if ambient:
        identity["ambient"] = True
    token = VOICE_STREAM_SINK.set(said.append) if sink else None
    try:
        out = ask(graph, HEARD, identity=identity, thread_id=thread, router=chat_router, action_graph=loop,
                  followup_router=lambda text, device: followups.append((text, device)), record_turn=turns.append)
    finally:
        if token is not None:
            VOICE_STREAM_SINK.reset(token)
    msgs = graph.get_state({"configurable": {"thread_id": thread}}).values.get("messages", [])
    return out, said, followups, turns, msgs


# ---- the marker ----------------------------------------------------------------------------------------------------

def test_the_marker_counts_only_at_the_start_and_after_her_tags():
    assert chose_quiet(QUIET_MARKER) and chose_quiet(" [softly] <<quiet>>") and chose_quiet("<<QUIET>>.")
    assert not chose_quiet("Sure. <<QUIET>>") and not chose_quiet("[quietly] Okay.") and not chose_quiet("")
    assert without_quiet("Okay <<QUIET>> then.") == "Okay  then."


# ---- the instruction ------------------------------------------------------------------------------------------------

def test_only_an_ambient_voice_turn_is_told_it_may_stay_quiet():
    base = {"user_id": "owner-1", "display_name": "Chris", "voice": True}
    assert QUIET_HEAD in action_system({**base, "ambient": True})
    assert QUIET_HEAD not in action_system(base)                                    # a wake-word turn
    assert QUIET_HEAD not in action_system({"user_id": "owner-1", "display_name": "Chris", "ambient": True})  # typed
    assert QUIET_HEAD not in action_system({**base, "ambient": True, "surface": "lens"})
    assert QUIET_MARKER in AMBIENT_QUIET_OVERLAY


def test_the_instruction_follows_the_voice_styling():
    system = action_system({"user_id": "owner-1", "display_name": "Chris", "voice": True, "ambient": True})
    assert system.index(QUIET_HEAD) > system.index(factory.VOICE_BANTER_OVERLAY[:40])


# ---- the turn -------------------------------------------------------------------------------------------------------

def test_quiet_streamed_turn_says_nothing_keeps_nothing_and_leaves_a_wordless_receipt(monkeypatch):
    out, said, followups, turns, msgs = turn(monkeypatch, ScriptedLoop([(QUIET_MARKER, None, None)]))
    assert out == "" and said == [] and followups == [] and msgs == []
    assert AMBIENT_QUIET_MARKER in (turns[-1].get("degraded") or [])
    assert HEARD not in json.dumps(turns[-1], default=str)
    assert turns[-1]["emitted_reply"] == "" and turns[-1]["raw_reply"] == ""


def test_quiet_after_her_tag_is_held_and_never_spoken(monkeypatch):
    out, said, *_ , msgs = turn(monkeypatch, ScriptedLoop([("[softly] <<QUIET>>", None, None)]))
    assert out == "" and said == [] and msgs == []


def test_quiet_without_a_stream_is_the_same(monkeypatch):
    out, said, followups, turns, msgs = turn(monkeypatch, ScriptedLoop([(QUIET_MARKER, None, None)]), sink=False)
    assert out == "" and msgs == [] and AMBIENT_QUIET_MARKER in (turns[-1].get("degraded") or [])


def test_an_answer_on_an_ambient_turn_is_an_ordinary_turn(monkeypatch):
    text = "[warmly] Twelve sounds right. Want me to note it?"
    out, said, followups, turns, msgs = turn(monkeypatch, ScriptedLoop([(text, None, None)]))
    assert out == text and "".join(said) == text and [m.content for m in msgs] == [HEARD, text]
    assert AMBIENT_QUIET_MARKER not in (turns[-1].get("degraded") or [])


def test_a_stray_marker_mid_reply_is_never_said(monkeypatch):
    out, said, *_ = turn(monkeypatch, ScriptedLoop([("Okay. <<QUIET>> Got it.", None, None)]))
    assert "<<" not in "".join(said) and "<<" not in out and "Got it." in out


def test_a_stray_marker_without_a_stream_is_never_said(monkeypatch):
    out, *_ = turn(monkeypatch, ScriptedLoop([("Okay. <<QUIET>> Got it.", None, None)]), sink=False)
    assert "<<" not in out and "Got it." in out


def test_a_wake_word_turn_never_goes_quiet(monkeypatch):
    out, said, followups, turns, msgs = turn(monkeypatch, ScriptedLoop([(QUIET_MARKER, None, None)]), ambient=False)
    assert out != "" and len(msgs) == 2
    assert AMBIENT_QUIET_MARKER not in (turns[-1].get("degraded") or [])


def test_quiet_after_the_short_line_says_no_follow_up(monkeypatch):
    loop = ScriptedLoop([(QUIET_MARKER, None, None)], before=0.5)
    out, said, followups, turns, msgs = turn(monkeypatch, loop, handoff_s=0.15, thread="voice:quiet-late")
    assert out in service.VOICE_HANDOFF_LINES
    assert wait_until(lambda: any(AMBIENT_QUIET_MARKER in (t.get("degraded") or []) for t in turns))
    assert followups == []
    graph_turn = turns[-1]
    assert HEARD not in json.dumps(graph_turn, default=str) and graph_turn["emitted_reply"] == out


# ---- the door -------------------------------------------------------------------------------------------------------

def test_the_door_marks_a_let_in_room_turn_and_only_that():
    d = Door(p=0.9)
    d.say("what's the weather tomorrow")
    assert d.asked[-1][1].get("ambient") is True
    d.say("what's the weather tomorrow", ambient=False)
    assert "ambient" not in d.asked[-1][1]


def test_his_voice_calling_her_by_name_in_the_room_is_marked_too():
    d = Door(p=0.0)
    d.say("Aerys what's the weather tomorrow")
    assert d.asked and d.asked[-1][1].get("ambient") is True


def test_when_she_stays_quiet_no_mic_and_no_follow_up_window():
    d = Door(p=0.9, reply="")
    r = d.say("what's the weather tomorrow")
    assert r.json() == {**r.json(), "reply": "", "keep_listening": False}
    assert d.gate.last_reply("office-device")[0] is False
