"""#330, the last layer (Chris 12/20: "Aerys herself under the LangChain watch mode could determine not to respond if it
doesnt make sense"). On a turn the room's no-wake-word path let in, she may answer with the quiet marker: nothing is
spoken, nothing lands in her thread, no mic reopens, no follow-up window opens, and the receipt keeps no words. A
wake-word, typed or lens turn never gets the option. Placeholder ids and text only."""

from __future__ import annotations

import json

from aerys_v2 import factory
import aerys_v2.service as service
from aerys_v2.ambient import AMBIENT_QUIET_MARKER, QUIET_ACTED_REPLY, QUIET_MARKER, chose_quiet, without_quiet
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


def test_which_memories_the_rooms_words_matched_is_not_kept_either(monkeypatch):
    """#324: by voice his words find memories before she decides whether they were for her."""
    from aerys_v2.services.context import note_recalled

    class Recalls(ScriptedLoop):
        def _play(self, messages):
            note_recalled(["mem-1"])
            yield from super()._play(messages)

    monkeypatch.setattr(factory, "_OWNER_ID", CHRIS["user_id"])        # what she saw is kept for the owner's turns only
    *_, turns, _msgs = turn(monkeypatch, Recalls([(QUIET_MARKER, None, None)]), sink=False)
    assert AMBIENT_QUIET_MARKER in turns[-1]["degraded"] and "mem-1" not in json.dumps(turns[-1], default=str)
    *_, turns, _msgs = turn(monkeypatch, Recalls([("Twelve it is.", None, None)]), sink=False, thread="voice:quiet-2")
    assert "mem-1" in json.dumps(turns[-1], default=str), "a turn that was hers keeps them"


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


def test_quiet_after_the_short_line_says_no_follow_up_and_takes_the_words_back_out(monkeypatch):
    loop = ScriptedLoop([(QUIET_MARKER, None, None)], before=0.5)
    monkeypatch.setattr(service, "VOICE_HANDOFF_S", 0.15)
    graph = build_graph(fake_model("never spoken"), soul="s")
    followups, turns = [], []
    out = ask(graph, HEARD, identity={**CHRIS, "device_id": "dev-office", "voice": True, "ambient": True},
              thread_id="voice:quiet-late", router=chat_router, action_graph=loop,
              followup_router=lambda text, device: followups.append((text, device)), record_turn=turns.append)
    assert out in service.VOICE_HANDOFF_LINES
    assert wait_until(lambda: any(AMBIENT_QUIET_MARKER in (t.get("degraded") or []) for t in turns))
    assert followups == []
    assert HEARD not in json.dumps(turns[-1], default=str) and turns[-1]["emitted_reply"] == out
    msgs = graph.get_state({"configurable": {"thread_id": "voice:quiet-late"}}).values.get("messages", [])
    assert all(HEARD not in str(m.content) for m in msgs), "the room's words come back out of her thread"


def test_a_stray_marker_after_the_short_line_is_never_said(monkeypatch):
    loop = ScriptedLoop([("Oh, that was for someone else. <<QUIET>>", None, None)], before=0.5)
    out, said, followups, turns, msgs = turn(monkeypatch, loop, handoff_s=0.15, thread="voice:stray-late",
                                             sink=False)
    assert wait_until(lambda: followups)
    assert "<<" not in followups[0][0] and "someone else" in followups[0][0]


TOOL = [{"name": "remember", "args": {}, "id": "t1", "type": "tool_call"}]


def test_quiet_after_a_tool_ran_says_nothing_but_keeps_what_she_did(monkeypatch):
    loop = ScriptedLoop([("", TOOL, "kept"), (QUIET_MARKER, None, None)])
    out, said, followups, turns, msgs = turn(monkeypatch, loop, thread="voice:acted")
    assert out == "" and said == [] and followups == []
    assert [m.content for m in msgs] == [HEARD, QUIET_ACTED_REPLY]
    assert turns[-1].get("tool_calls") or "remember" in json.dumps(turns[-1], default=str)


def test_quiet_on_the_retry_after_a_bounced_claim_is_still_quiet(monkeypatch):
    from test_voice_stream import CLAIM
    loop = ScriptedLoop([(CLAIM, None, None)], [("<<QUIET>> Sorry, not for me.", None, None)])
    out, said, followups, turns, msgs = turn(monkeypatch, loop, thread="voice:bounce-quiet")
    assert out == "" and said == [] and msgs == []


def test_a_tag_alone_on_its_line_before_the_marker_is_never_sent(monkeypatch):
    out, said, *_ , msgs = turn(monkeypatch, ScriptedLoop([("[softly]\n<<QUIET>>", None, None)]))
    assert out == "" and said == [] and msgs == []


def test_an_answer_after_a_tag_alone_on_its_line_is_still_said_whole(monkeypatch):
    text = "[warmly]\nTwelve sounds right."
    out, said, *_ = turn(monkeypatch, ScriptedLoop([(text, None, None)]))
    assert "Twelve sounds right." in out and "".join(said).strip() == out.strip()


def action_pass_system(ack, **identity):
    from langchain_core.messages import AIMessage, HumanMessage
    from aerys_v2.factory import build_action_graph

    class Model:
        systems = []

        def invoke(self, messages, **kw):
            self.systems.append(str(messages[0].content))
            return AIMessage(content="done")

    model = Model()
    model.systems = []
    build_action_graph(model, "SOUL", tools=[]).invoke(
        {"messages": [HumanMessage(content="lamp off")]},
        {"configurable": {"thread_id": "t", "spoken_ack": ack, "specialist": True,
                          "identity": {"user_id": "owner-1", "display_name": "Chris", "voice": True, **identity}}})
    return model.systems[0]


def test_an_action_pass_on_a_room_line_may_stay_quiet_in_its_own_words():
    """12/22: three times in two days a room line was taken for a command, and her only way out was to ask about it."""
    for ack in ("", "On it."):
        system = action_pass_system(ack, ambient=True)
        assert factory.AMBIENT_QUIET_ACTION_OVERLAY in system and AMBIENT_QUIET_OVERLAY not in system
        assert "<<QUIET>>" not in action_pass_system(ack), "a wake-word command has no such choice"
        assert "<<QUIET>>" not in action_pass_system(ack, ambient=True, surface="lens")


def test_the_do_nothing_tool_passes_her_choice_on():
    from aerys_v2.tools.no_action import build_no_action_tool
    tool = build_no_action_tool()
    assert QUIET_MARKER in tool.invoke({"reason": "<<QUIET>>"}) and "Tell the user" not in tool.invoke({"reason": "<<quiet>>"})
    assert "Which lamp?" in tool.invoke({"reason": "Which lamp?"})


def action_turn(monkeypatch, *replies, ambient=True, tool="no_action", thread="voice:quiet-act", think=0.0, work=0.0,
                lead_s=5.0):
    """One turn the router took for a command, through the real loop: THINK before her first pass answers, WORK inside the tool."""
    import time
    from langchain_core.messages import AIMessage
    from langchain_core.tools import StructuredTool
    from test_action_orchestration import action_router
    from aerys_v2.factory import build_action_graph

    def do(**kw):
        time.sleep(work)
        return "ok"

    class Model:
        passes = 0

        def invoke(self, messages, **kw):
            self.passes += 1
            if self.passes == 1:
                time.sleep(think)
                return AIMessage(content="", tool_calls=[{"name": tool, "args": {}, "id": "t1", "type": "tool_call"}])
            return AIMessage(content=replies[0])

    monkeypatch.setattr(service, "AMBIENT_LEAD_S", lead_s)
    graph = build_graph(fake_model("never spoken"), soul="s")
    loop = build_action_graph(Model(), soul="s", tools=[StructuredTool.from_function(do, name=tool, description="d")])
    followups, turns = [], []
    identity = {**CHRIS, "device_id": "dev-office", "voice": True, **({"ambient": True} if ambient else {})}
    began = time.monotonic()
    out = ask(graph, HEARD, identity=identity, thread_id=thread, router=action_router, action_graph=loop,
              followup_router=lambda text, device: followups.append((text, device)), record_turn=turns.append)
    took = time.monotonic() - began
    wait_until(lambda: turns)
    return out, followups, turns, graph.get_state({"configurable": {"thread_id": thread}}).values.get("messages", []), took


ACK = "[warmly] Getting that light for you"


def test_the_short_line_waits_for_her_own_judgment(monkeypatch):
    """Chris 12/22: "one second is valuable for long replies but if there is no judge before then thats kinda silly"."""
    out, followups, turns, _, took = action_turn(monkeypatch, "It's off.", tool="home_control", think=.4, work=1.0)
    assert out == ACK and .4 <= took < 1.0, "said once she reaches for a tool, not after it is done"
    assert [f[0] for f in followups] == ["It's off."] and turns[-1]["emitted_reply"] == ACK


def test_looking_in_her_own_memory_is_still_judging(monkeypatch):
    """12/22, her real model: she searched her memory for a stranger's sentence, then let it pass; no line should go out."""
    out, followups, _, _, _ = action_turn(monkeypatch, "It was the blue one.", tool="search_memory", work=.3)
    assert out == "" and [f[0] for f in followups] == ["It was the blue one."]


def test_a_wake_word_command_hears_the_short_line_at_once(monkeypatch):
    out, _, _, _, took = action_turn(monkeypatch, "It's off.", tool="home_control", think=.6, ambient=False)
    assert out == ACK and took < .5


def test_she_never_leaves_him_waiting_past_the_limit(monkeypatch):
    out, _, turns, _, took = action_turn(monkeypatch, "It's off.", tool="home_control", think=1.0, lead_s=.3)
    assert out == ACK and took < .9 and turns[-1]["emitted_reply"] == ACK


def test_quiet_that_comes_after_the_limit_still_says_nothing_more(monkeypatch):
    out, followups, turns, msgs, _ = action_turn(monkeypatch, "<<QUIET>>", think=.8, lead_s=.2)
    assert out == ACK and followups == [] and msgs == [] and turns[-1]["emitted_reply"] == ACK


def test_quiet_on_an_action_turn_says_nothing_more_and_keeps_no_words(monkeypatch):
    out, followups, turns, msgs, _ = action_turn(monkeypatch, "[softly] <<QUIET>>")
    assert out == "" and followups == [], "not even the short line"
    assert msgs == [] and HEARD not in json.dumps(turns[-1], default=str)
    assert AMBIENT_QUIET_MARKER in turns[-1]["degraded"] and turns[-1]["emitted_reply"] == out


def test_a_look_in_her_memory_before_staying_quiet_keeps_no_words_either(monkeypatch):
    out, followups, turns, msgs, _ = action_turn(monkeypatch, "<<QUIET>>", tool="search_memory")
    assert out == "" and followups == [] and msgs == [] and HEARD not in json.dumps(turns[-1], default=str)


def test_quiet_after_she_did_something_keeps_the_record_and_says_nothing(monkeypatch):
    _, followups, turns, msgs, _ = action_turn(monkeypatch, "<<QUIET>>", tool="home_control")
    assert followups == [] and msgs[-1].content == QUIET_ACTED_REPLY and len(msgs) == 2
    assert turns[-1]["raw_reply"] == QUIET_ACTED_REPLY and AMBIENT_QUIET_MARKER not in (turns[-1].get("degraded") or [])


def test_a_question_she_really_has_is_still_asked(monkeypatch):
    out, followups, turns, msgs, _ = action_turn(monkeypatch, "Which lamp do you mean?")
    assert out == "", "her question is the first thing he hears"
    assert [f[0] for f in followups] == ["Which lamp do you mean?"] and len(msgs) == 2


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


def test_she_is_told_a_bare_name_may_be_the_speech_to_text_guessing():
    # Chris 12/20 17:49: her choice, not a filter: the note says it, she decides.
    assert "your own name and nothing else" in AMBIENT_QUIET_OVERLAY
    system = action_system({"user_id": "owner-1", "display_name": "Chris", "voice": True, "ambient": True})
    assert "guessed your name from a noise" in system
