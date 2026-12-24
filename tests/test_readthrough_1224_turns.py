"""What the read-through of 12/24 found in her turns and her prompt."""
import json
import time

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from aerys_v2 import ambient, already_told, house_room, images, service, skills, spoken
from aerys_v2.channels import vision_ladder
from aerys_v2.factory import build_graph
from aerys_v2.oauth_model import _flatten
from aerys_v2.router import RouteDecision
from tests_support_1224 import CHRIS, SENT, Loop, thread, wait_for


@pytest.fixture
def graph():
    from test_turns import fake_model

    return build_graph(fake_model("unused"), soul="s")


URL = "https://cdn.discordapp.com/attachments/1/2/p.png"
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20


def test_her_soul_reaches_the_plan_as_text_through_the_real_skills_layer():
    from deepagents.middleware._utils import append_to_system_message

    soul = 'I\'m Aerys.\n\nLine two, "warm".\n- a rule'
    out = _flatten([append_to_system_message(SystemMessage(content=soul), "\n\nskills\ntext"), HumanMessage(content="hi")])
    assert soul in out and "skills\ntext" in out
    assert "{'type'" not in out and "\\n" not in out


# ---- a failure after something already ran ----------------------------------------------------------------

def test_a_typed_action_that_breaks_after_a_send_says_so_and_stays_in_the_thread(graph):
    rows = []
    out = service.ask(graph, "send Sam: on my way", identity={**CHRIS, "platform": "discord", "channel_kind": "guild"},
                      thread_id="t:1", router=lambda _t: RouteDecision(route="action", ack=""),
                      action_graph=Loop([SENT, RuntimeError("You've hit your session limit · resets 7:10pm (UTC)")]),
                      record_turn=rows.append)
    assert "this went through" in out and "2:10" in out
    assert [m.content for m in thread(graph, "t:1")] == ["send Sam: on my way", out]
    wait_for(lambda: rows)
    assert "send_message" in json.dumps(rows[-1]["tool_calls"], default=str)


def test_a_typed_action_that_breaks_before_anything_ran_is_raised_as_before(graph):
    with pytest.raises(RuntimeError):
        service.ask(graph, "send Sam: on my way", identity=CHRIS, thread_id="t:2",
                    router=lambda _t: RouteDecision(route="action", ack=""), action_graph=Loop([RuntimeError("boom")]))


def voice(graph, text, loop, *, tid="v:1", route="action", said=None, **ident):
    said = [] if said is None else said
    out = service.ask(graph, text, identity={**CHRIS, "voice": True, "device_id": "office", **ident}, thread_id=tid,
                      router=lambda _t: RouteDecision(route=route, ack="On it."), action_graph=loop,
                      followup_router=lambda t, d: said.append(t), activity_registry={}, confirm_writes=True)
    return out, said


def test_a_voice_action_never_reads_out_the_raw_error(graph):
    _, said = voice(graph, "text Sam", Loop([SENT, RuntimeError("exit 1, http://10.0.0.9:5432 refused")]))
    wait_for(lambda: said)
    assert "10.0.0.9" not in said[0] and "this went through" in said[0]


def test_an_act_whose_answer_is_unknown_is_still_named():
    line = service._one_loop_with_evidence("It broke.", [{"name": "new_tool", "done": frozenset(), "kinds": {"other"}, "outcome": "unconfirmed"},
                                                          {"name": "web_search", "done": frozenset(), "kinds": {"read"}, "outcome": "unconfirmed"}])
    assert "new tool" in line and "can't tell" in line and "web" not in line


# ---- her real answer comes as a follow-up -------------------------------------------------------------------

def test_a_follow_up_opens_the_window_and_is_her_last_word(graph):
    gate = ambient.AmbientGate(lambda heard, said, _r: 0.2)
    ambient.on_follow_up(gate.replied)
    try:
        _, said = voice(graph, "is it going to rain?", Loop([SENT, "[warmly] Rain after six. Want the umbrella by the door?"]), tid="v:2")
        wait_for(lambda: gate.last_reply("office")[1])
        recent, words = gate.last_reply("office")
        assert recent and words == "Rain after six. Want the umbrella by the door?"
        assert gate.judge("office", "yes please").answer
    finally:
        ambient.on_follow_up(None)


def test_a_follow_up_still_being_spoken_after_90_seconds_was_said():
    def slow(text, device):
        raise httpx.ReadTimeout("still talking")

    def broken(text, device):
        raise httpx.ConnectError("away")
    assert service._deliver_followup("x", "office", slow, None, None) == service.FOLLOWUP_SENT
    assert service._deliver_followup("x", "office", broken, None, None) == service.FOLLOWUP_FAILED


def test_told_already_reads_what_he_heard_after_the_first_line():
    assert "raw_reply" in already_told.REPLIES_SQL and "followup_unsaid_" in already_told.REPLIES_SQL


# ---- the room --------------------------------------------------------------------------------------------------

def test_room_talk_she_looked_up_before_staying_quiet_keeps_no_words(graph):
    look = (AIMessage(content="", tool_calls=[{"id": "s1", "name": "search_memory", "args": {"query": "bank"}}]),
            ToolMessage(content="nothing", name="search_memory", tool_call_id="s1"))
    out, said = voice(graph, "babe, did you call the bank", Loop([look, ambient.QUIET_MARKER]), tid="v:3", route="chat", ambient=True)
    time.sleep(0.2)
    assert not said and "bank" not in " ".join(str(m.content) for m in thread(graph, "v:3"))


def test_a_never_mind_said_to_someone_else_is_not_kept(graph):
    for i, (tid, ident, kept) in enumerate((("v:4", {}, True), ("v:5", {"ambient": True}, False))):
        service.ask(graph, "never mind", identity={**CHRIS, "voice": True, "device_id": "office", **ident}, thread_id=tid,
                    router=lambda _t: RouteDecision(route="chat", ack="", cancelled=True), action_graph=Loop(["no"]),
                    activity_registry={})
        assert bool(thread(graph, tid)) is kept


def test_her_own_lines_in_the_room_are_whole():
    recipe = "Step one. " * 60 + "Step four, add the salt."
    row = ("kitchen", "Chris", "p1", "voice", "what's the recipe?", recipe, [], None)
    out = house_room.format_house_room([row], lambda d: d, {"p1": "Chris"})
    assert "add the salt" in out


def test_no_whisper_leaves_the_speaker(graph):
    out, _ = voice(graph, "hey", Loop(["[softly] Hey. [quietly] It's late."]), tid="v:6", route="chat")
    assert out == "Hey. It's late."
    assert spoken.drop_whisper_tags("[softly] Hey there. ") == "Hey there. "


# ---- her prompt ------------------------------------------------------------------------------------------------

def test_the_honesty_correction_never_takes_his_photo_away():
    from aerys_v2.turns import ACTION_NO_TOOL_CORRECTION

    prompt = [HumanMessage(content=f"find where to buy this {URL}"), AIMessage(content="Sure."),
              HumanMessage(content=ACTION_NO_TOOL_CORRECTION)]
    out = images.inline_current_images(prompt, fetch=lambda u: ("image/png", PNG))
    assert any(isinstance(b, dict) and b.get("type") == "image" for b in out[0].content)
    assert out[2].content == ACTION_NO_TOOL_CORRECTION


def test_a_cut_picture_description_says_so():
    whole = {"choices": [{"message": {"content": "a page"}, "finish_reason": "stop"}]}
    cut = {"choices": [{"message": {"content": "a page"}, "finish_reason": "length"}]}
    assert vision_ladder.extract_description(whole) == "a page"
    assert "cut off here" in vision_ladder.extract_description(cut)


@pytest.mark.parametrize("line", ["Print a 3D model on the X1", "How to handle sick/well days", "MapTap game, e.g. daily puzzle",
                                  "Use when he asks about his 7:30 alarm"])
def test_an_ordinary_skill_description_is_fine(line):
    skills.validate_skill("a-skill", f"---\nname: a-skill\ndescription: {json.dumps(line)}\n---\nbody")


@pytest.mark.parametrize("line", ["Turn on light.office", "mail someone@example.com", "id 11111111-1111-1111-1111-111111111111", "one\ntwo"])
def test_a_real_id_stays_out_and_is_named(line):
    with pytest.raises(ValueError):
        skills.validate_skill("a-skill", f"---\nname: a-skill\ndescription: {json.dumps(line)}\n---\nbody")


def test_she_may_ask_only_where_the_mic_reopens():
    class Router:
        def __call__(self, *a):
            return None

        def reopens(self, device):
            return device == "office"
    cfg = {"configurable": {"x": 1}}
    assert service._with_mic(cfg, Router(), "office")["configurable"]["mic_reopens"] is True
    assert service._with_mic(cfg, Router(), "phone") is cfg and service._with_mic(cfg, lambda *a: None, "office") is cfg
