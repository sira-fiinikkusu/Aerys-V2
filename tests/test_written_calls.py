"""A tool call typed out as text never reaches him, and one in her history isn't shown back (12/21 20:15)."""
from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from aerys_v2.factory import _untag_own_replies
from aerys_v2.service import _reply_text
from aerys_v2.written_calls import NO_WORDS, WRITTEN_CALL_MARKER, has_written_call, strip_written_calls

LEAK = ('<invoke name="start_async_task">\n<parameter name="subagent_type">home</parameter>\n'
        '<parameter name="description">Compare three `mmWave` sensors <b>now</b>.</parameter>\n</invoke>')


@pytest.mark.parametrize("text, left", [
    (LEAK, ""),
    ("On it.\n\n" + LEAK, "On it."),
    (LEAK + "\nIt's running.", "It's running."),
    (LEAK[:90], ""),                                                          # cut off before its end
    ("<function_calls>\n" + LEAK + "\n</function_calls>", ""),
    (LEAK.replace("<invoke", "<x:invoke").replace("</invoke", "</x:invoke"), ""),
    ("One.\n" + LEAK + "\nTwo.\n" + LEAK + "\nThree.", "One.\n\nTwo.\n\nThree."),
    (LEAK.replace("\n</invoke>", "") + "\nIt's running.", "It's running."),      # never closed: her words stay
    (LEAK.replace("</parameter>\n</invoke>", "</invoke>") + "\nIt's running.", "It's running."),
    ("A call opens with `<invoke name=\"x\">`.\n" + LEAK, "A call opens with `<invoke name=\"x\">`."),
    ("On it. " + LEAK, "On it."),
    ('<invoke name="look">{"at": "<b>"}</invoke>\nDone.', "Done."),
    ('<invoke name="look"></invoke>', ""),
    ('On it.\n<invoke name="lo', "On it."), ("On it.\n<invoke", "On it."), ("<function_calls>\n", ""),
    ('<invoke name="look">', ""), ('<invoke name="look">\n<parameter name="a', ""),
    ("<function_calls>\n" + LEAK + "\n" + LEAK + "\n</function_calls>\nHi.", "Hi."),
])
def test_a_typed_out_call_goes_whole(text, left):
    assert strip_written_calls(text) == left and has_written_call(text)


@pytest.mark.parametrize("text", [
    "", "Plain words.", "I invoke the old gods, 3 < 4.", "The <invoke> tag starts a call, and then more words.",
    "It looks like `<invoke name=\"x\">` in the log.", "Here's the shape:\n```xml\n" + LEAK + "\n```\nThat's all.",
    'I typed <invoke name="start_async_task"> as words, sorry. It is running now.',
    "The tag is called <invoke name=\"x\">", "It opens with <function_calls> and then names the tool."])
def test_words_about_one_stay(text):
    assert strip_written_calls(text) is text


def test_only_her_messages_are_cleaned():
    assert _reply_text(AIMessage(content="On it.\n" + LEAK)) == "On it."
    assert _reply_text(HumanMessage(content=LEAK)) == LEAK


@pytest.mark.parametrize("tags", [True, False])
def test_her_history_never_shows_one_back(tags):
    his, hers = HumanMessage(content=LEAK), AIMessage(content=LEAK, id="m1")
    blocks = AIMessage(content=[{"type": "text", "text": "Yes.\n" + LEAK}])
    shown = _untag_own_replies([his, hers, blocks, AIMessage(content="[warmly] Hi.")], tags=tags)
    assert shown[0] is his and shown[1].content == NO_WORDS and shown[1].id == "m1"
    assert shown[2].content[0]["text"] == "Yes."
    assert shown[3].content == ("Hi." if tags else "[warmly] Hi.")
    assert hers.content == LEAK                                               # the kept record isn't touched


def test_a_real_call_with_no_words_keeps_its_empty_text():
    m = AIMessage(content="", tool_calls=[{"id": "1", "name": "echo", "args": {}}])
    assert _untag_own_replies([m])[0] is m


def _agent(script, log):
    pytest.importorskip("langchain.agents")
    from aerys_v2.action_loop import AgentToolModels, build_agent_action_graph
    from test_action_loop_agent import TOOLS, Rec

    conv = Rec(label="conv", script=[c if isinstance(c, AIMessage) else AIMessage(content=c) for c in script], log=log)
    return build_agent_action_graph(AgentToolModels(conv, (conv, False)), "SOUL", TOOLS)


def _again(graph):
    from test_d79_text_one_loop import dm

    return graph.reply_only([HumanMessage(content="start it")], {"configurable": {
        "thread_id": "person:o", "identity": dm(), "specialist": False, "text_one_loop": True,
        "one_loop_correction": "FIX IT", "one_loop_done": "start_async_task -> launched"}})


def test_the_words_only_pass_asks_again_for_words():
    from aerys_v2.factory import TURN_FLAGS

    log, flags = [], set()
    token = TURN_FLAGS.set(flags)
    try:
        assert _again(_agent([LEAK, "It's on my home machine."], log)).content == "It's on my home machine."
    finally:
        TURN_FLAGS.reset(token)
    assert flags == {WRITTEN_CALL_MARKER}
    assert len(log) == 2 and log[0]["messages"] == log[1]["messages"]         # the same prompt, nothing added


def test_the_words_only_pass_keeps_the_words_beside_a_call():
    log = []
    assert _again(_agent(["It's running.\n" + LEAK], log)).content == "It's running." and len(log) == 1


def test_the_words_only_pass_never_returns_a_call():
    log = []
    with pytest.raises(RuntimeError):
        _again(_agent([LEAK] * 5, log))
    assert len(log) == 3


def test_the_row_says_one_was_dropped(monkeypatch):
    from aerys_v2 import service

    built = []
    monkeypatch.setattr(service, "build_turn_row", lambda **k: built.append(k) or {})
    config = {"configurable": {"thread_id": "person:o", "identity": {}}}
    for said in (LEAK, "Hello."):
        service._fire_turn_record(lambda row: None, config, "hi", 1, messages=[AIMessage(content=said)])
    assert built[0]["extra_degraded"] == [WRITTEN_CALL_MARKER] and not built[1].get("extra_degraded")


# ---- the other places her words are read from: the voice as she writes it, and the hands' and voice's history --------

def _spoken(text, size, **kw):
    from test_voice_stream import feed, stream

    out, spoken = stream(**kw)
    feed(spoken, text, size)
    spoken.message(AIMessage(content=text))
    return out, spoken.finish(_reply_text(AIMessage(content=text)))


@pytest.mark.parametrize("size", [1, 3, 7, 4000])
@pytest.mark.parametrize("text, heard", [
    ("Sure thing. " + LEAK, "Sure thing."),
    ("Sure thing.\n<function_calls>\n" + LEAK + "\n</function_calls>\nIt will take a while. Ask me later.",
     "Sure thing.\nIt will take a while. Ask me later."),
    (LEAK, ""),
    ('You open it with <invoke name="x"> there. Then the rest.', 'You open it with <invoke name="x"> there. Then the rest.'),
])
def test_a_typed_out_call_is_never_spoken(text, heard, size):
    out, reply = _spoken(text, size)
    assert reply == heard and "".join(out).strip() == heard


def test_a_claim_after_a_typed_out_call_is_still_held():
    from test_voice_stream import CLAIM, feed, stream

    out, spoken = stream()
    text = "Sure thing. " + LEAK + "\n" + CLAIM
    feed(spoken, text)
    spoken.message(AIMessage(content=text))
    assert out == ["Sure thing. "] and spoken.holding


def test_a_first_model_cut_off_inside_a_call_says_none_of_it():
    from test_voice_stream import feed, stream

    out, spoken = stream()
    feed(spoken, "Sure thing. " + LEAK[:90], run="primary")
    feed(spoken, "Here I am again. Ok", run="lifeboat")
    assert out == ["Sure thing. ", "Here I am again. "]


@pytest.mark.parametrize("specialist, context", [(True, "full"), (True, "requests"), (False, "full")])
def test_the_hands_and_the_voice_never_see_one_either(specialist, context):
    from types import SimpleNamespace

    from aerys_v2.service import _action_history_seed

    prior = [HumanMessage(content="start it"), AIMessage(content="[warmly] On it.\n" + LEAK),
             HumanMessage(content="and?"), AIMessage(content=LEAK)]
    graph = SimpleNamespace(get_state=lambda c: SimpleNamespace(values={"messages": prior}), action_context=context)
    seed = _action_history_seed(graph, {"identity": {"privacy_context": "private"}}, "is it running?",
                                specialist=specialist)
    shown = "\n".join(str(m.content) for m in seed)
    assert "<invoke" not in shown and "is it running?" in shown
    if context == "full":
        assert "[warmly] On it." in shown and NO_WORDS in shown               # her tags are the callers' to drop
    assert prior[1].content.endswith("</invoke>")


def test_a_refused_words_only_pass_goes_to_the_lifeboat_not_around_again():
    from aerys_v2.factory import ModelRefusal

    log = []
    no = AIMessage(content=LEAK, response_metadata={"stop_reason": "refusal"})
    with pytest.raises(ModelRefusal):                                         # this graph has no lifeboat
        _again(_agent([no, "x"], log))
    assert len(log) == 1
