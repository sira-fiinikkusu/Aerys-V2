"""#147: her voice as she writes it. The bookkeeping (voice_stream.py), the turn (service.ask) and the door."""

import json
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

import aerys_v2.service as service
from aerys_v2.factory import build_graph
from aerys_v2.service import VOICE_STREAM_SINK, ask, claims_effect_done
from aerys_v2.transports.http_api import build_app
from aerys_v2.voice_stream import SpokenStream, sentence_end, stream_action_graph
from test_action_orchestration import CHRIS, chat_router, fake_model, wait_for_messages, wait_until

CLAIM = "I've turned the office light off."
assert claims_effect_done(CLAIM), "the fixture must be a sentence the turn's own check catches"


# ---- sentences ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,cut", [
    ("Hello there. And", "Hello there. "),
    ("Hello there.", None),                     # the next piece may continue it
    ("It is 3.5 inches", None),
    ("It is 3.5 inches. Next", "It is 3.5 inches. "),          # a dot inside a number never stalls the pass (r2)
    ("See example.com or U.S.A. today. Then", "See example.com or U.S.A. "),
    ("Really?! Yes", "Really?! "),
    ("He said \"go.\" Then", "He said \"go.\" "),
    ("First line\nsecond", "First line\n"),
    ("[warmly] Morning. Coffee", "[warmly] Morning. "),
    ("no end yet", None),
])
def test_where_a_sentence_ends(text, cut):
    end = sentence_end(text)
    assert (text[:end] if end is not None else None) == cut


# ---- the bookkeeping ---------------------------------------------------------------------------------------------

def stream(**kw):
    out: list[str] = []
    return out, SpokenStream(lambda piece: out.append(piece) or True, claims=claims_effect_done, **kw)


def feed(spoken: SpokenStream, text: str, size: int = 4, run: str = "r1") -> None:
    for i in range(0, len(text), size):
        spoken.chunk(AIMessageChunk(content=text[i:i + size], id=run))


def test_plain_talk_goes_out_sentence_by_sentence_and_joins_back_exactly():
    out, spoken = stream()
    text = "[warmly] Morning. It looks like rain later. Want the windows shut?"
    feed(spoken, text)
    assert out == ["[warmly] Morning. ", "It looks like rain later. "]      # the last sentence is still open
    spoken.message(AIMessage(content=text))
    assert "".join(out) == text and spoken.finish(text) == text


def test_a_claim_before_any_tool_is_held_with_everything_after_it():
    out, spoken = stream()
    text = f"Sure thing. {CLAIM} Anything else?"
    feed(spoken, text)
    spoken.message(AIMessage(content=text))
    assert out == ["Sure thing. "] and spoken.holding
    spoken.drop_held()                                                      # the check bounced it
    assert spoken.finish("ignored") == "Sure thing." and out == ["Sure thing. "]


def test_a_held_claim_the_check_lets_through_is_spoken_at_the_end():
    out, spoken = stream()
    text = f"Sure thing. {CLAIM}"
    feed(spoken, text)
    spoken.message(AIMessage(content=text))
    assert spoken.finish(text) == text and "".join(out) == text


def test_after_a_tool_ran_the_same_sentence_streams():
    out, spoken = stream()
    spoken.message(AIMessage(content="", tool_calls=[{"name": "lights", "args": {}, "id": "t1"}]))
    spoken.message(ToolMessage(content="OK: light.office off", tool_call_id="t1", name="lights"))
    feed(spoken, CLAIM + " Anything else?")
    assert out == [CLAIM + " "] and not spoken.holding


def test_words_before_a_tool_call_that_are_not_out_yet_are_dropped():
    out, spoken = stream()
    feed(spoken, "Checking the forecast")                                   # no sentence finished
    spoken.message(AIMessage(content="Checking the forecast", tool_calls=[{"name": "w", "args": {}, "id": "t1"}]))
    assert out == [] and not spoken.closed
    spoken.message(ToolMessage(content="rain", tool_call_id="t1", name="w"))
    feed(spoken, "Rain after six.", run="r2")
    spoken.message(AIMessage(content="Rain after six."))
    assert out == ["Rain after six."] and spoken.finish("Rain after six.") == "Rain after six."


def test_speaking_and_then_reaching_for_a_tool_ends_the_stream_once():
    calls = []
    out, spoken = stream(spoke_then_tool=lambda: calls.append(1))
    feed(spoken, "One moment. Let me look")
    spoken.message(AIMessage(content="One moment. Let me look", tool_calls=[{"name": "w", "args": {}, "id": "t1"}]))
    assert out == ["One moment. "] and calls == [1] and spoken.closed
    feed(spoken, "Rain after six.", run="r2")
    spoken.message(AIMessage(content="Rain after six."))
    assert out == ["One moment. "], "nothing more goes out on a stream that ended"
    assert spoken.finish("Rain after six.") == "Rain after six.", "the rest is still to be spoken, as the follow-up"


def test_a_refused_piece_closes_the_stream_and_the_reply_stays_whole():
    spoken = SpokenStream(lambda piece: False, claims=claims_effect_done)   # the short line owns this turn
    feed(spoken, "Hello there. More to say.")
    spoken.message(AIMessage(content="Hello there. More to say."))
    assert spoken.closed and spoken.said == [] and spoken.finish("Hello there. More to say.") == "Hello there. More to say."


def test_a_quiet_pass_is_not_streamed_and_the_handoff_token_is_never_spoken():
    out, spoken = stream(quiet=lambda notes: bool(notes))
    spoken.message(ToolMessage(content="OK", tool_call_id="t1", name="music"))
    feed(spoken, "Playing it now. Enjoy the long version of this reply.")
    spoken.message(AIMessage(content="x"))
    assert out == [] and spoken.finish("Playing it now.") == "Playing it now."

    out, spoken = stream(clean=lambda s: s.replace("<<HANDOFF>>", ""))
    feed(spoken, "On it. <<HANDOFF>> Back soon. ")
    spoken.message(AIMessage(content="x"))
    assert "".join(out) == "On it.  Back soon. " and "HANDOFF" not in spoken.finish("x")


def test_a_second_model_run_mid_pass_does_not_glue_words():
    out, spoken = stream()
    feed(spoken, "Half a sen", run="primary")
    feed(spoken, "Sorry, start again. Ok", run="lifeboat")
    assert out == ["Half a sen ", "Sorry, start again. "]


def test_block_content_streams_its_text_only():
    out, spoken = stream()
    spoken.chunk(AIMessageChunk(content=[{"type": "thinking", "thinking": "secret plan. "},
                                         {"type": "text", "text": "Hello there. "}], id="r"))
    spoken.chunk(AIMessageChunk(content=[{"type": "text", "text": "Next"}], id="r"))
    assert out == ["Hello there. "]


# ---- the loop's stream -------------------------------------------------------------------------------------------

class ScriptedLoop:
    """An action graph that plays passes: each pass is (text, tool_calls or None, tool result or None). Like the
    real loop, .stream gives the incoming state first, the pass's chunks, then the state with the pass in it."""

    def __init__(self, *runs, delay: float = 0.0, before: float = 0.0):
        self.runs = list(runs)          # one list of passes per invoke/stream call
        self.delay, self.before = delay, before
        self.inputs: list[list] = []

    def _play(self, messages):
        self.inputs.append(list(messages))
        state = list(messages)
        time.sleep(self.before)
        for n, (text, calls, result) in enumerate(self.runs.pop(0)):
            yield "pass", (text, f"run-{len(self.inputs)}-{n}")
            state = [*state, AIMessage(content=text, tool_calls=calls or [])]
            yield "state", state
            if calls:
                time.sleep(self.delay)
                state = [*state, ToolMessage(content=result or "ok", tool_call_id=calls[0]["id"], name=calls[0]["name"])]
                yield "state", state

    def invoke(self, inp, config):
        state = inp["messages"]
        for kind, value in self._play(inp["messages"]):
            if kind == "state":
                state = value
        return {"messages": state}

    def stream(self, inp, config, stream_mode=None):
        assert stream_mode == ["messages", "values"]
        yield "values", {"messages": list(inp["messages"])}
        for kind, value in self._play(inp["messages"]):
            if kind == "pass":
                text, run = value
                for i in range(0, len(text), 5):
                    yield "messages", (AIMessageChunk(content=text[i:i + 5], id=run), {})
            else:
                yield "values", {"messages": value}


CALL = [{"name": "weather", "args": {}, "id": "t1", "type": "tool_call"}]


def test_the_streamed_run_returns_the_state_invoke_returns():
    passes = [("", CALL, "rain at six"), ("Rain after six. Bring a coat.", None, None)]
    seed = [HumanMessage(content="old"), AIMessage(content="An old reply. Not this run."), HumanMessage(content="rain?")]
    whole = ScriptedLoop(list(passes)).invoke({"messages": seed}, {})
    out, spoken = stream()
    streamed = stream_action_graph(ScriptedLoop(list(passes)), seed, {}, spoken)
    assert [m.content for m in streamed["messages"]] == [m.content for m in whole["messages"]]
    assert "".join(out) == "Rain after six. Bring a coat." and "old reply" not in "".join(out)


# ---- the turn ----------------------------------------------------------------------------------------------------

def voice_turn(monkeypatch, loop, *, handoff_s=5.0, thread="voice:stream", said=None):
    monkeypatch.setattr(service, "VOICE_HANDOFF_S", handoff_s)
    graph = build_graph(fake_model("never spoken"), soul="s")
    followups, turns = [], []
    said = [] if said is None else said
    token = VOICE_STREAM_SINK.set(said.append)
    try:
        out = ask(graph, "is it going to rain?", identity={**CHRIS, "device_id": "dev-office", "voice": True},
                  thread_id=thread, router=chat_router, action_graph=loop,
                  followup_router=lambda text, device: followups.append((text, device)), record_turn=turns.append)
    finally:
        VOICE_STREAM_SINK.reset(token)
    return graph, out, said, followups, turns


def test_a_plain_turn_streams_and_the_thread_keeps_what_was_said(monkeypatch):
    text = "[warmly] Not until six. You have the afternoon."
    graph, out, said, followups, turns = voice_turn(monkeypatch, ScriptedLoop([(text, None, None)]))
    assert "".join(said) == text and len(said) == 2 and out == text and followups == []
    msgs = graph.get_state({"configurable": {"thread_id": "voice:stream"}}).values["messages"]
    assert [m.content for m in msgs] == ["is it going to rain?", text]
    assert turns[-1]["emitted_reply"] == text and turns[-1]["raw_reply"] == text


def test_without_a_sink_the_same_turn_is_one_whole_reply(monkeypatch):
    """The old door: nothing set, .invoke used, nothing streamed."""
    monkeypatch.setattr(service, "VOICE_HANDOFF_S", 5.0)
    loop = ScriptedLoop([("Not until six. You have the afternoon.", None, None)])
    loop.stream = None                                          # would raise if the turn tried to stream
    graph = build_graph(fake_model("never spoken"), soul="s")
    out = ask(graph, "rain?", identity={**CHRIS, "device_id": "dev-office", "voice": True}, thread_id="voice:plain",
              router=chat_router, action_graph=loop)
    assert out == "Not until six. You have the afternoon."


def test_a_bounced_claim_is_never_spoken_and_the_retry_follows(monkeypatch):
    """The claim was held, the existing check bounced it, and it is never heard. She had already said "Sure
    thing.", so when the retry reaches for the tool the stream ends there and the true answer follows once."""
    first = [(f"Sure thing. {CLAIM}", None, None)]
    retry = [("", [{"name": "lights", "args": {}, "id": "t9", "type": "tool_call"}], "OK: off"),
             ("The office light is off now.", None, None)]
    loop = ScriptedLoop(first, retry, delay=0.2)
    graph, out, said, followups, turns = voice_turn(monkeypatch, loop, thread="voice:bounce")
    assert said == ["Sure thing. "] and out == "Sure thing."
    assert wait_until(lambda: followups) and followups == [("The office light is off now.", "dev-office")]
    assert loop.inputs[1][-1].content == service.ACTION_NO_TOOL_CORRECTION     # the existing bounce, unchanged
    msgs = wait_for_messages(graph, "voice:bounce", 2)
    assert msgs[-1].content == "Sure thing. The office light is off now." and CLAIM not in msgs[-1].content


def test_a_bounced_claim_with_nothing_said_before_it_streams_the_retry(monkeypatch):
    loop = ScriptedLoop([(CLAIM, None, None)],
                        [("", [{"name": "lights", "args": {}, "id": "t9", "type": "tool_call"}], "OK: off"),
                         ("The office light is off now.", None, None)])
    graph, out, said, followups, turns = voice_turn(monkeypatch, loop, thread="voice:bounce2")
    assert "".join(said) == "The office light is off now." == out and followups == []


def test_a_claim_still_made_without_a_tool_is_spoken_once_and_marked(monkeypatch):
    loop = ScriptedLoop([(CLAIM, None, None)], [(CLAIM, None, None)])
    graph, out, said, followups, turns = voice_turn(monkeypatch, loop)
    assert "".join(said) == CLAIM and out == CLAIM
    assert service.NO_TOOL_ACTION_MARKER in (turns[-1].get("degraded") or [])


def test_nothing_said_by_the_deadline_is_the_short_line_and_one_follow_up(monkeypatch):
    """One owner: the short line took the turn, so no streamed word may follow it."""
    loop = ScriptedLoop([("You were at the fair. Noon to three.", None, None)], before=0.5)
    graph, out, said, followups, turns = voice_turn(monkeypatch, loop, handoff_s=0.15, thread="voice:late")
    assert out in service.VOICE_HANDOFF_LINES and said == []
    assert wait_until(lambda: followups) and followups == [("You were at the fair. Noon to three.", "dev-office")]
    time.sleep(0.1)
    assert said == [], "a turn that handed off never also streams"


def test_once_she_is_speaking_the_deadline_cannot_hand_the_turn_off(monkeypatch):
    class SlowTail(ScriptedLoop):
        def stream(self, inp, config, stream_mode=None):
            for n, item in enumerate(super().stream(inp, config, stream_mode)):
                yield item
                if item[0] == "messages":
                    time.sleep(0.05)                                    # she talks for longer than the deadline

    # Her first sentence is out after about 0.2 s; the deadline is 1 s; she talks for about 3 s. Wide margins on
    # both sides, so a busy test machine cannot turn this into the other (also legitimate) outcome.
    text = "First sentence here. " + "And it goes on for a while. " * 10
    graph, out, said, followups, turns = voice_turn(monkeypatch, SlowTail([(text, None, None)]), handoff_s=1.0,
                                                    thread="voice:long")
    assert out == text.strip() and "".join(said).strip() == text.strip()
    time.sleep(0.2)
    assert followups == [] and out not in service.VOICE_HANDOFF_LINES


def test_speaking_then_a_tool_ends_the_stream_and_the_rest_follows_once(monkeypatch):
    loop = ScriptedLoop([("One moment. Checking", CALL, "rain at six"), ("Rain after six.", None, None)], delay=0.3)
    graph, out, said, followups, turns = voice_turn(monkeypatch, loop, thread="voice:tool")
    assert said == ["One moment. "] and out == "One moment."
    assert wait_until(lambda: followups) and followups == [("Rain after six.", "dev-office")]
    msgs = wait_for_messages(graph, "voice:tool", 2)
    assert [m.content for m in msgs] == ["is it going to rain?", "One moment. Rain after six."]
    assert wait_until(lambda: turns) and turns[-1]["emitted_reply"] == "One moment."
    assert said == ["One moment. "], "the follow-up's words are not also streamed"


# ---- the door ----------------------------------------------------------------------------------------------------

def lines_of(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def door(ask_fn) -> TestClient:
    return TestClient(build_app(ask_fn, "sekrit"))


AUTH = {"Authorization": "Bearer sekrit"}


def test_the_door_sends_each_piece_then_the_end():
    def streaming_ask(text, identity, thread_id):
        sink = VOICE_STREAM_SINK.get()
        assert sink is not None, "the streaming door sets the sink for its turn"
        sink("Hello there. ")
        sink("Rain later?")
        return "Hello there. Rain later?"

    r = door(streaming_ask).post("/ask/stream", json={"text": "hi", "thread_id": "t"}, headers=AUTH)
    assert r.status_code == 200
    got = lines_of(r)
    assert got[:-1] == [{"say": "Hello there. "}, {"say": "Rain later?"}]
    assert got[-1] == {"end": True, "reply": "Hello there. Rain later?", "thread_id": "t", "keep_listening": False,
                       "streamed": True}


def test_a_turn_that_does_not_stream_arrives_whole_at_the_end():
    r = door(lambda text, identity, thread_id: "All at once.").post("/ask/stream", json={"text": "hi", "thread_id": "t"},
                                                                    headers=AUTH)
    assert lines_of(r) == [{"end": True, "reply": "All at once.", "thread_id": "t", "keep_listening": False,
                            "streamed": False}]


def test_the_plain_door_never_sets_a_sink():
    seen = []

    def plain_ask(text, identity, thread_id):
        seen.append(VOICE_STREAM_SINK.get())
        return "ok"

    assert door(plain_ask).post("/ask", json={"text": "hi", "thread_id": "t"}, headers=AUTH).json()["reply"] == "ok"
    assert seen == [None]


def test_a_refusal_before_any_word_is_the_usual_http_error():
    assert door(lambda *a: "x").post("/ask/stream", json={"text": "hi", "thread_id": "t"}).status_code in (401, 403)

    def boom(text, identity, thread_id):
        raise RuntimeError("store is down")

    with pytest.raises(RuntimeError):
        door(boom).post("/ask/stream", json={"text": "hi", "thread_id": "t"}, headers=AUTH)


def test_a_failure_after_words_are_out_ends_the_stream_plainly():
    def half(text, identity, thread_id):
        VOICE_STREAM_SINK.get()("Half of it. ")
        raise RuntimeError("fell over")

    got = lines_of(door(half).post("/ask/stream", json={"text": "hi", "thread_id": "t"}, headers=AUTH))
    assert got[0] == {"say": "Half of it. "} and got[-1]["end"] is True and got[-1]["error"] == "RuntimeError"
    assert got[-1]["streamed"] is True and "fell over" not in json.dumps(got)


# ---- review 12/13 (Gemini r1) ------------------------------------------------------------------------------------

def test_a_title_before_a_name_does_not_end_a_sentence():
    text = "I talked to Mr. Blue about Dr. Green's garden. Ok"
    assert text[:sentence_end(text)] == "I talked to Mr. Blue about Dr. Green's garden. "
    out, spoken = stream()
    feed(spoken, text)
    assert out == ["I talked to Mr. Blue about Dr. Green's garden. "], "one sentence, so the check sees it whole"


def test_a_music_reply_is_never_streamed_because_what_she_writes_is_not_what_is_said(monkeypatch):
    """The REAL rule from service.py (the first version's probe never fired)."""
    from aerys_v2.tools.home_control import WRITE_OK_PREFIX

    long_reply = "Playing your evening mix now. It has forty songs and I added a few more you might like. Want another?"
    loop = ScriptedLoop([("", [{"name": "music", "args": {}, "id": "m1", "type": "tool_call"}], f"{WRITE_OK_PREFIX} playing Evening Mix"),
                         (long_reply, None, None)])
    graph, out, said, followups, turns = voice_turn(monkeypatch, loop, thread="voice:music")
    assert said == [], "nothing she wrote went to the speaker ahead of the one short sentence"
    assert out != long_reply and len(out.split()) <= 12 and "?" not in out
    msgs = graph.get_state({"configurable": {"thread_id": "voice:music"}}).values["messages"]
    assert msgs[-1].content == out and turns[-1]["emitted_reply"] == out
    assert service._music_writes_only([ToolMessage(content=f"{WRITE_OK_PREFIX} x", tool_call_id="a", name="music")])
    assert not service._music_writes_only([]) and not service._music_writes_only(
        [ToolMessage(content="Not done: x", tool_call_id="a", name="music")])


class FailsAfterSpeaking(ScriptedLoop):
    def __init__(self, error):
        super().__init__([("Sure thing. And then more words that never finish", None, None)])
        self.error = error

    def stream(self, inp, config, stream_mode=None):
        for n, item in enumerate(super().stream(inp, config, stream_mode)):
            if n == 5:
                raise self.error
            yield item


def test_a_failure_after_she_spoke_keeps_her_words_on_the_thread_and_the_record(monkeypatch):
    said, turns = [], []
    monkeypatch.setattr(service, "VOICE_HANDOFF_S", 5.0)
    graph = build_graph(fake_model("never spoken"), soul="s")
    token = VOICE_STREAM_SINK.set(said.append)
    try:
        ask(graph, "is it going to rain?", identity={**CHRIS, "device_id": "dev-office", "voice": True},
            thread_id="voice:fail2", router=chat_router, action_graph=FailsAfterSpeaking(RuntimeError("fell over")),
            record_turn=turns.append)
    finally:
        VOICE_STREAM_SINK.reset(token)
    heard = "Sure thing. " + service.ONE_LOOP_FAILURE_LINE       # 12/24: she used to just stop there
    assert "".join(said) == heard and "fell over" not in heard
    msgs = graph.get_state({"configurable": {"thread_id": "voice:fail2"}}).values["messages"]
    assert [m.content for m in msgs] == ["is it going to rain?", heard], "what he heard is on the thread"
    assert turns[-1]["emitted_reply"] == heard and "fell over" in turns[-1]["error"]


def test_an_honest_failure_line_after_she_spoke_is_said_not_only_written(monkeypatch):
    from langgraph.errors import GraphRecursionError

    graph, out, said, followups, turns = voice_turn(monkeypatch, FailsAfterSpeaking(GraphRecursionError("wall")),
                                                    thread="voice:honest")
    assert said[0] == "Sure thing. " and "ran out of steps" in said[-1], "the honest line went down the stream"
    assert out == "".join(said).strip() and "  " not in out, "what was said and what was kept are the same words"
    msgs = graph.get_state({"configurable": {"thread_id": "voice:honest"}}).values["messages"]
    assert msgs[-1].content.startswith("Sure thing.") and "ran out of steps" in msgs[-1].content
    assert turns[-1]["emitted_reply"] == msgs[-1].content


def test_after_speaking_then_a_tool_his_words_land_before_her_answer_even_when_the_tool_is_instant(monkeypatch):
    loop = ScriptedLoop([("One moment. Checking", CALL, "rain at six"), ("Rain after six.", None, None)], delay=0.0)
    graph, out, said, followups, turns = voice_turn(monkeypatch, loop, thread="voice:order")
    assert wait_until(lambda: followups)
    msgs = wait_for_messages(graph, "voice:order", 2)
    assert [m.content for m in msgs] == ["is it going to rain?", "One moment. Rain after six."]


# ---- review 12/13 (Gemini r2) ------------------------------------------------------------------------------------

def test_a_model_a_tool_asks_on_its_own_is_never_spoken():
    """A tool that calls a model (the memory key labeler) streams chunks from the tools node: not her voice."""
    class LoopWithAToolModel:
        def stream(self, inp, config, stream_mode=None):
            state = list(inp["messages"])
            yield "values", {"messages": state}
            state = [*state, AIMessage(content="", tool_calls=CALL)]
            yield "values", {"messages": state}
            yield "messages", (AIMessageChunk(content='{"key_label": "secret_internal_json"}', id="tool-llm"),
                               {"langgraph_node": "tools"})
            state = [*state, ToolMessage(content="saved", tool_call_id="t1", name="weather")]
            yield "values", {"messages": state}
            for piece in ("Saved it. ", "Anything else?"):
                yield "messages", (AIMessageChunk(content=piece, id="pass2"), {"langgraph_node": "model"})
            yield "values", {"messages": [*state, AIMessage(content="Saved it. Anything else?")]}

    out, spoken = stream()
    stream_action_graph(LoopWithAToolModel(), [HumanMessage(content="remember this")], {}, spoken)
    assert "".join(out) == "Saved it. Anything else?" and "secret_internal_json" not in "".join(out)


def test_the_model_node_name_is_the_one_the_real_agent_loop_uses():
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from aerys_v2.voice_stream import MODEL_NODE

    graph = create_agent(GenericFakeChatModel(messages=iter([AIMessage(content="Hello there.")])), tools=[])
    nodes = {meta.get("langgraph_node") for mode, payload in
             graph.stream({"messages": [HumanMessage(content="hi")]}, stream_mode=["messages", "values"])
             if mode == "messages" for _chunk, meta in [payload] if isinstance(_chunk, AIMessageChunk)}
    assert nodes == {MODEL_NODE}


def test_the_deploy_gates_own_rule_about_her_short_line_still_holds():
    """The deploy's #WORDS live check reads service.py's shape: her short line is pushed in ONE place, while the
    hand-off is held, and her answer is pushed before it is spoken. The first streaming deploy (802c9ca) broke that
    shape and was rolled back by the gate; this keeps the suite from letting it happen again."""
    import inspect

    src = inspect.getsource(service)
    handed = src[src.index("def _finish_handed_off("):]
    handed = handed[:handed.index("graph.update_state(")]
    held = src[src.index('box["handed_off"] = True'):]
    held = held[:held.index("out = None")]
    assert 0 <= handed.find('_face(face_push, "speaking", final)') < handed.find("_deliver_followup(")
    assert '_face(face_push, "speaking", interim)' in held
    assert src.count('_face(face_push, "speaking", interim)') == 1


def test_a_break_after_something_went_out_says_so_and_keeps_the_receipt(monkeypatch):
    """12/24 review: she sent it, the next model call failed, and he heard only a failure: "try again" sent it twice."""
    sent = [{"name": "send_message", "args": {"to": "Sam", "text": "on my way"}, "id": "m1", "type": "tool_call"}]

    class SendsThenBreaks(ScriptedLoop):
        def stream(self, inp, config, stream_mode=None):
            for item in super().stream(inp, config, stream_mode):
                yield item
                messages = item[1].get("messages", []) if item[0] == "values" else []
                if any(isinstance(m, ToolMessage) for m in messages):
                    raise RuntimeError("model gone")
    loop = SendsThenBreaks([("", sent, "Sent: the signed message went through Discord."), ("never", None, None)])
    graph, out, said, followups, turns = voice_turn(monkeypatch, loop, thread="voice:went")
    heard = out or "".join(said) or followups[-1]
    assert "this went through: the message" in str(heard) and "model gone" not in str(heard)
    msgs = graph.get_state({"configurable": {"thread_id": "voice:went"}}).values["messages"]
    assert "this went through: the message" in msgs[-1].content
