"""#340: a Claude refusal is answered like an outage, never spoken or kept as her own words.

The libraries hand a refusal back as an ordinary message (the words written before it, stop_reason "refusal" only
in response_metadata). The failover wrappers AND the rack's own action engine now treat it as a primary failure:
the local lifeboat answers (under a header that says the model declined, not that she is offline), the turn is
marked local_model_fallback and model_refusal from the TURN's own flags (never a later turn's), and the refused
half-answer is in neither her reply nor her thread. Voice is Chris's option B: what was already said stands as
said, the thread keeps only the honest answer. Placeholder text only.
"""

from __future__ import annotations

import json
import time

import anthropic
import httpx
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage

import aerys_v2.factory as factory
import aerys_v2.service as service
from aerys_v2.action_loop import AgentToolModels, build_agent_action_graph
from aerys_v2.factory import (REFUSAL_FLAG, REFUSED_LIFEBOAT_SYSTEM, TURN_FLAGS, LocalFailoverModel,
                              LocalToolFailoverModel, ModelRefusal, is_lifeboat_failure, lifeboat_prompt, refused)
from aerys_v2.service import MODEL_REFUSAL_MARKER, VOICE_STREAM_SINK, ask
from test_action_loop_agent import SURFACES, TOOLS, Rec, home_control
from test_action_orchestration import CHRIS, chat_router, fake_model

PARTIAL = "Here is how that works. The first step is to"
LIFEBOAT = "I can't help with that one, sorry."


def refusal() -> AIMessage:
    return AIMessage(content=PARTIAL, response_metadata={"stop_reason": "refusal"})


def marks(row) -> list:
    d = row.get("degraded")
    return json.loads(d) if isinstance(d, str) else list(d or [])


def wait_rows(rows, n=1):
    deadline = time.monotonic() + 3
    while len(rows) < n and time.monotonic() < deadline:
        time.sleep(0.02)
    return rows


class in_a_turn:
    """The per-turn flags service.ask sets, for unit tests of the wrappers."""

    def __enter__(self):
        self.flags = set()
        self.token = TURN_FLAGS.set(self.flags)
        return self.flags

    def __exit__(self, *a):
        TURN_FLAGS.reset(self.token)


# ---- the pieces ------------------------------------------------------------------------------------------------

def test_refused_reads_the_stop_reason_only():
    assert refused(refusal())
    assert not refused(AIMessage(content="fine", response_metadata={"stop_reason": "end_turn"}))
    assert not refused(AIMessage(content="no metadata"))
    assert is_lifeboat_failure(ModelRefusal("x"))


def test_a_long_refused_prompt_gets_the_declined_header_not_the_offline_one():
    big = [SystemMessage(content="soul " * 4000), HumanMessage(content="how does it work?")]
    head = str(lifeboat_prompt(big, system=REFUSED_LIFEBOAT_SYSTEM)[0].content)
    assert head.startswith(REFUSED_LIFEBOAT_SYSTEM) and "offline" not in head
    assert "unreachable" in str(lifeboat_prompt(big)[0].content)            # an outage keeps its own header


def test_the_chat_failover_answers_a_refusal_on_the_lifeboat_and_flags_the_turn():
    model = LocalFailoverModel(primary=fake_model(refusal()), lifeboat=fake_model(LIFEBOAT))
    with in_a_turn() as flags:
        out = model.invoke([HumanMessage(content="how does it work?")])
    assert out.text == LIFEBOAT and REFUSAL_FLAG in flags


def test_an_ordinary_reply_is_untouched_and_not_flagged():
    model = LocalFailoverModel(primary=fake_model("All good."), lifeboat=fake_model(LIFEBOAT))
    with in_a_turn() as flags:
        out = model.invoke([HumanMessage(content="hi")])
    assert out.text == "All good." and not flags


def test_an_outage_is_answered_but_not_called_a_refusal():
    class Down:
        def invoke(self, *a, **k):
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "http://x"))

    with in_a_turn() as flags:
        out = LocalToolFailoverModel(Down(), fake_model(LIFEBOAT)).invoke([HumanMessage(content="lights off")])
    assert out.text == LIFEBOAT and not flags


def test_the_tool_failover_answers_a_refusal_on_the_lifeboat_and_flags_the_turn():
    with in_a_turn() as flags:
        out = LocalToolFailoverModel(fake_model(refusal()), fake_model(LIFEBOAT)).invoke([HumanMessage(content="x")])
    assert out.text == LIFEBOAT and REFUSAL_FLAG in flags


# ---- the rack's own action engine (review of 7c0099d, finding 1) -----------------------------------------------

def action_graph(boat_reply=LIFEBOAT, with_boat=True):
    log = []
    primary = Rec(label="std", script=[refusal(), refusal()], log=log)
    boat = Rec(label="boat", script=[AIMessage(content=boat_reply)], log=log)
    models = AgentToolModels(primary, (primary, True), lifeboat=boat if with_boat else None,
                             lifeboat_tools=[home_control])
    return build_agent_action_graph(models, "SOUL", TOOLS), log


def test_the_action_engine_answers_a_refusal_on_the_lifeboat():
    graph, log = action_graph()
    with in_a_turn() as flags, factory.track_local_tool_fallback():
        out = graph.invoke({"messages": [HumanMessage(content="how does it work?")]}, SURFACES["voice banter"])
    assert out["messages"][-1].content == LIFEBOAT
    assert all(PARTIAL not in str(m.content) for m in out["messages"]), "the refused words are not her reply"
    assert [c["model"] for c in log] == ["std", "boat"] and REFUSAL_FLAG in flags


def test_the_action_engine_without_a_lifeboat_raises_a_refusal_instead_of_keeping_the_words():
    graph, _ = action_graph(with_boat=False)
    with in_a_turn():
        try:
            graph.invoke({"messages": [HumanMessage(content="how does it work?")]}, SURFACES["typed specialist"])
        except ModelRefusal:
            pass
        else:
            raise AssertionError("a refusal with no lifeboat must not come back as her reply")
    assert service._honest_reply_for_failure(ModelRefusal("x")) == "I can't help with that one, sorry."


# ---- whole turns -------------------------------------------------------------------------------------------------

def test_a_typed_turn_never_keeps_the_refused_words_and_only_that_turn_is_marked():
    model = LocalFailoverModel(primary=fake_model(refusal(), "fine"), lifeboat=fake_model(LIFEBOAT))
    graph = factory.build_graph(model, soul="s")
    rows: list = []
    out = ask(graph, "how does it work?", identity=CHRIS, thread_id="discord:refusal-340", record_turn=rows.append)
    assert out == LIFEBOAT
    msgs = graph.get_state({"configurable": {"thread_id": "discord:refusal-340"}}).values["messages"]
    assert all(PARTIAL not in str(m.content) for m in msgs), "the refused half-answer is never hers"
    first = wait_rows(rows)[-1]
    assert MODEL_REFUSAL_MARKER in marks(first) and "local_model_fallback" in marks(first)
    assert PARTIAL not in json.dumps(first, default=str)
    # Review finding 2: the next, ordinary turn on the same thread carries no refusal mark.
    assert ask(graph, "and now?", identity=CHRIS, thread_id="discord:refusal-340", record_turn=rows.append) == "fine"
    assert MODEL_REFUSAL_MARKER not in marks(wait_rows(rows, 2)[-1])


def test_a_refusal_with_the_lifeboat_down_says_so_and_the_row_keeps_the_reason():  # (raises inside except)
    class Down:
        def invoke(self, *a, **k):
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "http://local"))

    model = LocalFailoverModel(primary=fake_model(refusal()), lifeboat=fake_model(LIFEBOAT))
    object.__setattr__(model, "lifeboat", Down())
    graph = factory.build_graph(model, soul="s")
    rows: list = []
    out = ask(graph, "how does it work?", identity=CHRIS, thread_id="discord:refusal-down", record_turn=rows.append)
    assert out == "I can't help with that one, sorry."
    assert MODEL_REFUSAL_MARKER in marks(wait_rows(rows)[-1])


class RefusedThenRescued:
    """The voice action graph as the native engine runs it on a refusal: the primary's words stream, its last chunk
    carries stop_reason "refusal", the engine flags her reply refused, and the lifeboat's answer streams as run-2."""

    def __init__(self, her_reply=True):
        self.her_reply = her_reply

    def invoke(self, inp, config):
        factory.note_refusal("action", her_reply=self.her_reply)
        return {"messages": [*inp["messages"], AIMessage(content=LIFEBOAT)]}

    def stream(self, inp, config, stream_mode=None):
        yield "values", {"messages": list(inp["messages"])}
        for i in range(0, len(PARTIAL), 6):
            yield "messages", (AIMessageChunk(content=PARTIAL[i:i + 6], id="run-1"), {"langgraph_node": "model"})
        yield "messages", (AIMessageChunk(content="", id="run-1", response_metadata={"stop_reason": "refusal"}),
                           {"langgraph_node": "model"})
        factory.note_refusal("action", her_reply=self.her_reply)
        yield "messages", (AIMessageChunk(content=LIFEBOAT, id="run-2"), {"langgraph_node": "model"})
        yield "values", {"messages": [*inp["messages"], AIMessage(content=LIFEBOAT)]}


def voice_turn(monkeypatch, loop, thread):
    monkeypatch.setattr(service, "VOICE_HANDOFF_S", 5.0)
    graph = factory.build_graph(fake_model("never used"), soul="s")
    rows, said = [], []
    token = VOICE_STREAM_SINK.set(said.append)
    try:
        out = ask(graph, "how does it work?", identity={**CHRIS, "device_id": "dev-office", "voice": True},
                  thread_id=thread, router=chat_router, action_graph=loop,
                  followup_router=lambda text, device: None, record_turn=rows.append)
    finally:
        VOICE_STREAM_SINK.reset(token)
    msgs = graph.get_state({"configurable": {"thread_id": thread}}).values["messages"]
    return out, "".join(said), msgs, wait_rows(rows)[-1]


def test_voice_option_b_said_stands_as_said_but_her_thread_keeps_only_the_honest_answer(monkeypatch):
    out, spoken, msgs, row = voice_turn(monkeypatch, RefusedThenRescued(), "voice:refusal-b")
    assert spoken.startswith("Here is how that works.") and LIFEBOAT in spoken
    assert "The first step is to" not in spoken, "the refused pass's unsent tail is never spoken (r3)"
    assert out == LIFEBOAT
    assert [m.content for m in msgs] == ["how does it work?", LIFEBOAT], "the thread keeps only the honest answer"
    assert MODEL_REFUSAL_MARKER in marks(row) and row["emitted_reply"].strip() == spoken.strip()


def test_a_refusal_inside_a_tool_does_not_rewrite_her_own_reply(monkeypatch):
    class ToolRefused:
        def stream(self, inp, config, stream_mode=None):
            yield "values", {"messages": list(inp["messages"])}
            factory.note_refusal("chat")          # e.g. the video narrator's own model call, not her reply
            yield "messages", (AIMessageChunk(content="It's sunny today.", id="run-1"), {"langgraph_node": "model"})
            yield "values", {"messages": [*inp["messages"], AIMessage(content="It's sunny today.")]}

    out, spoken, msgs, row = voice_turn(monkeypatch, ToolRefused(), "voice:tool-refused")
    assert out == "It's sunny today." and msgs[-1].content == "It's sunny today."
    assert MODEL_REFUSAL_MARKER in marks(row)          # the record still says a refusal happened in the turn


def test_a_held_claim_from_a_refused_pass_is_never_released():
    from aerys_v2.voice_stream import SpokenStream
    from aerys_v2.service import claims_effect_done

    out: list = []
    spoken = SpokenStream(lambda p: out.append(p) or True, claims=claims_effect_done)
    for piece in ["Sure. ", "I've turned the office light off. ", "Then do this"]:
        spoken.chunk(AIMessageChunk(content=piece, id="run-1"))
    spoken.chunk(AIMessageChunk(content="", id="run-1", response_metadata={"stop_reason": "refusal"}))
    spoken.chunk(AIMessageChunk(content=LIFEBOAT, id="run-2"))
    spoken.message(AIMessage(content=LIFEBOAT))
    said = spoken.finish(LIFEBOAT)
    assert "light off" not in said and "Then do this" not in said and LIFEBOAT in said


def test_a_refusal_with_a_real_dead_lifeboat_still_says_the_honest_line():
    from langchain_openai import ChatOpenAI

    dead = ChatOpenAI(model="x", base_url="http://127.0.0.1:9/v1", api_key="local", max_retries=0, timeout=2)
    model = LocalFailoverModel(primary=fake_model(refusal()), lifeboat=dead)
    graph = factory.build_graph(model, soul="s")
    rows: list = []
    out = ask(graph, "how does it work?", identity=CHRIS, thread_id="discord:refusal-dead", record_turn=rows.append)
    assert out == "I can't help with that one, sorry."
    assert MODEL_REFUSAL_MARKER in marks(wait_rows(rows)[-1])


def test_the_action_engine_with_a_dead_lifeboat_raises_the_refusal_not_the_outage():
    log = []
    primary = Rec(label="std", script=[refusal(), refusal()], log=log)

    class DeadBoat(Rec):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "http://local"))

    models = AgentToolModels(primary, (primary, True), lifeboat=DeadBoat(label="boat", script=[], log=log),
                             lifeboat_tools=[home_control])
    graph = build_agent_action_graph(models, "SOUL", TOOLS)
    with in_a_turn():
        try:
            graph.invoke({"messages": [HumanMessage(content="how does it work?")]}, SURFACES["voice banter"])
        except Exception as e:  # noqa: BLE001
            assert factory.refusal_in_chain(e)
            assert service._honest_reply_for_failure(e) == "I can't help with that one, sorry."
        else:
            raise AssertionError("expected the refusal to surface")
