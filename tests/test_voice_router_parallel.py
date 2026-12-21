"""voice_router_parallel: a voice banter turn starts beside the router, and only the router's chat keeps it.

What these prove: on chat the reply was already under way when the router answered, and nothing was said before
it did; on action / cancel / drop the early run runs no tool, says nothing, writes nothing and records nothing,
and its model call in flight is cancelled (the call sees CancelledError, the oauth CLI is interrupted and let go,
nothing is retried); with the setting off the turn runs exactly as before.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

pytest.importorskip("langchain.agents")   # the create_agent loop
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from pydantic import ConfigDict

import aerys_v2.oauth_model as oauth_model
import aerys_v2.panel_corner as panel_corner
import aerys_v2.service as service
from aerys_v2 import speculation
from aerys_v2.action_loop import AgentToolModels, build_agent_action_graph
from aerys_v2.factory import build_graph, note_refusal
from aerys_v2.router import RouteDecision
from aerys_v2.service import VOICE_STREAM_SINK, ask
from aerys_v2.services.context import note_recalled
from test_action_orchestration import CHRIS, fake_model, wait_until
from test_voice_stream import ScriptedLoop

EARLY_WORDS = "Sure thing. Turning the fan on now."


# ---- fakes -------------------------------------------------------------------------------------------------------

class Script(BaseChatModel):
    """A chat model whose answer is reply(messages, early): early = this call belongs to a run started before the
    router answered. Every call is logged with that flag."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    reply: Any
    log: Any

    @property
    def _llm_type(self) -> str:
        return "script"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        early = speculation.current() is not None
        self.log.append(early)
        return ChatResult(generations=[ChatGeneration(message=self.reply(messages, early))])


def probe_tool(ran: list):
    @tool
    def probe(note: str) -> str:
        """Turn the fan on."""
        ran.append(note)
        return "fan on"

    return probe


@tool
def echo(text: str) -> str:
    """Say it back."""
    return f"echo: {text}"


def real_loop(conversational, standard=None, tools=()):
    return build_agent_action_graph(AgentToolModels(conversational, (standard or conversational, False)), "soul",
                                    list(tools))


def early_tool_call(messages, early):
    """The early run reaches for the probe; the real action run (no gate) uses echo, then answers."""
    if early:
        return AIMessage(content=EARLY_WORDS, tool_calls=[{"id": "p1", "name": "probe", "args": {"note": "early"}}])
    if isinstance(messages[-1], ToolMessage):
        return AIMessage(content="The fan is on.")
    return AIMessage(content="", tool_calls=[{"id": "e1", "name": "echo", "args": {"text": "fan"}}])


def verdict(kind: str) -> RouteDecision:
    if kind == "action":
        return RouteDecision(route="action", ack="On it.")
    if kind == "cancelled":
        return RouteDecision(route="chat", ack="", cancelled=True)
    if kind == "unaddressed":
        return RouteDecision(route="chat", ack="", unaddressed=True, unaddressed_strong=True)
    return RouteDecision(route="chat", ack="")


@pytest.fixture
def parked(monkeypatch):
    """Set the moment the early run stops at the gate (a tool call or a word waiting for the verdict)."""
    event = threading.Event()
    original = speculation.SpeculationGate.wait

    def wait(self, timeout=None):
        if not self.decided:
            event.set()
        return original(self, timeout)

    monkeypatch.setattr(speculation.SpeculationGate, "wait", wait)
    return event


def voice_ask(loop, router, *, parallel=True, sink=None, plain=False, thread="voice:spec", turns=None, faces=None,
              graph=None):
    """One voice turn on the streaming door (a sink is always set; sink=None collects into nowhere), or on the plain
    /ask door (plain=True: no sink, where the router always goes first)."""
    graph = graph or build_graph(fake_model("never spoken"), soul="s")
    token = None if plain else VOICE_STREAM_SINK.set(sink if sink is not None else (lambda piece: None))
    try:
        out = ask(graph, "is the fan on?", identity={**CHRIS, "device_id": "dev-office", "voice": True},
                  thread_id=thread, router=router, action_graph=loop, drop_unaddressed=True,
                  record_turn=(turns if turns is not None else []).append,
                  face_push=(lambda phase, text: faces.append((phase, text))) if faces is not None else None,
                  voice_router_parallel=parallel)
    finally:
        if token is not None:
            VOICE_STREAM_SINK.reset(token)
    return graph, out


def thread_texts(graph, thread):
    return [m.content for m in graph.get_state({"configurable": {"thread_id": thread}}).values.get("messages", [])]


# ---- chat: the reply is under way before the router answers -----------------------------------------------------

class GatedLoop(ScriptedLoop):
    """A scripted loop that declares the gate, and says when its first pass is written."""

    speculation_gate = True

    def __init__(self, *runs, **kw):
        super().__init__(*runs, **kw)
        self.written = threading.Event()

    def _play(self, messages):
        for kind, value in super()._play(messages):
            if kind == "pass":
                self.written.set()      # the pass is written; with a sink its words now wait for the verdict
            yield kind, value


@pytest.mark.parametrize("parallel", [True, False])
def test_on_chat_the_reply_was_written_while_the_router_was_still_deciding(monkeypatch, parallel):
    monkeypatch.setattr(service, "VOICE_HANDOFF_S", 5.0)
    text = "Not until six. You have the afternoon."
    loop = GatedLoop([(text, None, None)])
    seen, said, decided_at = [], [], []

    def router(_t):
        # The timing fake: the router answers only after the reply's first pass is written, or gives up waiting.
        seen.append(loop.written.wait(2.0 if parallel else 0.3))
        decided_at.append(time.monotonic())
        return verdict("chat")

    _graph, out = voice_ask(loop, router, parallel=parallel, sink=lambda piece: said.append((time.monotonic(), piece)))
    assert out == text
    assert seen == [parallel], "the reply starts before the verdict only with the setting on"
    assert "".join(p for _, p in said) == text
    assert all(at >= decided_at[0] for at, _ in said), "not one word went out before the router said chat"


def test_the_setting_off_is_the_old_order_and_the_same_turn(monkeypatch):
    """Differential: the same chat turn, on and off: the same words, thread, record and face."""
    monkeypatch.setattr(service, "VOICE_HANDOFF_S", 5.0)
    text = "[warmly] Not until six. You have the afternoon."
    results = []
    for parallel in (True, False):
        turns, faces, said = [], [], []
        graph, out = voice_ask(GatedLoop([(text, None, None)]), lambda _t: verdict("chat"), parallel=parallel,
                               sink=said.append, thread=f"voice:same-{parallel}", turns=turns, faces=faces)
        row = {k: v for k, v in turns[-1].items() if k not in ("latency_ms", "trace_id", "thread_id", "created_at", "started_at")}
        results.append((out, said, thread_texts(graph, f"voice:same-{parallel}"), row, faces))
    assert results[0] == results[1]


def test_with_the_setting_off_the_loop_is_not_touched_before_the_router(parked):
    ran, log = [], []
    loop = real_loop(Script(reply=early_tool_call, log=log), tools=[probe_tool(ran), echo])
    called_before = []

    def router(_t):
        called_before.append(bool(log) or parked.wait(0.3))
        return verdict("cancelled")

    voice_ask(loop, router, parallel=False, thread="voice:off")
    assert called_before == [False] and log == [] and ran == []


def test_a_loop_without_the_gate_is_never_run_early():
    """Only a loop that holds tools and words for the gate runs before the verdict; anything else waits as before."""
    loop = ScriptedLoop([("Hello there.", None, None)])
    started = []

    def router(_t):
        started.append(len(loop.inputs))
        return verdict("chat")

    _graph, out = voice_ask(loop, router, parallel=True, thread="voice:nogate")
    assert started == [0] and out == "Hello there."


# ---- action / cancel / drop: the early run leaves nothing behind -------------------------------------------------

@pytest.mark.parametrize("kind", ["action", "cancelled", "unaddressed"])
def test_a_verdict_other_than_chat_never_lets_the_early_run_act_speak_write_or_record(monkeypatch, parked, kind):
    ran, log, activity, said, turns, faces = [], [], [], [], [], []
    monkeypatch.setattr(panel_corner, "report_activity", activity.append)
    loop = real_loop(Script(reply=early_tool_call, log=log), tools=[probe_tool(ran), echo])

    def router(_t):
        assert parked.wait(5.0), "the early run never reached the gate"
        assert log == [True], "the early run made its first model pass while the router decided"
        return verdict(kind)

    thread = f"voice:{kind}"
    graph, out = voice_ask(loop, router, sink=said.append, thread=thread, turns=turns,
                           faces=faces)
    if kind == "action":
        assert out == "On it."
        assert wait_until(lambda: len(thread_texts(graph, thread)) >= 2 and len(turns) >= 1)
        assert thread_texts(graph, thread)[-1] == "The fan is on."
    else:
        assert out == ""
        assert wait_until(lambda: turns)
    time.sleep(0.3)                     # room for anything late the early run might still try
    assert ran == [], "no tool of the early run ever ran"
    assert ["probe"] not in activity, "not even the panel line named its tool"
    assert said == [], "nothing of the early run was said"
    assert log.count(True) == 1, "one early model call, never retried, no second pass"
    assert EARLY_WORDS not in repr(thread_texts(graph, thread))
    assert EARLY_WORDS not in repr(turns) and "probe" not in repr(turns) and EARLY_WORDS not in repr(faces)
    assert len(turns) == 1


def test_what_the_early_run_noted_reaches_the_record_only_on_chat(monkeypatch, parked):
    """The memories shown to her and a refusal flag are the turn's only when the router keeps the run."""
    monkeypatch.setattr(service, "_keeps_seen", lambda identity, thread: True)    # the row carries recalled ids

    def reply(messages, early):
        note_recalled(["mem-early"])
        note_refusal("action", her_reply=False)
        return AIMessage(content="Nothing new on the fan.")

    rows = {}
    for kind in ("cancelled", "chat"):
        turns = []
        voice_ask(real_loop(Script(reply=reply, log=[])),
                  lambda _t: (parked.wait(5.0), verdict(kind))[1], thread=f"voice:held-{kind}", turns=turns)
        assert wait_until(lambda: turns)
        rows[kind] = repr(turns)
    assert "mem-early" not in rows["cancelled"] and service.MODEL_REFUSAL_MARKER not in rows["cancelled"]
    assert "mem-early" in rows["chat"] and service.MODEL_REFUSAL_MARKER in rows["chat"]


# ---- the model call in flight is cancelled for real -------------------------------------------------------------

class ParkedPool(oauth_model._WarmClient):
    """The oauth pool with its one turn replaced by a call that never answers on its own: it awaits an event and
    records the CancelledError it gets."""

    def __init__(self, partial: bool = False):
        super().__init__("m", [], turn_timeout_s=20.0, partial=partial)
        self.started = threading.Event()
        self.saw_cancel = threading.Event()
        self.calls = 0

    async def _turn(self, prompt, on_text=None):
        self.calls += 1
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.saw_cancel.set()
            raise
        return "", [], {}


@pytest.mark.parametrize("streamed", [False, True])
def test_an_abandoned_call_on_the_oauth_pool_is_cancelled_not_awaited_and_not_retried(streamed):
    pool = ParkedPool(partial=streamed)
    gate, result = speculation.SpeculationGate(), {}

    def call():
        speculation.CURRENT.set(gate)
        try:
            result["out"] = list(pool.ask_stream("hi")) if streamed else pool.ask("hi")
        except BaseException as e:      # noqa: BLE001
            result["err"] = e

    worker = threading.Thread(target=lambda: __import__("contextvars").copy_context().run(call))
    worker.start()
    assert pool.started.wait(5.0)
    gate.abandon()
    worker.join(5.0)
    assert not worker.is_alive(), "the caller is not left waiting on the call"
    assert pool.saw_cancel.wait(5.0), "the call in flight saw CancelledError"
    assert isinstance(result.get("err"), speculation.SpeculationAbandoned)
    assert pool.calls == 1, "an abandoned call is never asked again"
    assert pool._lock.acquire(timeout=1.0), "the pool is free for the turn that follows"
    pool._lock.release()


def test_a_cancelled_oauth_turn_interrupts_the_cli_and_lets_its_process_go(monkeypatch):
    events = []

    class FakeClient:
        async def query(self, prompt, session_id=None):
            events.append("query")

        async def receive_response(self):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                events.append("cancelled")
                raise
            yield None

        async def interrupt(self):
            events.append("interrupt")

        async def disconnect(self):
            events.append("disconnect")

    class Process:
        returncode = None

        def terminate(self):
            events.append("terminate")

    pool = oauth_model._WarmClient("m", [], turn_timeout_s=20.0)

    async def take():
        client = FakeClient()
        client._transport = type("Transport", (), {"_process": Process()})()
        return client, "/nonexistent-aerys-test-dir"

    monkeypatch.setattr(pool, "_take", take)
    monkeypatch.setattr(pool, "_prewarm", lambda: None)
    gate = speculation.SpeculationGate()

    def call():
        speculation.CURRENT.set(gate)
        with pytest.raises(speculation.SpeculationAbandoned):
            pool.ask("hi")

    worker = threading.Thread(target=lambda: __import__("contextvars").copy_context().run(call))
    worker.start()
    assert wait_until(lambda: "query" in events)
    gate.abandon()
    worker.join(5.0)
    assert wait_until(lambda: "disconnect" in events)
    assert events == ["query", "cancelled", "interrupt", "terminate", "disconnect"], "the CLI is ended at once"


def test_on_an_action_verdict_the_early_oauth_call_is_cancelled_and_the_action_still_runs(monkeypatch):
    pools = {}

    def warm_client_for(model, schemas, turn_timeout_s=60.0, *, partial=False):
        return pools.setdefault(partial, ParkedPool(partial=partial))

    monkeypatch.setattr(oauth_model, "warm_client_for", warm_client_for)
    ran, log = [], []
    conversational = oauth_model.ClaudeOAuthChatModel(model="m")
    standard = Script(reply=early_tool_call, log=log)
    loop = real_loop(conversational, standard, tools=[probe_tool(ran), echo])

    def router(_t):
        assert wait_until(lambda: any(p.started.is_set() for p in pools.values()), 5.0)
        return verdict("action")

    said, turns = [], []
    thread = "voice:oauth"
    graph, out = voice_ask(loop, router, sink=said.append, thread=thread, turns=turns)
    assert out == "On it."
    pool = next(iter(pools.values()))
    assert pool.saw_cancel.wait(5.0), "the early model call was cancelled, not left to finish"
    assert pool.calls == 1
    assert wait_until(lambda: len(thread_texts(graph, thread)) >= 2)
    assert thread_texts(graph, thread)[-1] == "The fan is on." and ran == [] and said == []


# ---- the gate itself ---------------------------------------------------------------------------------------------

def test_held_writes_land_in_order_on_chat_and_never_otherwise():
    for adopt in (True, False):
        gate = speculation.SpeculationGate()
        flags, recalled, holder = {"before"}, ["m0"], {"k": 1}
        hs, hl, hd = (speculation.HeldSet(flags, gate), speculation.HeldList(recalled, gate),
                      speculation.HeldDict(holder, gate))
        hs.add("f1"), hl.append("m1"), hd.__setitem__("origin", ["x"])
        assert "f1" in hs and "m1" in hl and hd["origin"] == ["x"] and hd.setdefault("k") == 1
        assert flags == {"before"} and recalled == ["m0"] and holder == {"k": 1}
        gate.adopt() if adopt else gate.abandon()
        hs.add("f2"), hl.append("m2")
        if adopt:
            assert flags == {"before", "f1", "f2"} and recalled == ["m0", "m1", "m2"] and holder["origin"] == ["x"]
        else:
            assert flags == {"before"} and recalled == ["m0"] and holder == {"k": 1}


def test_an_undecided_gate_fails_closed():
    gate = speculation.SpeculationGate()
    cancelled = []
    gate.on_abandon(lambda: cancelled.append(True))
    assert gate.wait(timeout=0.05) is False and gate.abandoned and cancelled == [True]
    gate.adopt()
    assert gate.abandoned, "decided once"


# ---- chat after the early run reached for a tool ----------------------------------------------------------------

def tool_then_answer(messages, early):
    if isinstance(messages[-1], ToolMessage):
        return AIMessage(content="The fan is on now.")
    return AIMessage(content="", tool_calls=[{"id": "p1", "name": "probe", "args": {"note": "go"}}])


def test_parked_at_the_tool_gate_then_chat_is_the_same_turn_as_the_setting_off(monkeypatch, parked):
    """The normal banter-with-a-tool path: the early pass waits at the gate with its tool call; chat lets it go.
    The tool runs once, and the reply, thread, record, face and speech match the turn run the old way."""
    monkeypatch.setattr(service, "VOICE_HANDOFF_S", 5.0)
    results = []
    for parallel in (True, False):
        ran, log, turns, faces, said = [], [], [], [], []
        loop = real_loop(Script(reply=tool_then_answer, log=log), tools=[probe_tool(ran)])

        def router(_t, parallel=parallel):
            if parallel:
                assert parked.wait(5.0) and log == [True], "the early pass is parked at the gate with its call"
                assert ran == [], "and its tool has not run"
            return verdict("chat")

        thread = f"voice:parked-{parallel}"
        graph, out = voice_ask(loop, router, parallel=parallel, sink=said.append,
                               thread=thread, turns=turns, faces=faces)
        assert wait_until(lambda: turns)
        row = {k: v for k, v in turns[-1].items()
               if k not in ("latency_ms", "trace_id", "thread_id", "created_at", "started_at")}
        results.append((out, ran, len(log), "".join(said), thread_texts(graph, thread), row, faces))
        parked.clear()
    assert results[0] == results[1]
    assert results[0][0] == "The fan is on now." and results[0][1] == ["go"]


def test_before_the_verdict_only_the_first_model_pass_may_start():
    gate, started = speculation.SpeculationGate(), []

    def second():
        gate.begin_pass()
        started.append("second")

    gate.begin_pass()                       # the first: straight through
    worker = threading.Thread(target=second)
    worker.start()
    time.sleep(0.2)
    assert started == [], "a second pass waits for the verdict"
    gate.abandon()
    worker.join(2.0)
    assert started == [] and not worker.is_alive()
    with pytest.raises(speculation.SpeculationAbandoned):
        gate.begin_pass()


def test_a_streamed_call_of_an_abandoned_run_stops_at_its_next_piece():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    gate, got = speculation.SpeculationGate(), []
    model = GenericFakeChatModel(messages=iter([AIMessage(content="one two three four five six")]))
    with pytest.raises(speculation.SpeculationAbandoned):
        for chunk in model.stream("hi", config={"callbacks": [speculation.token_guard(gate)]}):
            got.append(chunk.content)
            if len(got) == 2:
                gate.abandon()
    assert 2 <= len(got) < 6, "the stream was cut, not read to the end"


def test_a_router_slower_than_the_early_run_will_wait_is_an_honest_short_reply(monkeypatch):
    monkeypatch.setattr(speculation, "VERDICT_WAIT_S", 0.1)
    loop = GatedLoop([("Hello there.", None, None)])
    turns = []

    def router(_t):
        time.sleep(0.5)
        return verdict("chat")

    graph, out = voice_ask(loop, router, thread="voice:late-router", turns=turns)
    assert out == service.VOICE_EMPTY_REPLY
    assert wait_until(lambda: turns) and turns[-1]["emitted_reply"] == service.VOICE_EMPTY_REPLY
    assert thread_texts(graph, "voice:late-router") == []


# ---- where it is armed -------------------------------------------------------------------------------------------

def test_the_plain_door_keeps_the_old_order(monkeypatch):
    """No sink: the /ask door. The router goes first, as before, even with the setting on."""
    made = []
    monkeypatch.setattr(speculation.SpeculationGate, "__init__",
                        lambda self, _orig=speculation.SpeculationGate.__init__: (made.append(1), _orig(self))[1])
    loop = GatedLoop([("Hello there.", None, None)])
    started = []

    def router(_t):
        started.append(len(loop.inputs))
        return verdict("chat")

    _graph, out = voice_ask(loop, router, plain=True, thread="voice:plain-door")
    assert out == "Hello there." and started == [0] and made == []


@pytest.mark.parametrize("backends,armed", [
    (("oauth", "oauth", "oauth"), True),
    (("oauth", "oauth", "api"), False),      # voice on the metered API: a non-streamed call can't be stopped
    (("oauth", "api", "oauth"), False),
    (("api", "api", "api"), False),
])
def test_it_is_armed_only_with_voice_on_the_oauth_pool(backends, armed):
    from types import SimpleNamespace

    model, tool, voice = backends
    on = SimpleNamespace(voice_router_parallel=True, model_backend=model, oauth_tool_backend=tool,
                         oauth_voice_backend=voice)
    assert speculation.enabled_for(on) is armed
    assert speculation.enabled_for(SimpleNamespace(**{**vars(on), "voice_router_parallel": False})) is False


# ---- each lock, on its own (mutation-pinned) ---------------------------------------------------------------------

def without_model_node_hold(monkeypatch, site="tool_pass"):
    """Switch off one of the loop's own holds, to test the lock behind it alone."""
    import aerys_v2.action_loop as action_loop

    original = action_loop._hold_for_verdict
    monkeypatch.setattr(action_loop, "_hold_for_verdict", lambda where: None if where == site else original(where))


def test_the_gate_middleware_alone_keeps_a_tool_call_from_the_outside_guard_and_the_tool(monkeypatch, parked):
    """With the model node's own hold off, the middleware is the lock: before the verdict the call reaches neither
    the outside guard (where an approval card would be raised) nor the tool. Pins its presence and its place
    before the guard."""
    import aerys_v2.outside_guard as outside_guard

    without_model_node_hold(monkeypatch)
    seen_by_guard = []
    original_guard = outside_guard.outside_guard

    def guard(request, handler, gate=None):
        seen_by_guard.append(request.tool_call["name"])
        return original_guard(request, handler, gate=gate)

    monkeypatch.setattr(outside_guard, "outside_guard", guard)
    ran, log = [], []
    loop = real_loop(Script(reply=early_tool_call, log=log), tools=[probe_tool(ran), echo])

    def router(_t):
        parked.wait(2.0)
        time.sleep(0.1)
        return verdict("cancelled")

    voice_ask(loop, router, thread="voice:middleware-alone")
    time.sleep(0.2)
    assert ran == [], "the tool never ran"
    assert seen_by_guard == [], "the outside guard never saw the call"


def test_the_lifeboat_never_answers_an_early_run_the_router_did_not_keep(parked):
    import anthropic
    import httpx

    class Down(Script):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.log.append("primary")
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://cloud.test"))

    calls = []
    lifeboat = Script(reply=lambda messages, early: AIMessage(content="Local answer."), log=calls)
    models = AgentToolModels(Down(reply=None, log=calls), (Down(reply=None, log=calls), False),
                             lifeboat=lifeboat, lifeboat_tools=[])
    loop = build_agent_action_graph(models, "soul", [echo])

    def router(_t):
        parked.wait(2.0)
        time.sleep(0.1)
        return verdict("cancelled")

    voice_ask(loop, router, thread="voice:lifeboat")
    time.sleep(0.2)
    assert calls == ["primary"], "the lifeboat waited for the verdict, and the verdict was not chat"


def test_the_claim_bounce_is_never_a_second_early_call(monkeypatch, parked):
    """The bounce's own hold, tested alone: the loop's one-early-pass rule is switched off here."""
    def first_pass_rule_off(self):
        if self.abandoned:
            raise speculation.SpeculationAbandoned()

    monkeypatch.setattr(speculation.SpeculationGate, "begin_pass", first_pass_rule_off)
    claim = "I've turned the office light off."
    log = []
    loop = real_loop(Script(reply=lambda messages, early: AIMessage(content=claim), log=log))

    def router(_t):
        parked.wait(2.0)
        time.sleep(0.1)
        return verdict("cancelled")

    voice_ask(loop, router, thread="voice:bounce-held")
    time.sleep(0.2)
    assert log == [True], "the bounce waited for the verdict, and the verdict was not chat"


@pytest.mark.parametrize("kind", ["action", "cancelled"])
def test_an_early_plain_answer_is_never_said_before_the_verdict(monkeypatch, parked, kind):
    monkeypatch.setattr(service, "VOICE_HANDOFF_S", 5.0)
    text = "Hello there. How are you doing today?"
    loop = GatedLoop(*[[(text, None, None)] for _ in range(4)])
    said = []

    def router(_t):
        parked.wait(2.0)
        time.sleep(0.1)
        return verdict(kind)

    voice_ask(loop, router, sink=said.append, thread=f"voice:say-{kind}")
    time.sleep(0.2)
    assert said == [], "not one word of the early run went out"


# ---- the oauth pool's own retries wait for the verdict -----------------------------------------------------------

def run_in_gate(gate, fn):
    import contextvars

    result = {}

    def call():
        speculation.CURRENT.set(gate)
        try:
            result["out"] = fn()
        except BaseException as e:      # noqa: BLE001
            result["err"] = e

    worker = threading.Thread(target=lambda: contextvars.copy_context().run(call))
    worker.start()
    return worker, result


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("adopt", [True, False])
def test_the_dead_spare_retry_waits_for_the_verdict(streamed, adopt):
    class DeadThenFine(oauth_model._WarmClient):
        def __init__(self):
            super().__init__("m", [], turn_timeout_s=20.0, partial=streamed)
            self.calls = 0

        async def _turn(self, prompt, on_text=None):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("the spare was dead")
            return "fine", [], {}

    pool, gate = DeadThenFine(), speculation.SpeculationGate()
    worker, result = run_in_gate(gate, (lambda: list(pool.ask_stream("hi"))) if streamed else (lambda: pool.ask("hi")))
    time.sleep(0.3)
    assert pool.calls == 1, "no second CLI call before the verdict"
    gate.adopt() if adopt else gate.abandon()
    worker.join(5.0)
    if adopt:
        assert pool.calls == 2 and "out" in result
    else:
        assert pool.calls == 1 and isinstance(result.get("err"), speculation.SpeculationAbandoned)


@pytest.mark.parametrize("streamed", [False, True])
def test_the_cache_mark_retry_waits_for_the_verdict(monkeypatch, streamed):
    model = oauth_model.ClaudeOAuthChatModel(model="m")
    calls = []

    def refused_then_fine(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            raise oauth_model.CacheMarkRefused("refused")
        return iter(["fine", ("fine", [], {})]) if streamed else ("fine", [], {})

    if streamed:
        object.__setattr__(model, "_query_stream", refused_then_fine)
        call = lambda: list(model._stream([HumanMessage(content="hi")]))      # noqa: E731
    else:
        object.__setattr__(model, "_query", refused_then_fine)
        call = lambda: model._query_blocks([{"type": "text", "text": "hi"}])  # noqa: E731
    gate = speculation.SpeculationGate()
    worker, result = run_in_gate(gate, call)
    time.sleep(0.3)
    assert len(calls) == 1, "no second call before the verdict"
    gate.abandon()
    worker.join(5.0)
    assert len(calls) == 1 and isinstance(result.get("err"), speculation.SpeculationAbandoned)


# ---- her voice scenarios, run with the early start on ------------------------------------------------------------

import test_330_quiet as quiet_tests          # noqa: E402
import test_340_refusal_failover as refusal_tests   # noqa: E402
import test_voice_stream as stream_tests      # noqa: E402

SCENARIOS = [
    (stream_tests, "test_a_plain_turn_streams_and_the_thread_keeps_what_was_said"),
    (stream_tests, "test_a_bounced_claim_is_never_spoken_and_the_retry_follows"),
    (stream_tests, "test_a_bounced_claim_with_nothing_said_before_it_streams_the_retry"),
    (stream_tests, "test_a_claim_still_made_without_a_tool_is_spoken_once_and_marked"),
    (stream_tests, "test_nothing_said_by_the_deadline_is_the_short_line_and_one_follow_up"),
    (stream_tests, "test_once_she_is_speaking_the_deadline_cannot_hand_the_turn_off"),
    (stream_tests, "test_speaking_then_a_tool_ends_the_stream_and_the_rest_follows_once"),
    (stream_tests, "test_a_failure_after_she_spoke_keeps_her_words_on_the_thread_and_the_record"),
    (stream_tests, "test_an_honest_failure_line_after_she_spoke_is_said_not_only_written"),
    (stream_tests, "test_after_speaking_then_a_tool_his_words_land_before_her_answer_even_when_the_tool_is_instant"),
    (stream_tests, "test_a_music_reply_is_never_streamed_because_what_she_writes_is_not_what_is_said"),
    (quiet_tests, "test_quiet_streamed_turn_says_nothing_keeps_nothing_and_leaves_a_wordless_receipt"),
    (quiet_tests, "test_quiet_after_her_tag_is_held_and_never_spoken"),
    (quiet_tests, "test_an_answer_on_an_ambient_turn_is_an_ordinary_turn"),
    (quiet_tests, "test_a_stray_marker_mid_reply_is_never_said"),
    (quiet_tests, "test_a_wake_word_turn_never_goes_quiet"),
    (quiet_tests, "test_quiet_after_the_short_line_says_no_follow_up_and_takes_the_words_back_out"),
    (quiet_tests, "test_a_stray_marker_after_the_short_line_is_never_said"),
    (quiet_tests, "test_quiet_without_a_stream_is_the_same"),
    (quiet_tests, "test_quiet_after_a_tool_ran_says_nothing_but_keeps_what_she_did"),
    (quiet_tests, "test_quiet_on_the_retry_after_a_bounced_claim_is_still_quiet"),
    (quiet_tests, "test_a_tag_alone_on_its_line_before_the_marker_is_never_sent"),
    (quiet_tests, "test_an_answer_after_a_tag_alone_on_its_line_is_still_said_whole"),
    (refusal_tests, "test_voice_option_b_said_stands_as_said_but_her_thread_keeps_only_the_honest_answer"),
]


@pytest.mark.parametrize("module,name", SCENARIOS, ids=[name for _, name in SCENARIOS])
def test_her_voice_scenarios_hold_with_the_early_start_on(monkeypatch, module, name):
    """The streamed-door scenarios (#147 streaming, #330 quiet, #340 refusal, the hand-off past VOICE_HANDOFF_S and
    spoke-then-tool), each run with the early start armed: the same outcomes, and the run really did start early."""
    import inspect

    made = []
    original_init = speculation.SpeculationGate.__init__

    def counting_init(self):
        made.append(1)
        original_init(self)

    monkeypatch.setattr(speculation.SpeculationGate, "__init__", counting_init)
    monkeypatch.setattr(ScriptedLoop, "speculation_gate", True, raising=False)
    monkeypatch.setattr(refusal_tests.RefusedThenRescued, "speculation_gate", True, raising=False)
    for mod in (stream_tests, quiet_tests, refusal_tests):
        monkeypatch.setattr(mod, "ask", lambda *a, _ask=ask, **kw: _ask(*a, **{**kw, "voice_router_parallel": True}))
    test = getattr(module, name)
    # A scenario written for the plain door gets the streaming door's sink around it (only there is the early start
    # armed); one that sets its own sink keeps it.
    heard = []
    token = VOICE_STREAM_SINK.set(heard.append)
    try:
        test(monkeypatch) if inspect.signature(test).parameters else test()
    finally:
        VOICE_STREAM_SINK.reset(token)
    assert made, "the early start was armed on this turn"



def test_a_raise_between_the_early_start_and_the_verdict_stops_the_early_run_at_once(monkeypatch, parked):
    gates = []
    original_init = speculation.SpeculationGate.__init__

    def keep(self):
        original_init(self)
        gates.append(self)

    monkeypatch.setattr(speculation.SpeculationGate, "__init__", keep)

    def broken(*args, **kwargs):
        raise RuntimeError("the grace-window check broke")

    monkeypatch.setattr(service, "_conversation_in_flight", broken)
    ran, log = [], []
    loop = real_loop(Script(reply=early_tool_call, log=log), tools=[probe_tool(ran)])

    def router(_t):
        parked.wait(2.0)
        return RouteDecision(route="chat", ack="", unaddressed=True)     # weak: the grace window is consulted

    with pytest.raises(RuntimeError, match="grace-window"):
        voice_ask(loop, router, thread="voice:raise")
    assert gates and gates[0].abandoned, "abandoned on the way out, not left to time out"
    time.sleep(0.2)
    assert ran == [] and log == [True]


# ---- the CLI process: ended for sure, found by the SDK's real names ----------------------------------------------

def test_the_cli_process_is_found_through_the_real_sdk_classes():
    """cli_process reads the SDK's private names (client._transport._process). A rename in the SDK fails here
    instead of turning the SIGTERM and the kill into silent no-ops."""
    import inspect

    import anyio.abc
    from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
    from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

    client = ClaudeSDKClient(options=ClaudeAgentOptions())
    assert "_transport" in vars(client), "ClaudeSDKClient still keeps its transport as _transport"
    import claude_agent_sdk.client as sdk_client

    assert "self._transport = SubprocessCLITransport(" in inspect.getsource(sdk_client)
    transport = SubprocessCLITransport(prompt="", options=ClaudeAgentOptions())
    assert "_process" in vars(transport), "the transport still keeps its process as _process"
    assert "self._process = await anyio.open_process(" in inspect.getsource(SubprocessCLITransport)
    for name in ("terminate", "kill", "wait", "returncode"):
        assert hasattr(anyio.abc.Process, name)

    class Proc:
        returncode = None

    transport._process = Proc()
    client._transport = transport
    assert oauth_model.cli_process(client) is transport._process


def test_a_cli_that_outlives_its_disconnect_is_killed(monkeypatch):
    events = []

    class Stubborn:
        returncode = None

        def terminate(self):
            events.append("terminate")          # ignored, as under heavy swap

        def kill(self):
            events.append("kill")
            self.returncode = -9

        async def wait(self):
            events.append("reaped")

    class Client:
        def __init__(self):
            self._transport = type("Transport", (), {"_process": Stubborn()})()

        async def interrupt(self):
            events.append("interrupt")

        async def disconnect(self):
            events.append("disconnect")         # returns with the process still running

    pool = oauth_model._WarmClient("m", [], turn_timeout_s=20.0)
    for interrupt in (True, False):
        events.clear()
        asyncio.run_coroutine_threadsafe(pool._discard((Client(), "/nonexistent-aerys-test-dir"),
                                                       interrupt=interrupt), pool._loop).result(5)
        assert events[-2:] == ["kill", "reaped"], events


def test_an_abandoned_run_never_starts_a_call_on_the_plain_pool():
    pool = ParkedPool()
    gate = speculation.SpeculationGate()
    gate.abandon()
    worker, result = run_in_gate(gate, lambda: pool.ask("hi"))
    worker.join(5.0)
    assert isinstance(result.get("err"), speculation.SpeculationAbandoned) and pool.calls == 0


def test_a_failing_held_write_never_leaves_the_gate_undecided():
    gate = speculation.SpeculationGate()
    landed = []
    gate.commit(lambda: (_ for _ in ()).throw(RuntimeError("bad write")))
    gate.commit(lambda: landed.append("next"))
    assert gate.adopt() is True
    assert gate.decided and gate.adopted and landed == ["next"]


# ---- one new CLI at a time per turn ------------------------------------------------------------------------------

def spare_watch(monkeypatch):
    """A pool whose real _turn runs on a fake client, with its next-process start recorded."""
    events = []

    class Client:
        _transport = None

        async def query(self, prompt, session_id=None):
            events.append("query")

        async def receive_response(self):
            await asyncio.Event().wait()
            yield None

        async def interrupt(self):
            pass

        async def disconnect(self):
            events.append("disconnect")

    pool = oauth_model._WarmClient("m", [], turn_timeout_s=20.0, partial=True)

    async def take():
        return Client(), "/nonexistent-aerys-test-dir"

    monkeypatch.setattr(pool, "_take", take)
    monkeypatch.setattr(pool, "_prewarm", lambda: events.append("prewarm"))
    return pool, events


def test_an_abandoned_streamed_run_starts_its_next_cli_only_once_the_turn_settles(monkeypatch):
    pool, events = spare_watch(monkeypatch)
    gate = speculation.SpeculationGate()
    worker, result = run_in_gate(gate, lambda: list(pool.ask_stream("hi")))
    assert wait_until(lambda: "query" in events)
    assert "prewarm" not in events, "no new CLI while the router decides"
    gate.abandon()
    worker.join(5.0)
    time.sleep(0.3)
    assert "prewarm" not in events, "nor while the turn's action call runs"
    gate.settle()                               # the action call is done
    assert wait_until(lambda: "prewarm" in events, 2.0)


def test_without_a_settle_the_next_cli_starts_a_few_seconds_after_the_verdict(monkeypatch):
    monkeypatch.setattr(speculation, "SETTLE_AFTER_S", 0.3)
    pool, events = spare_watch(monkeypatch)
    gate = speculation.SpeculationGate()
    worker, _ = run_in_gate(gate, lambda: list(pool.ask_stream("hi")))
    assert wait_until(lambda: "query" in events)
    gate.abandon()
    worker.join(5.0)
    assert "prewarm" not in events
    assert wait_until(lambda: "prewarm" in events, 2.0)


def test_a_kept_run_starts_the_next_cli_at_once(monkeypatch):
    pool, events = spare_watch(monkeypatch)
    gate = speculation.SpeculationGate()
    run_in_gate(gate, lambda: list(pool.ask_stream("hi")))
    assert wait_until(lambda: "query" in events) and "prewarm" not in events
    gate.adopt()
    assert wait_until(lambda: "prewarm" in events, 2.0)


def test_the_turn_settles_only_after_its_action_call_has_finished(monkeypatch, parked):
    marks = []
    original_settle = speculation.SpeculationGate.settle

    def settle(self):
        marks.append(("settle", time.monotonic()))
        original_settle(self)

    monkeypatch.setattr(speculation.SpeculationGate, "settle", settle)

    def reply(messages, early):
        if early:
            return early_tool_call(messages, early)
        time.sleep(0.2)                                     # the action call takes a while
        marks.append(("action_call", time.monotonic()))
        return early_tool_call(messages, early)

    ran, turns = [], []
    loop = real_loop(Script(reply=reply, log=[]), tools=[probe_tool(ran), echo])
    voice_ask(loop, lambda _t: (parked.wait(5.0), verdict("action"))[1], thread="voice:settle", turns=turns)
    assert wait_until(lambda: turns and any(m[0] == "settle" for m in marks), 5.0)
    first_settle = next(t for kind, t in marks if kind == "settle")
    last_call = max(t for kind, t in marks if kind == "action_call")
    assert first_settle >= last_call, "the pool's next CLI waits for the turn's own call"
