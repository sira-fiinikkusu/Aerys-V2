"""#147: her model wrapper hands her words over as they are written. Offline: the SDK boundary is faked."""

import claude_agent_sdk
import pytest
from claude_agent_sdk.types import StreamEvent, TextBlock, ToolUseBlock
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from aerys_v2 import oauth_model as om
from aerys_v2.oauth_model import ClaudeOAuthChatModel, OAuthBackendError, _stream_piece


def _delta(text: str) -> StreamEvent:
    return StreamEvent(uuid="u", session_id="s",
                       event={"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}})


def _start(kind: str) -> StreamEvent:
    return StreamEvent(uuid="u", session_id="s",
                       event={"type": "content_block_start", "index": 0, "content_block": {"type": kind}})


def _result(text: str | None, **kw):
    return claude_agent_sdk.ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
                                          num_turns=1, session_id="cli", result=text, **kw)


def _assistant(*blocks):
    return claude_agent_sdk.AssistantMessage(content=list(blocks), model="m")


def fake_sdk(monkeypatch, scripts: list):
    """Each connected process plays the next script: a list of messages, or an exception to raise mid-stream
    (an Exception instance in the list is raised at that point)."""
    made = []

    class FakeClient:
        def __init__(self, options=None):
            self.options = options
            made.append(self)

        async def connect(self):
            pass

        async def disconnect(self):
            pass

        async def query(self, prompt, session_id="default"):
            self.script = scripts.pop(0) if scripts else [_result("")]

        async def receive_response(self):
            for item in self.script:
                if isinstance(item, Exception):
                    raise item
                yield item

    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", FakeClient)
    om._CLIENTS.clear()
    return made


@pytest.fixture(autouse=True)
def _fresh_pools():
    yield
    for client in list(om._CLIENTS.values()):
        client.close()
    om._CLIENTS.clear()


def test_stream_piece_reads_only_her_answer_text():
    assert _stream_piece(_delta("hi").event) == ("text", "hi")
    assert _stream_piece(_start("tool_use").event) == ("tool", "")
    assert _stream_piece(_start("text").event) == (None, "")
    assert _stream_piece({"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hm"}}) == (None, "")
    assert _stream_piece({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{"}}) == (None, "")
    assert _stream_piece({"type": "message_stop"}) == (None, "") and _stream_piece(None) == (None, "")


def test_only_the_partial_pool_asks_the_process_for_partial_messages(monkeypatch):
    made = fake_sdk(monkeypatch, [])
    plain = om.warm_client_for("claude-sonnet-5", [], 5)
    partial = om.warm_client_for("claude-sonnet-5", [], 5, partial=True)
    assert plain is not partial and om.warm_client_for("claude-sonnet-5", [], 5) is plain
    plain._run(plain._connect())
    partial._run(partial._connect())
    assert [c.options.include_partial_messages for c in made] == [False, True]
    with pytest.raises(OAuthBackendError):
        next(plain.ask_stream("x"))           # a plain pool never streams


def test_words_arrive_as_written_and_the_last_item_is_the_whole_turn(monkeypatch):
    fake_sdk(monkeypatch, [[_start("text"), _delta("Hel"), _delta("lo. "), _delta("Rain later."),
                            _assistant(TextBlock(text="Hello. Rain later.")),
                            _result("Hello. Rain later.", usage={"input_tokens": 3, "output_tokens": 5})]])
    pool = om.warm_client_for("claude-sonnet-5", [], 5, partial=True)
    got = list(pool.ask_stream("hi"))
    assert got[:-1] == ["Hel", "lo. ", "Rain later."]
    text, calls, meta = got[-1]
    assert text == "Hello. Rain later." and calls == [] and meta["usage"]["output_tokens"] == 5


def test_text_after_a_tool_call_begins_is_never_handed_over(monkeypatch):
    call = ToolUseBlock(id="t1", name=f"{om.MCP_PREFIX}lights", input={"on": False})
    fake_sdk(monkeypatch, [[_delta("One sec. "), _start("tool_use"), _delta("(deferred) I could not"),
                            _assistant(TextBlock(text="One sec. "), call, TextBlock(text="(deferred) I could not")),
                            _result(None)]])
    pool = om.warm_client_for("claude-sonnet-5", [], 5, partial=True)
    got = list(pool.ask_stream("lights off"))
    assert got[:-1] == ["One sec. "]
    text, calls, _ = got[-1]
    assert text == "One sec. " and [c["name"] for c in calls] == ["lights"]


def test_what_the_stream_missed_is_handed_over_at_the_end(monkeypatch):
    """A process that sent no partial events at all (or fewer) still gives the whole answer, once."""
    fake_sdk(monkeypatch, [[_delta("Hello"), _assistant(TextBlock(text="Hello there.")), _result("Hello there.")],
                           [_assistant(TextBlock(text="All of it.")), _result("All of it.")]])
    pool = om.warm_client_for("claude-sonnet-5", [], 5, partial=True)
    first = list(pool.ask_stream("a"))
    assert first[:-1] == ["Hello", " there."] and first[-1][0] == "Hello there."
    second = list(pool.ask_stream("b"))
    assert second[:-1] == ["All of it."] and second[-1][0] == "All of it."


def test_when_the_finished_text_differs_the_turn_keeps_what_was_said(monkeypatch):
    """Words already out cannot be taken back: the turn's text is what was streamed, never a second version."""
    fake_sdk(monkeypatch, [[_delta("It is sunny."), _assistant(TextBlock(text="Rewritten.")), _result("Rewritten.")]])
    pool = om.warm_client_for("claude-sonnet-5", [], 5, partial=True)
    got = list(pool.ask_stream("a"))
    assert got[:-1] == ["It is sunny."] and got[-1][0] == "It is sunny."


def test_a_dead_process_is_retried_only_before_any_word_is_out(monkeypatch):
    made = fake_sdk(monkeypatch, [[RuntimeError("process died")],
                                  [_delta("Fine."), _assistant(TextBlock(text="Fine.")), _result("Fine.")]])
    pool = om.warm_client_for("claude-sonnet-5", [], 5, partial=True)
    got = list(pool.ask_stream("a"))
    assert got[:-1] == ["Fine."] and len([c for c in made if hasattr(c, "script")]) == 2

    made = fake_sdk(monkeypatch, [[_delta("Half a sen"), RuntimeError("process died")],
                                  [_delta("NEVER"), _result("NEVER")]])
    pool = om.warm_client_for("claude-sonnet-5", [], 5, partial=True)
    heard = []
    with pytest.raises(OAuthBackendError, match="not retried"):
        for item in pool.ask_stream("a"):
            heard.append(item)
    assert heard == ["Half a sen"]
    assert len([c for c in made if hasattr(c, "script")]) == 1, "a second process must not say it again"


# ---- the chat model ---------------------------------------------------------------------------------------------

MSGS = [SystemMessage(content="s"), HumanMessage(content="ping")]
CALL = {"name": "lights", "args": {"on": False, "room": "office"}, "id": "t1", "type": "tool_call"}
META = {"model": "claude-sonnet-5", "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 4, "cache_read_input_tokens": 90}}


def _same_answer(streamed, whole: AIMessage):
    assert streamed.content == whole.content
    assert [(c["name"], c["args"], c["id"]) for c in streamed.tool_calls] == \
           [(c["name"], c["args"], c["id"]) for c in whole.tool_calls]
    assert streamed.usage_metadata == whole.usage_metadata
    for key, value in whole.response_metadata.items():
        assert streamed.response_metadata.get(key) == value, key


@pytest.mark.parametrize("pieces,final", [
    (["Hello. ", "Rain later."], ("Hello. Rain later.", [], META)),
    ([], ("", [CALL], META)),
    (["One sec. "], ("One sec. ", [CALL, {**CALL, "id": "t2"}], META)),
    ([], ("", [CALL, {**CALL, "id": None}], META)),                    # a malformed call is dropped in both
])
def test_the_streamed_answer_is_the_answer_generate_gives(monkeypatch, pieces, final):
    model = ClaudeOAuthChatModel(model="claude-sonnet-5")
    monkeypatch.setattr(model, "_query", lambda prompt: final)
    monkeypatch.setattr(model, "_query_stream", lambda prompt: iter([*pieces, final]))
    whole = model.invoke(MSGS)
    chunks = list(model.stream(MSGS))
    streamed = chunks[0]
    for chunk in chunks[1:]:
        streamed = streamed + chunk
    _same_answer(streamed, whole)
    assert [c.content for c in chunks if c.content] == pieces


def test_a_plain_call_never_touches_the_stream_path(monkeypatch):
    model = ClaudeOAuthChatModel(model="claude-sonnet-5")
    monkeypatch.setattr(model, "_query", lambda prompt: "pong")

    def never(prompt):
        raise AssertionError("invoke without a stream listener must use _generate")

    monkeypatch.setattr(model, "_query_stream", never)
    assert model.invoke(MSGS).content == "pong"


def test_a_forced_tool_pass_is_not_streamed(monkeypatch):
    """Its retry and its honest-refusal line live in _generate; nothing it writes is spoken."""
    model = ClaudeOAuthChatModel(model="claude-sonnet-5").bind_tools(
        [{"type": "function", "function": {"name": "lights", "description": "d",
                                           "parameters": {"type": "object", "properties": {}}}}], tool_choice="any")
    asked = []

    def query(prompt):
        asked.append(prompt)
        return "The light is off.", [], {}          # a text answer on a forced pass: refused twice

    monkeypatch.setattr(model, "_query", query)
    monkeypatch.setattr(model, "_query_stream", lambda prompt: (_ for _ in ()).throw(AssertionError("streamed")))
    chunks = list(model.stream(MSGS))
    text = "".join(c.content for c in chunks)
    assert text == om._FORCED_REFUSED_LINE and len(asked) == 2


def test_a_refused_cache_mark_asks_once_more_unmarked_only_before_any_word(monkeypatch):
    model = ClaudeOAuthChatModel(model="claude-sonnet-5")
    seen = []

    def stream(prompt):
        marked = any("cache_control" in b for b in prompt)
        seen.append(marked)
        if marked:
            raise om.CacheMarkRefused("400 cache_control")
        yield "pong"
        yield ("pong", [], {})

    monkeypatch.setattr(model, "_query_stream", stream)
    history = [SystemMessage(content="s"), HumanMessage(content="hi"), AIMessage(content="hey"), HumanMessage(content="p")]
    assert "".join(c.content for c in model.stream(history)) == "pong" and seen == [True, False]


# ---- under her agent loop ---------------------------------------------------------------------------------------

def test_the_agent_loop_streams_only_when_asked(monkeypatch):
    """The real create_agent: graph.stream(stream_mode=messages) reaches _stream; graph.invoke stays on _generate."""
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessageChunk

    model = ClaudeOAuthChatModel(model="claude-sonnet-5")
    used = []

    def query(prompt):
        used.append("whole")
        return "Hello. Rain later.", [], {}

    def query_stream(prompt):
        used.append("stream")
        yield "Hello. "
        yield "Rain later."
        yield ("Hello. Rain later.", [], {})

    monkeypatch.setattr(ClaudeOAuthChatModel, "_query", lambda self, prompt: query(prompt))
    monkeypatch.setattr(ClaudeOAuthChatModel, "_query_stream", lambda self, prompt: query_stream(prompt))
    graph = create_agent(model, tools=[])

    out = graph.invoke({"messages": [HumanMessage(content="hi")]})
    assert used == ["whole"] and out["messages"][-1].content == "Hello. Rain later."

    used.clear()
    heard, last = [], None
    for mode, payload in graph.stream({"messages": [HumanMessage(content="hi")]}, stream_mode=["messages", "values"]):
        if mode == "messages":
            chunk, _meta = payload
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                heard.append(chunk.content)
        else:
            last = payload
    assert used == ["stream"] and heard == ["Hello. ", "Rain later."]
    assert last["messages"][-1].content == "Hello. Rain later."


def test_a_refused_cache_mark_after_words_are_out_is_not_asked_again(monkeypatch):
    model = ClaudeOAuthChatModel(model="claude-sonnet-5")
    calls = []

    def stream(prompt):
        calls.append(1)
        yield "Half. "
        raise om.CacheMarkRefused("400 cache_control")

    monkeypatch.setattr(model, "_query_stream", stream)
    heard = []
    with pytest.raises(om.CacheMarkRefused):
        for chunk in model.stream(MSGS):
            heard.append(chunk.content)
    assert heard == ["Half. "] and calls == [1]


def test_a_listener_that_leaves_early_frees_the_pool_at_once(monkeypatch):
    """The pool's lock is held while a turn streams; a listener that stops must not keep it until garbage collection."""
    fake_sdk(monkeypatch, [[_delta("One. "), _delta("Two. "), _assistant(TextBlock(text="One. Two. ")), _result("One. Two. ")],
                           [_delta("Again."), _assistant(TextBlock(text="Again.")), _result("Again.")]])
    model = ClaudeOAuthChatModel(model="claude-sonnet-5", turn_timeout_s=5)
    gen = model._stream(MSGS)
    assert next(gen).message.content == "One. "
    keep_a_reference = gen                      # still referenced: only close() can free the lock
    gen.close()
    pool = om.warm_client_for("claude-sonnet-5", [], 5, partial=True)
    assert pool._lock.acquire(timeout=1.0), "the pool is free for the next turn"
    pool._lock.release()
    assert keep_a_reference is gen
    assert "".join(c.message.content for c in model._stream(MSGS)) == "Again."


def test_a_turn_that_trickles_past_its_deadline_is_stopped(monkeypatch):
    """The deadline is checked while words are flowing too, and the reader does not outlive it."""
    import asyncio

    class Trickle:
        def __init__(self, options=None):
            pass

        async def connect(self):
            pass

        async def disconnect(self):
            pass

        async def query(self, prompt, session_id="default"):
            pass

        async def receive_response(self):
            while True:
                await asyncio.sleep(0.02)
                yield _delta("la ")

    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", Trickle)
    om._CLIENTS.clear()
    pool = om.warm_client_for("claude-sonnet-5", [], 0.3, partial=True)
    heard = []
    with pytest.raises(OAuthBackendError, match="exceeded"):
        for item in pool.ask_stream("x"):
            heard.append(item)
    assert heard and all(h == "la " for h in heard)
    assert pool._lock.acquire(timeout=1.0), "the pool is free again"
    pool._lock.release()
