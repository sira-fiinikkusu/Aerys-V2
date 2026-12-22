"""What a Claude refusal (stop_reason "refusal") becomes, end to end, on the code as it is.

The refusal message here is made by the REAL backends, not written by hand: langchain-anthropic's own parser
(the metered ChatAnthropic) and the oauth backend's own turn (_WarmClient._turn over a fake SDK client). Each is
then played through service.ask on the voice banter path (the streaming #147 door) and the typed chat path.

What it pins (a characterization, read from the code first): nothing on these paths looks at stop_reason. The
words written before the refusal are spoken, returned and written to her thread as her own reply, and the turn's
record carries no mark that the model refused. If refusal handling is added, this test fails on purpose: flip it.
"""

import json
import time

import anthropic
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, AIMessageChunk

import aerys_v2.service as service
from aerys_v2.factory import build_graph
from aerys_v2.service import VOICE_STREAM_SINK, ask
from test_action_orchestration import CHRIS, chat_router, fake_model

#: What a refusal mid-answer leaves behind: words the model began, then stop_reason "refusal".
PARTIAL = "Here is how that works. The first step is to"


def refusal_from_anthropic_api() -> AIMessage:
    """The metered path: langchain-anthropic's own parser, given the API's refusal response."""
    raw = anthropic.types.Message(
        id="msg_refusal", type="message", role="assistant", model="claude-test",
        content=[{"type": "text", "text": PARTIAL}], stop_reason="refusal", stop_sequence=None,
        usage={"input_tokens": 10, "output_tokens": 9})
    return ChatAnthropic(model="claude-test", api_key="sk-test")._format_output(raw).generations[0].message


def refusal_from_oauth_backend(monkeypatch) -> AIMessage:
    """The oauth path: ClaudeOAuthChatModel over a _WarmClient whose SDK client ends the turn with a refusal
    (the same fake client shape as test_oauth_tools)."""
    import claude_agent_sdk

    import aerys_v2.oauth_model as om

    class RefusingClient:
        def __init__(self, options=None):
            self.options = options

        async def connect(self):
            pass

        async def disconnect(self):
            pass

        async def query(self, prompt, session_id="default"):
            pass

        async def receive_response(self):
            yield claude_agent_sdk.AssistantMessage(content=[claude_agent_sdk.types.TextBlock(text=PARTIAL)],
                                                    model="m", stop_reason="refusal")
            # The real dataclass: a SimpleNamespace(__class__=...) stand-in is not an instance to _turn's
            # isinstance check, and the result branch (where stop_reason is read) would never run.
            yield claude_agent_sdk.ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1,
                                                 is_error=False, num_turns=1, session_id="cli-1",
                                                 stop_reason="refusal", result=PARTIAL)

    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", RefusingClient)
    model = om.ClaudeOAuthChatModel(model="claude-test")
    object.__setattr__(model, "_warm", om._WarmClient("claude-test", turn_timeout_s=5))
    return model.invoke("is it going to rain?")


class OneReplyLoop:
    """An action graph whose one model pass is MESSAGE, streamed in pieces the way the real loop streams."""

    def __init__(self, message: AIMessage):
        self.message = message

    def invoke(self, inp, config):
        return {"messages": [*inp["messages"], self.message]}

    def stream(self, inp, config, stream_mode=None):
        yield "values", {"messages": list(inp["messages"])}
        text = self.message.text
        for i in range(0, len(text), 5):
            yield "messages", (AIMessageChunk(content=text[i:i + 5], id="run-1"), {"langgraph_node": "model"})
        yield "values", {"messages": [*inp["messages"], self.message]}


@pytest.mark.parametrize("path", ["voice_banter", "typed_chat"])
@pytest.mark.parametrize("source", ["anthropic_api", "oauth_backend"])
def test_a_refusal_is_treated_as_her_real_reply(monkeypatch, source, path):
    refusal = refusal_from_anthropic_api() if source == "anthropic_api" else refusal_from_oauth_backend(monkeypatch)
    # What the backends hand the brain: no exception, an ordinary AIMessage with the partial words, and the
    # refusal visible ONLY as response_metadata (so the local lifeboat never fires: it waits for a raise).
    assert isinstance(refusal, AIMessage) and refusal.text == PARTIAL
    assert refusal.response_metadata.get("stop_reason") == "refusal"

    turns, said = [], []
    if path == "voice_banter":
        monkeypatch.setattr(service, "VOICE_HANDOFF_S", 5.0)
        graph = build_graph(fake_model("never used"), soul="s")
        thread = f"voice:refusal-{source}"
        token = VOICE_STREAM_SINK.set(said.append)          # the live streaming door (#147)
        try:
            out = ask(graph, "is it going to rain?", identity={**CHRIS, "device_id": "dev-office", "voice": True},
                      thread_id=thread, router=chat_router, action_graph=OneReplyLoop(refusal),
                      followup_router=lambda text, device: None, record_turn=turns.append)
        finally:
            VOICE_STREAM_SINK.reset(token)
        assert "".join(said) == PARTIAL, "the refused words were spoken aloud"
    else:
        graph = build_graph(fake_model(refusal), soul="s")
        thread = f"discord:refusal-{source}"
        out = ask(graph, "is it going to rain?", identity=CHRIS, thread_id=thread, record_turn=turns.append)

    assert out == PARTIAL, "the refused words are the turn's reply"
    deadline = time.monotonic() + 3
    while not turns and time.monotonic() < deadline:        # the record may fire off the hot path
        time.sleep(0.02)
    msgs = graph.get_state({"configurable": {"thread_id": thread}}).values["messages"]
    mine = msgs[-1]
    assert [m.content for m in msgs] == ["is it going to rain?", PARTIAL], "written to her thread as her reply"
    assert isinstance(mine, AIMessage)
    row = turns[-1]
    assert row["raw_reply"] == PARTIAL and row["emitted_reply"] == PARTIAL
    marks = json.loads(row["degraded"]) if row.get("degraded") else []    # the row carries it as a JSON string
    assert isinstance(marks, list)
    assert not any("refus" in m for m in marks), f"no record of the refusal on the turn: {marks}"
    assert service.EMPTY_REPLY_MARKER not in marks
    # Where the evidence survives at all: the typed chat graph checkpoints the model's own message, so
    # stop_reason rides along on the stored message. The voice banter path rewrites the reply through
    # _action_reply (a fresh AIMessage), so on the voice thread the refusal leaves no trace.
    if path == "typed_chat":
        assert mine.response_metadata.get("stop_reason") == "refusal"
    else:
        assert "stop_reason" not in (mine.response_metadata or {})
