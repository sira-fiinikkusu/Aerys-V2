"""Stable prefix, original checkpoint, and per-turn context at the live request."""
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from aerys_v2.factory import build_action_graph, build_graph
from aerys_v2.history import BACKGROUND_CLOSE, BACKGROUND_OPEN, TURN_BLOCK_KEY


class Recorder:
    def __init__(self, replies=None):
        self.prompts = []
        self.replies = iter(replies or [AIMessage(content="reply")])

    def invoke(self, messages):
        self.prompts.append(messages)
        return next(self.replies)


@pytest.mark.parametrize("action", [False, True])
@pytest.mark.parametrize("content", ["original request", [
    {"type": "text", "text": "original request"},
    {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}},
]])
def test_static_history_dynamic_layout_preserves_state(monkeypatch, action, content):
    monkeypatch.setattr("aerys_v2.factory._where_when_line", lambda *_: "\nCLOCK_SENTINEL")
    model = Recorder()
    kwargs = dict(context_fn=lambda *_: "KNOWLEDGE_SENTINEL")
    kwargs["context_trailing"] = True
    graph = (build_action_graph(model, "SOUL_SENTINEL", [], overlay="OVERLAY_SENTINEL", **kwargs)
             if action else build_graph(model, "SOUL_SENTINEL", **kwargs))
    current = HumanMessage(content=deepcopy(content), id="current", name="caller",
                           additional_kwargs={"content_privacy": "private", "extra": "kept"})
    before = current.model_dump()
    prior = [HumanMessage(content="earlier", id="earlier"), AIMessage(content="earlier reply")]
    config = {"configurable": {"thread_id": "layout", "identity": {"privacy_context": "private"}}}
    result = graph.invoke({"messages": [*prior, current]}, config)
    system, *shown = model.prompts[0]
    assert isinstance(system.content, str)
    assert "SOUL_SENTINEL" in system.content
    assert ("OVERLAY_SENTINEL" if action else "Your conversation memory is durable") in system.content
    assert "CLOCK_SENTINEL" not in system.content
    assert "KNOWLEDGE_SENTINEL" not in system.content
    # v5: the background rides ahead of his previous exchange (a copy of it), his message carries this
    # turn's instructions, then his words
    assert shown[1] == prior[1]
    earlier = shown[0]
    assert earlier is not prior[0] and earlier.id == prior[0].id and prior[0].content == "earlier"
    assert earlier.content[0][TURN_BLOCK_KEY] == "background"
    assert earlier.content[1:] == [{"type": "text", "text": "earlier"}]
    context = earlier.content[0]["text"]
    marker = context.split("\n", 1)[0][len(BACKGROUND_OPEN):]
    assert context.startswith(BACKGROUND_OPEN + marker + "\n") and context.endswith("\n" + BACKGROUND_CLOSE + marker)
    assert len(marker) == 8
    assert context.index("The current caller") < context.index("KNOWLEDGE_SENTINEL") < context.index("CLOCK_SENTINEL")
    augmented = shown[-1]
    assert isinstance(augmented, HumanMessage)
    assert isinstance(augmented.content, list)
    expected = [{"type": "text", "text": content}] if isinstance(content, str) else content
    assert augmented.content[0][TURN_BLOCK_KEY] == "instructions"
    assert augmented.content[1:] == expected
    assert augmented.id == current.id and augmented.name == current.name
    assert augmented.additional_kwargs == current.additional_kwargs
    assert augmented is not current
    assert current.model_dump() == before
    assert result["messages"][-2].model_dump() == before
    if not action:
        assert graph.get_state(config).values["messages"][-2].model_dump() == before


@pytest.mark.parametrize("action", [False, True])
def test_no_human_keeps_dynamic_context_in_system(monkeypatch, action):
    monkeypatch.setattr("aerys_v2.factory._where_when_line", lambda *_: "\nCLOCK_SENTINEL")
    model = Recorder()
    kwargs = dict(context_fn=lambda *_: "KNOWLEDGE_SENTINEL")
    kwargs["context_trailing"] = True
    graph = build_action_graph(model, "soul", [], **kwargs) if action else build_graph(model, "soul", **kwargs)
    graph.invoke({"messages": []}, {"configurable": {"thread_id": "empty"}})
    assert "CLOCK_SENTINEL" in model.prompts[0][0].content
    assert "KNOWLEDGE_SENTINEL" in model.prompts[0][0].content


def test_action_loop_augments_current_once_each_pass(monkeypatch):
    monkeypatch.setattr("aerys_v2.factory._where_when_line", lambda *_: "\nCLOCK_SENTINEL")
    @tool
    def read_status() -> str:
        """Read a fake status."""
        return "ready"
    model = Recorder([AIMessage(content="", tool_calls=[{"id": "t", "name": "read_status", "args": {}}]),
                      AIMessage(content="ready")])
    graph = build_action_graph(model, "soul", [read_status], context_trailing=True)
    current = HumanMessage(content="status?", id="request", additional_kwargs={"content_privacy": "private"})
    result = graph.invoke({"messages": [current]}, {"configurable": {"identity": {"privacy_context": "private"}}})
    assert len(model.prompts) == 2
    assert model.prompts[0][1].content == model.prompts[1][1].content
    assert len(model.prompts[1][1].content) == 3     # background, this turn's instructions, his words
    assert [m.type for m in model.prompts[1]] == ["system", "human", "ai", "tool"]
    assert result["messages"][0] == current


@pytest.mark.parametrize("action", [False, True])
def test_default_layout_keeps_context_in_the_system_prompt(monkeypatch, action):
    # 2026-09-19 16:55 live: with the context trailing the current message she
    # answered the context instead of the owner. The default is the old layout.
    monkeypatch.setattr("aerys_v2.factory._where_when_line", lambda *_: "\nCLOCK_SENTINEL")
    model = Recorder()
    kwargs = dict(context_fn=lambda *_: "KNOWLEDGE_SENTINEL")
    graph = build_action_graph(model, "soul", [], **kwargs) if action else build_graph(model, "soul", **kwargs)
    current = HumanMessage(content="hello there", id="c")
    graph.invoke({"messages": [current]}, {"configurable": {"thread_id": "default", "identity": {"privacy_context": "private"}}})
    system, *shown = model.prompts[0]
    assert isinstance(system.content, str)
    assert "CLOCK_SENTINEL" in system.content and "KNOWLEDGE_SENTINEL" in system.content
    assert shown[-1] is current or shown[-1].content == "hello there"
    assert isinstance(shown[-1].content, str)


def test_chat_prompt_forbids_invented_promises_and_pending_items():
    """Aerys-V2 #1 (Chris approved 2026-10-10 13:57): the measured slip class is a
    claim of a prior promise or a pending item nobody made ("I'm still waiting on
    that photo you promised of Eevee"). The chat prompt carries one honesty line
    against it; a per-turn gate was measured and declined (it would bounce two
    true claims for every false one)."""
    model = Recorder()
    graph = build_graph(model, "SOUL_SENTINEL")
    graph.invoke({"messages": [HumanMessage(content="hi", id="h")]},
                 {"configurable": {"thread_id": "commitment-line"}})
    system = model.prompts[0][0].content
    assert "Never say that someone promised, agreed to or owes you something" in system
    assert "still waiting on something from them" in system
    assert "If you are not sure, ask instead of asserting it." in system


def test_chat_prompt_treats_an_unseen_detail_from_before_as_a_hunch():
    """Her gap 208 (her own reflection, 11/29): "I state remembered details as fact without a lookup." The
    conversational mode has no search, so the line there is: ask it or say you think so, no day or time on it.
    The owner read the wording first (11/30). The with-search wording must NOT be here: it tells her to look."""
    from aerys_v2.factory import VOLUNTEERED_RECALL_NO_SEARCH, VOLUNTEERED_RECALL_WITH_SEARCH
    model = Recorder()
    graph = build_graph(model, "SOUL_SENTINEL")
    graph.invoke({"messages": [HumanMessage(content="hi", id="h")]},
                 {"configurable": {"thread_id": "hunch-line"}})
    system = model.prompts[0][0].content
    assert VOLUNTEERED_RECALL_NO_SEARCH.rstrip() in system
    assert "A detail from before that is not in front of you is a hunch" in system
    assert "don't put a day or a time on it" in system
    assert VOLUNTEERED_RECALL_WITH_SEARCH not in system and "come back from a lookup" not in system
    # her gap 209: an unclear name or word in front of her is asked about, not filled in (once)
    from aerys_v2.factory import ASK_DONT_FILL
    assert system.count(ASK_DONT_FILL) == 1
    # under its own lead-in, after the memory line (it is about the message now, not earlier talks)
    assert system.index("About the message in front of you: " + ASK_DONT_FILL) > system.index(VOLUNTEERED_RECALL_NO_SEARCH.rstrip())
    # the owner's words, whole (a drift in any part of the line fails here)
    assert VOLUNTEERED_RECALL_NO_SEARCH == (
        "You can't look anything up in this turn. A detail from before that is not in front of you is a hunch: "
        "ask it or say you think so, and don't put a day or a time on it. ")
    # Review 11/30: it sits LAST, after the handoff rule and named as being about her own memory, so "can't look
    # anything up" is never read against "it can be looked up, so hand it off" (current information).
    assert system.index("it can be looked up, so hand it off") < system.index("never anywhere but the very start of a reply.") \
        < system.index("About your own memory of earlier talks: You can't look anything up in this turn.")
    assert "If you are not sure, ask instead of asserting it. When the request needs any" in system
