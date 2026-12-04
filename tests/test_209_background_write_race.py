"""#209 (Codex 11/15, finding 6): a background writer's update_state on his thread can be lost when it lands while a
turn on the same thread is running. LangGraph OSS has no per-thread concurrency control (the official "double
texting" strategies live in LangSmith Agent Server only), so this repro stays red until her code serializes writes
per thread. strict xfail: the day it passes, this test fails and says so."""
import threading

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph


@pytest.mark.xfail(strict=True, reason="#209: a background line written mid-turn falls off his thread")
def test_a_background_line_written_mid_turn_stays_in_his_thread():
    entered, release, armed = threading.Event(), threading.Event(), threading.Event()

    def chat(state):
        if armed.is_set():                   # only the turn under test pauses mid-node
            entered.set()
            release.wait(5)
        return {"messages": [AIMessage(content="normal reply")]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    graph = builder.compile(checkpointer=MemorySaver())
    conf = {"configurable": {"thread_id": "person:u1"}}
    graph.invoke({"messages": [HumanMessage(content="earlier")]}, conf)
    armed.set()

    turn = threading.Thread(target=lambda: graph.invoke({"messages": [HumanMessage(content="question")]}, conf))
    turn.start()
    assert entered.wait(5)
    graph.update_state(conf, {"messages": [AIMessage(content="DJ line")]})      # the background writer
    release.set()
    turn.join(10)
    contents = [m.content for m in graph.get_state(conf).values["messages"]]
    assert "DJ line" in contents and "normal reply" in contents
