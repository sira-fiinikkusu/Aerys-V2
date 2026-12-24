"""Small fakes for test_readthrough_1224_turns.py."""
import time

from langchain_core.messages import AIMessage, ToolMessage

CHRIS = {"user_id": "11111111-1111-1111-1111-111111111111", "display_name": "Chris", "privacy_context": "private"}
SENT = (AIMessage(content="", tool_calls=[{"id": "c1", "name": "send_message", "args": {"to": "Sam", "text": "on my way"}}]),
        ToolMessage(content="Sent: the signed message went through Discord.", name="send_message", tool_call_id="c1"))


class Loop:
    """An action graph that plays a script: (AI call, tool result), a final text, or an exception to raise."""

    action_loop = "agent"

    def __init__(self, script):
        self.script = script

    def stream(self, inp, config, stream_mode=None):
        messages = list(inp["messages"])
        yield {"messages": list(messages)} if stream_mode == "values" else ("values", {"messages": list(messages)})
        for step in self.script:
            if isinstance(step, Exception):
                raise step
            messages += list(step) if isinstance(step, tuple) else [AIMessage(content=step)]
            yield {"messages": list(messages)}

    def invoke(self, inp, config):
        last = None
        for last in self.stream(inp, config, "values"):
            pass
        return last


def thread(graph, tid):
    return graph.get_state({"configurable": {"thread_id": tid}}).values.get("messages", [])


def wait_for(ready, s=5.0):
    end = time.monotonic() + s
    while time.monotonic() < end:
        if ready():
            time.sleep(0.05)
            return
        time.sleep(0.02)
    raise AssertionError("it never came")
