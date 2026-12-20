"""#340: a Claude refusal is answered like an outage, never spoken or kept as her own words.

The libraries hand a refusal back as an ordinary message (the words written before it, stop_reason "refusal" only
in response_metadata). The failover wrappers now treat that as a primary failure: the local lifeboat answers, the
turn is marked local_model_fallback AND model_refusal, and the refused half-answer is in neither her reply nor her
thread. Placeholder text only.
"""

from __future__ import annotations

import json
import time

from langchain_core.messages import AIMessage, HumanMessage

import aerys_v2.factory as factory
import aerys_v2.service as service
from aerys_v2.factory import (LocalFailoverModel, LocalToolFailoverModel, ModelRefusal, PRIMARY_REFUSED_KEY,
                              is_lifeboat_failure, refused)
from aerys_v2.service import MODEL_REFUSAL_MARKER, ask
from test_action_orchestration import CHRIS, fake_model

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


def test_refused_reads_the_stop_reason_only():
    assert refused(refusal())
    assert not refused(AIMessage(content="fine", response_metadata={"stop_reason": "end_turn"}))
    assert not refused(AIMessage(content="no metadata"))
    assert is_lifeboat_failure(ModelRefusal("x"))


def test_the_chat_failover_answers_a_refusal_on_the_lifeboat_and_marks_it():
    model = LocalFailoverModel(primary=fake_model(refusal()), lifeboat=fake_model(LIFEBOAT))
    factory.LOCAL_FALLBACK_FIRED.set(False)
    out = model.invoke([HumanMessage(content="how does it work?")])
    assert out.text == LIFEBOAT and PARTIAL not in out.text
    assert out.response_metadata.get(PRIMARY_REFUSED_KEY) is True
    assert factory.LOCAL_FALLBACK_FIRED.get() is True


def test_an_ordinary_reply_is_untouched():
    model = LocalFailoverModel(primary=fake_model("All good."), lifeboat=fake_model(LIFEBOAT))
    out = model.invoke([HumanMessage(content="hi")])
    assert out.text == "All good." and PRIMARY_REFUSED_KEY not in (out.response_metadata or {})


def test_an_outage_is_answered_but_not_called_a_refusal():
    class Down:
        def invoke(self, *a, **k):
            raise factory.anthropic.APIConnectionError(request=factory.httpx.Request("POST", "http://x"))

    model = LocalToolFailoverModel(Down(), fake_model(LIFEBOAT))
    out = model.invoke([HumanMessage(content="lights off")])
    assert out.text == LIFEBOAT and PRIMARY_REFUSED_KEY not in (out.response_metadata or {})


def test_the_tool_failover_answers_a_refusal_on_the_lifeboat_and_marks_it():
    model = LocalToolFailoverModel(fake_model(refusal()), fake_model(LIFEBOAT))
    out = model.invoke([HumanMessage(content="lights off")])
    assert out.text == LIFEBOAT and out.response_metadata.get(PRIMARY_REFUSED_KEY) is True


def test_a_typed_turn_never_keeps_the_refused_words_and_the_row_says_why():
    model = LocalFailoverModel(primary=fake_model(refusal()), lifeboat=fake_model(LIFEBOAT))
    graph = factory.build_graph(model, soul="s")
    rows: list = []
    out = ask(graph, "how does it work?", identity=CHRIS, thread_id="discord:refusal-340", record_turn=rows.append)
    assert out == LIFEBOAT
    msgs = graph.get_state({"configurable": {"thread_id": "discord:refusal-340"}}).values["messages"]
    assert all(PARTIAL not in str(m.content) for m in msgs), "the refused half-answer is never hers"
    row = wait_rows(rows)[-1]
    assert MODEL_REFUSAL_MARKER in marks(row) and "local_model_fallback" in marks(row)
    assert PARTIAL not in json.dumps(row, default=str)


def test_the_record_seam_marks_a_refusal_from_the_messages_it_is_given():
    rows: list = []
    lifeboat_answer = AIMessage(content=LIFEBOAT, response_metadata={PRIMARY_REFUSED_KEY: True})
    service._fire_turn_record(rows.append, {"configurable": {"thread_id": "t", "identity": CHRIS}}, "q", 1,
                              reflex={}, raw_reply=LIFEBOAT, emitted_reply=LIFEBOAT,
                              messages=[HumanMessage(content="q"), lifeboat_answer])
    assert MODEL_REFUSAL_MARKER in marks(wait_rows(rows)[-1])
