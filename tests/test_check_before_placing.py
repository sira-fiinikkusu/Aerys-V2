"""Chris 12/12: her reflections kept finding details nothing gave her ("packed room" for a loud dinner he had outdoors,
"the bedroom lights" while he sat in the office). His call: no "I'm guessing" habit; encourage her to CHECK where he
is and a place's details. One line, on every side that speaks to him (the chat side and every tool side), once each;
and her nightly reflection stops scoring a graceful "the lighthouse, then" as a miss."""
from pydantic import SecretStr

from aerys_v2.config import Settings
from aerys_v2.factory import ASK_DONT_FILL, CHECK_BEFORE_PLACING, action_overlay_for


def test_the_words_whole():
    assert CHECK_BEFORE_PLACING == (
        "Where he is and what a place is like are things you can check, so don't fill them in. Before you state which "
        "room he's in, where he's been, or a detail about a place (what it's like, how busy it was, who was there), take "
        "it from what's in front of you (the house's presence lines, his own words) or look it up. Asking how it was "
        "needs no lookup; telling him how it was does.")
    assert "guess" not in CHECK_BEFORE_PLACING.lower(), "no hedging habit (Chris 12/12)"


def test_every_tool_side_carries_it_once_right_after_ask_dont_fill():
    for kw in ({"database_url": "postgresql://u:p@h/db", "memories_database_url": "postgresql://u:p@h/m"}, {}):
        s = Settings(_env_file=None, anthropic_api_key=SecretStr("sk-test"), **kw)
        for text in (action_overlay_for(s), action_overlay_for(s, guest=True)):
            assert text.count(CHECK_BEFORE_PLACING) == 1
            assert text.index(CHECK_BEFORE_PLACING) > text.index(ASK_DONT_FILL)


def test_the_chat_side_carries_it_once_beside_ask_dont_fill():
    from langchain_core.messages import AIMessage, HumanMessage
    from aerys_v2.factory import build_graph

    class Recorder:            # the same recorder test_prompt_layout uses
        def __init__(self):
            self.prompts = []

        def invoke(self, messages):
            self.prompts.append(messages)
            return AIMessage(content="reply")

    model = Recorder()
    graph = build_graph(model, "SOUL_SENTINEL")
    graph.invoke({"messages": [HumanMessage(content="hi", id="h")]}, {"configurable": {"thread_id": "placing-line"}})
    system = model.prompts[0][0].content
    assert system.count(CHECK_BEFORE_PLACING) == 1
    assert ASK_DONT_FILL + " " + CHECK_BEFORE_PLACING in system


def test_her_reflection_lets_a_gracious_rename_stand():
    from aerys_v2.sleep import REFLECT_PROMPT
    assert "Going along with how he names a place or a thing, when it's the same one" in REFLECT_PROMPT
    assert "Flag it only if going along changed what he understood." in REFLECT_PROMPT
