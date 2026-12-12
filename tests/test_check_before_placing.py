"""Chris 12/12: her reflections kept finding details nothing gave her ("packed room" for a loud dinner he had outdoors,
"the bedroom lights" while he sat in the office). His call: no "I'm guessing" habit; encourage her to CHECK where he
is and a place's details. One line, on every side that speaks to him (the chat side and every tool side), once each;
and her nightly reflection stops scoring a graceful "the lighthouse, then" as a miss."""
from pydantic import SecretStr

from aerys_v2.config import Settings
import pytest

from aerys_v2.factory import (ASK_DONT_FILL, CHECK_BEFORE_PLACING, CHECK_BEFORE_PLACING_CHAT, action_overlay_for,
                              household_overlay_for, set_owner_id)

OWNER = "6e6bcbed-0000-0000-0000-000000000000"


@pytest.fixture(autouse=True)
def _owner():
    set_owner_id(OWNER)
    yield
    set_owner_id(None)


def test_the_words_whole():
    assert CHECK_BEFORE_PLACING == (
        "Where he is and what a place is are things you can check, so don't fill them in. Before you state which room "
        "he's in, where he's been, or a fact about a place (what it is, where it is, whether it's indoors or out), take "
        "it from what's in front of you (the house's presence lines, his own words) or look it up. How his time there "
        "went is his to tell: ask, don't describe it.")
    assert CHECK_BEFORE_PLACING_CHAT.endswith("or hand it to your tool side to look up. How his time there went is his "
                                              "to tell: ask, don't describe it."), "the chat side can't look up itself"
    for line in (CHECK_BEFORE_PLACING, CHECK_BEFORE_PLACING_CHAT):
        assert "guess" not in line.lower(), "no hedging habit (Chris 12/12)"


def test_his_tool_side_carries_it_once_and_a_guests_or_household_never():
    for kw in ({"database_url": "postgresql://u:p@h/db", "memories_database_url": "postgresql://u:p@h/m"}, {}):
        s = Settings(_env_file=None, anthropic_api_key=SecretStr("sk-test"), **kw)
        text = action_overlay_for(s)
        assert text.count(CHECK_BEFORE_PLACING) == 1 and text.index(CHECK_BEFORE_PLACING) > text.index(ASK_DONT_FILL)
        assert CHECK_BEFORE_PLACING not in action_overlay_for(s, guest=True), "a guest's turn is not about him"
        assert CHECK_BEFORE_PLACING not in household_overlay_for(s), "nor a household voice's"


def _chat_system(identity):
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
    graph.invoke({"messages": [HumanMessage(content="hi", id="h")]},
                 {"configurable": {"thread_id": "placing-line", "identity": identity}})
    return model.prompts[0][0].content


def test_his_chat_side_carries_the_chat_wording_once_and_a_guests_does_not():
    system = _chat_system({"user_id": OWNER, "privacy_context": "private"})
    assert system.count(CHECK_BEFORE_PLACING_CHAT) == 1 and CHECK_BEFORE_PLACING not in system
    assert ASK_DONT_FILL + " " + CHECK_BEFORE_PLACING_CHAT in system
    guest = _chat_system({"user_id": "someone-else", "privacy_context": "private"})
    assert CHECK_BEFORE_PLACING_CHAT not in guest and ASK_DONT_FILL in guest


def test_her_reflection_lets_a_gracious_rename_stand():
    from aerys_v2.sleep import REFLECT_PROMPT
    assert "Going along with how he names a place or a thing, when it's the same one" in REFLECT_PROMPT
    assert "Flag it only if going along changed what he understood." in REFLECT_PROMPT
