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
        "it from what's in front of you (the house's presence lines, his own words) or look it up.")
    assert CHECK_BEFORE_PLACING_CHAT.endswith("or hand it to your tool side to look up."), "the chat side can't look up"
    for line in (CHECK_BEFORE_PLACING, CHECK_BEFORE_PLACING_CHAT):
        assert "describe" not in line and "ask," not in line, "riffing on what he told her stays hers (12/12 14:31)"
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


def test_her_two_rules_reach_his_chat_side_and_not_a_guests():
    """Review 12/15: the latest-message and no-promised-check-back rules (her T-39 ask) never reached the chat
    graph, where his guild and group turns land."""
    from aerys_v2.factory import CHAT_HIS_RULES

    assert _chat_system({"user_id": OWNER, "privacy_context": "private"}).count(CHAT_HIS_RULES) == 1
    assert CHAT_HIS_RULES not in _chat_system({"user_id": "someone-else", "privacy_context": "private"})


def test_her_reflection_lets_a_gracious_rename_stand():
    from aerys_v2.sleep import REFLECT_PROMPT
    flat = " ".join(REFLECT_PROMPT.split())
    assert "going along with how he names a place or a thing, misleads nobody, and he likes it" in flat
