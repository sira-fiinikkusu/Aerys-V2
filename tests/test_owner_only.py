"""The tools that stay the owner's when a second household member is on the action stack.

His ruling: the house and the calendars are open to her; his approval cards, Kael's tickets and
check-ins, the reach settings, check-backs and Aerys's own mailbox stay his. Both directions are
tested: the second person is refused on all nine, and nothing changes for him, for a wake-up or job
return, for an unsure voice, or for Kael's line.
"""
import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from aerys_v2.owner_only import OWNER_ONLY, REFUSAL, owner_only_middleware, refusal_for

OWNER = "person-owner"
ROBIN = {"user_id": "person-robin", "display_name": "Robin"}
HIM = {"user_id": OWNER, "display_name": "Chris"}
NINE = ["my_pending_requests", "kael_tickets", "kael_checkins", "reach_prefs", "check_back",
        "search_email", "read_email", "draft_email", "send_email"]
OPEN_TO_HER = ["calendar_events", "home_control", "message_kael", "remember", "search_web", "no_action"]


def test_the_nine_are_exactly_his_ruling():
    assert OWNER_ONLY == frozenset(NINE)
    assert not OWNER_ONLY & set(OPEN_TO_HER)


@pytest.mark.parametrize("name", NINE)
def test_the_second_person_is_refused_on_each(name):
    assert refusal_for(OWNER, name, ROBIN) == REFUSAL


@pytest.mark.parametrize("name", OPEN_TO_HER)
def test_the_house_and_the_calendars_stay_open_to_her(name):
    assert refusal_for(OWNER, name, ROBIN) is None


@pytest.mark.parametrize("identity", [
    HIM,
    {"user_id": OWNER, "platform": "wake", "unattended": True},          # a wake-up or a job return
    {"user_id": OWNER, "voice_owner_assumed": True},                      # an unsure voice keeps his id
    {"user_id": OWNER, "platform": "desk"},
    {},                                                                    # no id at all: left as it was
    None,
])
@pytest.mark.parametrize("name", NINE)
def test_nothing_changes_for_him_or_for_turns_that_run_as_him(identity, name):
    assert refusal_for(OWNER, name, identity) is None


@pytest.mark.parametrize("owner", [None, ""])
def test_no_owner_configured_means_nothing_is_enforced(owner):
    assert all(refusal_for(owner, name, ROBIN) is None for name in NINE)


def test_the_refusal_counts_as_a_refusal_for_a_write_and_for_a_read():
    from aerys_v2.service import _ONE_LOOP_READ_REFUSED, _ONE_LOOP_REFUSED_RE

    assert _ONE_LOOP_REFUSED_RE.search(REFUSAL)
    assert _ONE_LOOP_READ_REFUSED.search(REFUSAL)


def request(name, identity, thread="t1"):
    return SimpleNamespace(tool_call={"name": name, "args": {"action": "list"}, "id": "call-1"},
                           runtime=SimpleNamespace(config={"configurable": {"identity": identity, "thread_id": thread}}))


def test_on_the_graph_her_call_never_reaches_the_tool():
    mw, ran = owner_only_middleware(OWNER), []
    out = mw.wrap_tool_call(request("check_back", ROBIN), lambda r: ran.append(r) or "ran")
    assert isinstance(out, ToolMessage) and out.content == REFUSAL
    assert out.tool_call_id == "call-1" and out.name == "check_back"
    assert ran == []


def test_on_the_graph_his_call_and_kaels_line_go_through():
    mw = owner_only_middleware(OWNER)
    assert mw.wrap_tool_call(request("send_email", HIM), lambda r: "ran") == "ran"
    assert mw.wrap_tool_call(request("kael_tickets", HIM, thread="kael:line"), lambda r: "ran") == "ran"
    assert mw.wrap_tool_call(request("calendar_events", ROBIN), lambda r: "ran") == "ran"


def test_the_async_door_is_the_same():
    mw, ran = owner_only_middleware(OWNER), []

    async def handler(r):
        ran.append(r)
        return "ran"

    out = asyncio.run(mw.awrap_tool_call(request("reach_prefs", ROBIN), handler))
    assert isinstance(out, ToolMessage) and out.content == REFUSAL and ran == []
    assert asyncio.run(mw.awrap_tool_call(request("reach_prefs", HIM), handler)) == "ran"


def test_it_is_mounted_outside_the_outside_guard(monkeypatch):
    """Mounted first, so her send_email is refused before the guard could raise a card to him."""
    import langchain.agents

    from aerys_v2.action_loop import build_agent_action_graph

    seen = {}

    def fake_create_agent(model, *, tools, middleware, checkpointer=None):
        seen["middleware"] = middleware
        return SimpleNamespace()

    monkeypatch.setattr(langchain.agents, "create_agent", fake_create_agent)
    mine = owner_only_middleware(OWNER)
    build_agent_action_graph(SimpleNamespace(), "soul", [], outer_middleware=[mine])
    assert seen["middleware"][0] is mine
    assert len(seen["middleware"]) >= 4            # hers come after: the guard, honesty, act


def test_the_real_stack_mounts_it_for_a_configured_owner(monkeypatch):
    import aerys_v2.factory as factory
    from aerys_v2.config import Settings

    captured = []

    def capture(models, soul, tools, **kw):
        captured.append(kw)
        return SimpleNamespace()

    @tool
    def no_action() -> str:
        """Nothing to do."""
        return "ok"

    monkeypatch.setattr(factory, "action_tools_for", lambda settings, **kw: [no_action])
    monkeypatch.setattr(factory, "_action_engine", lambda settings, tools: (SimpleNamespace(), capture))
    settings = Settings(_env_file=None, anthropic_api_key="placeholder", owner_person_id=OWNER)
    try:
        factory.action_stack_for(settings, "soul")
    except Exception:                                # the rest of the wiring is not this test's business
        pass
    assert captured, "the main graph was never built"
    outer = captured[0].get("outer_middleware") or []
    assert len(outer) == 1 and type(outer[0]).__name__ == "OwnerOnly"

    captured.clear()
    nobody = Settings(_env_file=None, anthropic_api_key="placeholder")
    try:
        factory.action_stack_for(nobody, "soul")
    except Exception:
        pass
    assert captured and not captured[0].get("outer_middleware")


def replay_row(identity):
    return SimpleNamespace(thread_id="t", args={"tool": "send_email", "identity": identity,
                                                "tool_args": {"to": "a@b.example", "subject": "s", "body": "b"}})


def test_the_approval_replay_refuses_a_card_raised_for_her():
    from aerys_v2.outside_guard import action_executor

    sent = []

    @tool
    def send_email(to: str, subject: str, body: str, confirmed: bool = False) -> str:
        """Send mail."""
        sent.append(to)
        return "Sent to " + to

    execute = action_executor([send_email], owner_only=lambda name, identity: refusal_for(OWNER, name, identity))
    ok, said = execute(replay_row(ROBIN))
    assert ok is False and said == REFUSAL and sent == []
    execute(replay_row(HIM))
    assert sent == ["a@b.example"]                   # his own approved mail still goes
    execute(replay_row({}))
    assert len(sent) == 2                            # a row with no id is left as it was
