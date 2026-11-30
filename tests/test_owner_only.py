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


def replay_row(identity):
    return SimpleNamespace(thread_id="t", args={"tool": "send_email", "identity": identity,
                                                "tool_args": {"to": "a@b.example", "subject": "s", "body": "b"}})


def fake_mailer(sent):
    @tool
    def send_email(to: str, subject: str, body: str, confirmed: bool = False) -> str:
        """Send mail."""
        sent.append(to)
        return "Sent: " + subject + " to " + to

    return send_email


def real_stack(monkeypatch, owner):
    """factory.action_stack_for as it really runs, with only the model, the tool list and the gate
    faked: what reaches build_agent_action_graph, and the replay executor the stack registered."""
    import aerys_v2.action_loop as action_loop
    import aerys_v2.factory as factory
    import aerys_v2.hands_gate as hands_gate
    from aerys_v2.config import Settings
    from aerys_v2.outside_guard import OUTSIDE_ACTION

    built, sent = [], []
    gate = SimpleNamespace(executors={}, members=None)

    def capture(models, soul, tools, **kw):
        built.append(kw)
        return SimpleNamespace()

    monkeypatch.setattr(factory, "action_tools_for", lambda settings, **kw: [fake_mailer(sent)])
    monkeypatch.setattr(action_loop, "build_agent_tool_models", lambda settings, tools: SimpleNamespace())
    monkeypatch.setattr(action_loop, "build_agent_action_graph", capture)
    monkeypatch.setattr(hands_gate, "hands_gate_for", lambda settings: gate)
    kw = {"owner_person_id": owner} if owner else {}
    factory.action_stack_for(Settings(_env_file=None, anthropic_api_key="placeholder", **kw), "soul")
    assert built, "the main graph was never built"
    return built, gate.executors[OUTSIDE_ACTION], sent


def test_the_real_stack_mounts_it_first_on_every_graph_it_builds(monkeypatch):
    built, _, _ = real_stack(monkeypatch, OWNER)
    for kw in built:                                 # the main graph, and any wake or job-return graph
        outer = list(kw.get("outer_middleware") or [])
        assert len(outer) == 1
        out = outer[0].wrap_tool_call(request("check_back", ROBIN), lambda r: "ran")
        assert isinstance(out, ToolMessage) and out.content == REFUSAL      # it is the real one, for this owner
        assert outer[0].wrap_tool_call(request("check_back", HIM), lambda r: "ran") == "ran"


def test_the_real_stack_checks_the_replay_door(monkeypatch):
    _, execute, sent = real_stack(monkeypatch, OWNER)
    ok, said = execute(replay_row(ROBIN))
    assert ok is False and said == REFUSAL and sent == []
    ok, said = execute(replay_row(HIM))
    assert ok is True and sent == ["a@b.example"]    # his own approved mail still goes


def test_with_no_owner_the_real_stack_enforces_nothing(monkeypatch):
    built, execute, sent = real_stack(monkeypatch, None)
    assert not built[0].get("outer_middleware")
    ok, _ = execute(replay_row(ROBIN))
    assert ok is True and sent == ["a@b.example"]


def test_the_approval_replay_refuses_a_card_raised_for_her():
    from aerys_v2.outside_guard import action_executor

    sent = []
    execute = action_executor([fake_mailer(sent)], owner_only=lambda name, identity: refusal_for(OWNER, name, identity))
    ok, said = execute(replay_row(ROBIN))
    assert ok is False and said == REFUSAL and sent == []
    ok, _ = execute(replay_row(HIM))
    assert ok is True and sent == ["a@b.example"]    # his own approved mail still goes
    ok, _ = execute(replay_row({}))
    assert ok is True and len(sent) == 2             # a row with no id is left as it was
