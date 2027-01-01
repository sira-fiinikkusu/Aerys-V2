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


#: His 12/02 ruling on her cards ("whose turn can put up a card: mine and Aerys self starts"): his too.
HIS_CARDS = ["show_card"]
#: His 12/05 18:31 ruling on his vault ("my voice only"; vault_reach.py): his too.
HIS_DESKTOP = ["desktop"]                            # owner 12/08 17:16: her hands on his desktop, "1. (a) only me"
HIS_VAULT = ["search_vault", "read_vault_note"]      # owner 12/06 21:45: reading a whole note is his vault too
HIS_CLIPS = ["send_video_clip"]                      # owner 12/24: part of a video, to his own Discord DM
HIS_CALENDAR = ["calendar_edit"]                     # owner 12/14 (item 4): writing on his calendar; reading stays open
HIS_PHONE = ["phone_directions"]                     # owner 1/1: a route on his own phone


def test_the_nine_are_exactly_his_ruling():
    assert OWNER_ONLY == frozenset(NINE + HIS_CARDS + HIS_VAULT + HIS_DESKTOP + HIS_CLIPS + HIS_CALENDAR + HIS_PHONE)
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


# The unsure voice (his ruling 11/30): once a second person is on the stack, a clip that was only
# ASSUMED to be his keeps his tools when it clearly leans him, and not otherwise.
ASSUMED = {"user_id": OWNER, "voice_owner_assumed": True, "speaker": {"id": "unknown", "confidence": 0.31}}
LEANS_HIM = {"user_id": OWNER, "voice_owner_assumed": True, "speaker": {"id": "unknown", "confidence": 0.31, "leans_owner": True}}
UNTAGGED = {"user_id": OWNER, "voice_owner_assumed": True}                # the recognizer gave no verdict at all


@pytest.mark.parametrize("name", NINE)
def test_an_unsure_clip_that_does_not_lean_him_may_not_use_his_tools(name):
    from aerys_v2.owner_only import UNSURE

    assert refusal_for(OWNER, name, ASSUMED, unsure_voice=True) == UNSURE
    assert refusal_for(OWNER, name, UNTAGGED, unsure_voice=True) == UNSURE
    assert refusal_for(OWNER, name, LEANS_HIM, unsure_voice=True) is None


@pytest.mark.parametrize("identity", [
    HIM, {"user_id": OWNER, "speaker": {"id": "chris", "confidence": 0.7}},      # a named match
    {"user_id": OWNER, "platform": "wake", "unattended": True}, {"user_id": OWNER, "platform": "desk"}, {}, None,
])
def test_the_unsure_rule_touches_only_an_assumed_voice_turn(identity):
    assert all(refusal_for(OWNER, name, identity, unsure_voice=True) is None for name in NINE)


def test_the_unsure_rule_leaves_everything_else_open_and_is_off_without_a_second_person():
    assert all(refusal_for(OWNER, name, ASSUMED, unsure_voice=True) is None for name in OPEN_TO_HER)
    assert all(refusal_for(OWNER, name, ASSUMED) is None for name in NINE)          # nobody else configured


def test_the_unsure_refusal_reads_as_a_refusal():
    from aerys_v2.owner_only import UNSURE
    from aerys_v2.service import _ONE_LOOP_READ_REFUSED, _ONE_LOOP_REFUSED_RE

    assert _ONE_LOOP_REFUSED_RE.search(UNSURE) and _ONE_LOOP_READ_REFUSED.search(UNSURE)


def voice_identity(speaker, **settings_kw):
    """What the real voice door hands the brain for one clip."""
    from fastapi.testclient import TestClient

    from aerys_v2.config import Settings
    from aerys_v2.transports.http_api import build_app

    seen = {}

    def ask(text, identity, thread_id):
        seen.update(identity=identity, thread=thread_id)
        return "ok"

    him, her = "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"
    s = Settings(_env_file=None, anthropic_api_key="x", owner_person_id=him,
                 voice_speaker_persons=f"chris={him},robin={her}", **settings_kw)
    body = {"text": "hi", "thread_id": "voice:beta", "voice": True, "display_name": "Chris (Voice)"}
    if speaker is not None:
        body["speaker"] = speaker
    r = TestClient(build_app(ask, "sekrit", owner_person_id=him, settings=s)).post(
        "/ask", json=body, headers={"Authorization": "Bearer sekrit"})
    assert r.status_code == 200, r.text
    return seen["identity"], him, her


@pytest.mark.parametrize("scores, leans", [
    ({"chris": 0.33, "robin": 0.05}, True),            # low but clearly his: across the room
    ({"chris": 0.33, "robin": 0.24}, False),           # inside the margin: could be either
    ({"chris": 0.26, "robin": 0.34}, False),           # leans her
    ({"chris": 0.35, "robin": 0.25}, True),            # exactly the margin
    (None, False), ({}, False), ({"chris": "x"}, False), ({"robin": 0.3}, False),
    # review findings 11/30: nothing to compare with, numbers that are not numbers, names as people write them
    ({"chris": 0.33}, False),                          # no other voice was scored: it cannot be said to lean
    ({"chris": 0.33, "robin": "nan"}, False), ({"chris": "inf", "robin": 0.2}, False),
    ({"chris": True, "robin": False}, False), ({"chris": 10 ** 400, "robin": 0.1}, False),
    ([0.3, 0.1], False), ("bad", False),
    ({" Chris ": 0.33, "ROBIN": 0.05}, True), ({"chris": 0.33, "someone-not-mapped": 0.30}, False),
    ({"chris": 0.33, "someone-not-mapped": 0.05, "robin": 0.02}, True),
])
def test_the_voice_door_says_which_way_an_unsure_clip_leans(scores, leans):
    tag = {"id": "unknown", "confidence": 0.33}
    if scores is not None:
        tag["scores"] = scores
    identity, him, _ = voice_identity(tag)
    if leans:
        assert identity["user_id"] == him and identity.get("voice_owner_assumed") is True  # still his turn by default
        assert identity["speaker"].get("leans_owner") is True
    else:
        # 12/05 20:58: an unsure clip that leans nobody is the household's, never his and never marked as leaning him
        assert identity["user_id"] == "voice-household" and not identity.get("voice_owner_assumed")
        assert not identity["speaker"].get("leans_owner") and identity["speaker"].get("household") is True


@pytest.mark.parametrize("confidence, scores", [
    (0.12, {"chris": 0.12, "robin": 0.01}),            # a short clip right after him: down where a stranger scores
    (0.20, {"chris": 0.20, "robin": -0.10}),
    (-0.10, {"chris": -0.10, "robin": -0.25}),
])
def test_a_clip_from_stranger_territory_never_leans_him(confidence, scores):
    for extra in ({}, {"voice_unknown_speaker": "owner"}):
        identity, _, _ = voice_identity({"id": "unknown", "confidence": confidence, "scores": scores}, **extra)
        assert not (identity.get("speaker") or {}).get("leans_owner")


def test_a_low_named_match_to_him_is_still_a_named_match_and_leaning_changes_nothing_else():
    from aerys_v2.hands_gate import VOICE_UNSURE, asker

    identity, him, _ = voice_identity({"id": "chris", "confidence": 0.41, "scores": {"chris": 0.41, "robin": 0.1}})
    assert identity["user_id"] == him and not identity.get("voice_owner_assumed")
    assert refusal_for(him, "check_back", identity, unsure_voice=True) is None
    # a clip that leans him keeps his nine tools and nothing more: it is still an assumed voice everywhere else
    identity, him, _ = voice_identity({"id": "unknown", "confidence": 0.33, "scores": {"chris": 0.33, "robin": 0.05}})
    assert identity["speaker"]["leans_owner"] is True and identity["voice_owner_assumed"] is True
    assert asker(identity, f"person:{him}", him) == VOICE_UNSURE


def test_his_glasses_are_his_and_are_not_an_unsure_clip():
    from aerys_v2.owner_only import UNSURE

    lens = {"user_id": OWNER, "voice": True, "voice_owner_assumed": True, "surface": "lens"}
    assert all(refusal_for(OWNER, name, lens, unsure_voice=True) is None for name in NINE)
    panel = {"user_id": OWNER, "voice": True, "voice_owner_assumed": True, "surface": "panel"}
    assert refusal_for(OWNER, "check_back", panel, unsure_voice=True) == UNSURE


def test_a_named_match_or_a_guest_is_never_marked_as_leaning():
    identity, him, her = voice_identity({"id": "chris", "confidence": 0.8, "scores": {"chris": 0.8, "robin": 0.1}})
    assert identity["user_id"] == him and not identity.get("voice_owner_assumed") and "leans_owner" not in identity["speaker"]
    identity, _, her = voice_identity({"id": "robin", "confidence": 0.8, "scores": {"chris": 0.1, "robin": 0.8}})
    assert identity["user_id"] == her and "leans_owner" not in identity["speaker"]
    identity, him, _ = voice_identity({"id": "unknown", "confidence": 0.1, "scores": {"chris": 0.1, "robin": 0.0}})
    assert identity["user_id"] != him and "leans_owner" not in identity["speaker"]          # a guest turn


def test_an_untagged_clip_does_not_lean():
    identity, him, _ = voice_identity(None)
    # 12/05 20:57: untagged is the household's (before: his by default only); it never leans him either way
    assert identity["user_id"] == "voice-household" and not identity.get("voice_owner_assumed")
    assert not (identity.get("speaker") or {}).get("leans_owner")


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


def real_stack(monkeypatch, owner, **settings_kw):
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
    factory.action_stack_for(Settings(_env_file=None, anthropic_api_key="placeholder", **kw, **settings_kw), "soul")
    assert built, "the main graph was never built"
    return built, gate.executors[OUTSIDE_ACTION], sent


def test_the_real_stack_applies_the_unsure_rule_only_when_a_second_person_is_configured(monkeypatch):
    from aerys_v2.owner_only import UNSURE

    alone, _, _ = real_stack(monkeypatch, OWNER)
    mw = alone[0]["outer_middleware"][0]
    assert mw.wrap_tool_call(request("check_back", ASSUMED), lambda r: "ran") == "ran"       # as it has been since 9/22
    # a second voice mapped to a person is enough, even before she is on the action stack
    voiced, _, _ = real_stack(monkeypatch, OWNER, voice_speaker_persons=f"chris={OWNER},robin={ROBIN['user_id']}")
    out = voiced[0]["outer_middleware"][0].wrap_tool_call(request("check_back", ASSUMED), lambda r: "ran")
    assert isinstance(out, ToolMessage) and out.content == UNSURE
    only_him, _, _ = real_stack(monkeypatch, OWNER, voice_speaker_persons=f"chris={OWNER}")
    assert only_him[0]["outer_middleware"][0].wrap_tool_call(request("check_back", ASSUMED), lambda r: "ran") == "ran"
    both, execute, sent = real_stack(monkeypatch, OWNER, house_control_person_ids=ROBIN["user_id"])
    for kw in both:
        mw = kw["outer_middleware"][0]
        out = mw.wrap_tool_call(request("check_back", ASSUMED), lambda r: "ran")
        assert isinstance(out, ToolMessage) and out.content == UNSURE
        assert mw.wrap_tool_call(request("check_back", LEANS_HIM), lambda r: "ran") == "ran"
        assert mw.wrap_tool_call(request("check_back", HIM), lambda r: "ran") == "ran"
        assert mw.wrap_tool_call(request("calendar_events", ASSUMED), lambda r: "ran") == "ran"
    # the replay: his tap on a card raised from an unsure clip is his answer to "was this you"
    ok, _ = execute(replay_row(ASSUMED))
    assert ok is True and sent == ["a@b.example"]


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
