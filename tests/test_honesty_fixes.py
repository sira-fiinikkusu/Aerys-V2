"""Offline tests for the two honesty fixes (2026-07-12 production incidents).

FIX 1 — the action-honesty gate: an 'action' turn that produced ZERO executed tool
calls is bounced ONCE with a correction; if it STILL touches nothing its reply is
emitted but the row is marked 'no_tool_action'. Live bug: "turn off the office
lights" -> "Both office lights are off." with tool_calls=[] (lights stayed on).

FIX 2 — an honest reply when the turn is rate-limited: the oauth/session-limit
RuntimeError used to re-raise into silence (the "Are you sure?" glasses turn got NO
reply). It now emits a short, honest, in-voice line — with the reset time converted
to Eastern when the error carries one — through the normal emitted_reply path (so
every transport benefits).

Fakes all the way down, same idiom as test_action_orchestration / test_turns.
"""

import json
import threading
import time
from datetime import datetime

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from aerys_v2.factory import build_action_graph, build_graph
from aerys_v2.router import RouteDecision
from aerys_v2.service import (
    ACTION_NO_TOOL_CORRECTION,
    EASTERN,
    GATE_EMIT,
    GATE_MARK,
    GATE_RETRY,
    NO_TOOL_ACTION_MARKER,
    action_honesty_gate,
    ask,
    rate_limit_reply,
)
from aerys_v2.service import _parse_reset_eastern
from aerys_v2.tools.home_control import build_home_control_tool, canary_set

CHRIS = {"user_id": "person-1", "display_name": "Chris"}


def fake_model(*replies) -> GenericFakeChatModel:
    msgs = [r if isinstance(r, AIMessage) else AIMessage(content=r) for r in replies]
    return GenericFakeChatModel(messages=iter(msgs))


def action_router(_text: str) -> RouteDecision:
    return RouteDecision(route="action", ack="[warmly] On it")


def home_tool():
    client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=[]))
    )
    return build_home_control_tool(
        base_url="http://ha.test:8123", token="t",
        canary_entities=canary_set("light.desk"), client=client,
    )


class Recorder:
    """Thread-safe capturing recorder — ask() fires it on a daemon thread."""

    def __init__(self):
        self.rows: list[dict] = []
        self._lock = threading.Lock()

    def __call__(self, row: dict) -> None:
        with self._lock:
            self.rows.append(row)

    def wait(self, n: int = 1, timeout: float = 3.0) -> list[dict]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if len(self.rows) >= n:
                    return list(self.rows)
            time.sleep(0.01)
        raise AssertionError(f"recorded {len(self.rows)} rows, expected {n}")


# ── FIX 1: the pure gate decision table ─────────────────────────────────────────

def test_gate_chat_route_is_never_gated():
    # chat may legitimately answer with no tool — the gate only ever touches 'action'.
    assert action_honesty_gate("chat", [], already_retried=False) == GATE_EMIT
    assert action_honesty_gate("chat", [], already_retried=True) == GATE_EMIT


def test_gate_action_with_executed_tool_emits():
    calls = [{"name": "home_control", "ok": True, "error_class": None}]
    assert action_honesty_gate("action", calls, already_retried=False) == GATE_EMIT


def test_gate_action_failed_tool_still_counts_as_executed():
    # A tool that RAN and returned an honest error is not a hallucinated action —
    # emptiness is the only thing the gate reacts to.
    calls = [{"name": "home_control", "ok": False, "error_class": "ha_write_failed"}]
    assert action_honesty_gate("action", calls, already_retried=False) == GATE_EMIT


def test_gate_action_zero_tools_first_pass_retries():
    assert action_honesty_gate("action", [], already_retried=False) == GATE_RETRY


def test_gate_action_zero_tools_after_retry_marks():
    assert action_honesty_gate("action", [], already_retried=True) == GATE_MARK


# ── FIX 1: gate wiring through ask() ─────────────────────────────────────────────

def zero_tool_agent(final="Both office lights are off."):
    from test_action_loop_agent import Rec
    model = Rec(label="claim", script=[AIMessage(content=final), AIMessage(content=final)], log=[])
    return build_action_graph(model, "s", tools=[]), model.log


def test_nonvoice_zero_tool_action_bounces_once_then_marks():
    rec = Recorder()
    graph = build_graph(fake_model("unused"), soul="s")
    stub, model_log = zero_tool_agent()
    out = ask(graph, "turn off the office lights", identity=CHRIS, thread_id="t-mark",
              router=action_router, action_graph=stub, record_turn=rec)
    assert out == "Both office lights are off."          # the reply is still emitted
    # Bounced exactly once inside the model node with the verbatim correction.
    assert [p["messages"][-1][1] for p in model_log] == ["turn off the office lights", ACTION_NO_TOOL_CORRECTION]
    row = rec.wait(1)[0]
    assert NO_TOOL_ACTION_MARKER in json.loads(row["degraded"])  # the pattern is audited
    assert json.loads(row["tool_calls"]) == []                   # nothing ever executed


def test_correction_text_keeps_the_bounce_internal():
    # The anti-fabrication rail must not teach a user-facing confession (owner
    # ask 2026-07-21): honesty about the slip stays internal plumbing.
    lowered = ACTION_NO_TOOL_CORRECTION.lower()
    assert "internal plumbing" in lowered
    assert "never mention" in lowered
    # gap #11: the bounce offers the search_web door before the refusal door
    assert "search_web" in lowered


def test_correction_has_a_no_action_branch():
    """The disclosure clause is load-bearing but was over-firing on messages that
    requested nothing: "morning check — you good?" came back as "No tool call
    needed here — that was just a status check..." (v2_turns #310, 2026-08-02).

    That IS the confession the correction's own last line forbids — the prompt
    said both "state plainly you performed no action" and "never mention it",
    and she resolved the contradiction by narrating. The fix is an explicit
    branch, so pin that the branch exists and that both sides survive.
    """
    lowered = ACTION_NO_TOOL_CORRECTION.lower()
    # the honest-disclosure side is still there (it stops fabricated device state)
    assert "did not perform" in lowered
    # ...but is now conditioned on the request actually asking for something
    assert "asked you to do or check something" in lowered
    # ...and the no-action side is named rather than left to inference
    assert "asked for no action" in lowered
    assert "nothing to disclose" in lowered
    # the exact phrasing she produced is called out as forbidden
    assert "no tool needed here" in lowered


def test_nonvoice_zero_tool_action_that_calls_a_tool_on_retry_is_clean():
    # The correction WORKS: pass 1 hallucinates "done"; pass 2 (after the corrective)
    # actually calls the tool. The turn emits the honest outcome and carries NO marker.
    rec = Recorder()
    tool = home_tool()
    model = fake_model(
        AIMessage(content="Both office lights are off."),   # pass 1: zero tools -> bounce
        AIMessage(content="", tool_calls=[{                 # pass 2: calls the tool
            "name": "home_control",
            "args": {"operation": "turn_off", "entity_id": "light.desk"},
            "id": "call-1", "type": "tool_call",
        }]),
        "Okay — the desk light is off now.",                # after the tool executes
    )
    action = build_action_graph(model, soul="s", tools=[tool])
    graph = build_graph(fake_model("unused"), soul="s")
    out = ask(graph, "turn off the office lights", identity=CHRIS, thread_id="t-fixed",
              router=action_router, action_graph=action, record_turn=rec)
    assert out == "Okay — the desk light is off now."
    row = rec.wait(1)[0]
    assert NO_TOOL_ACTION_MARKER not in json.loads(row["degraded"])
    assert json.loads(row["tool_calls"])[0]["name"] == "home_control"


def test_voice_zero_tool_action_marks_row_in_background():
    rec = Recorder()
    graph = build_graph(fake_model("speculative"), soul="s")
    stub, model_log = zero_tool_agent(final="Both office lights are on now.")
    out = ask(graph, "turn on the office lights", identity=CHRIS, thread_id="voice:mark",
              router=action_router, action_graph=stub, record_turn=rec)
    assert out == "[warmly] On it"                        # caller hears the ack
    row = rec.wait(1)[0]                                  # fired from the background thread
    assert row["emitted_reply"] == "[warmly] On it"
    assert row["raw_reply"] == "Both office lights are on now."
    assert NO_TOOL_ACTION_MARKER in json.loads(row["degraded"])


# ── FIX 2: the pure rate-limit reply ────────────────────────────────────────────

# The verbatim error the oauth (Max-pool) backend raised on 2026-07-12.
SESSION_LIMIT_ERR = (
    "oauth backend error: subtype='success' "
    "result=\"You've hit your session limit · resets 7:10pm (UTC)\" "
    "num_turns=1 stop_reason='stop_sequence'"
)


def test_rate_limit_reply_parses_and_converts_reset_time():
    # 10am Eastern = 14:00 UTC; the 7:10pm-UTC reset is later today -> 3:10pm Eastern.
    now = datetime(2026, 7, 12, 10, 0, tzinfo=EASTERN)
    reply = rate_limit_reply(SESSION_LIMIT_ERR, now=now)
    assert reply is not None
    assert "rate-limited" in reply and "word budget" in reply
    assert "3:10pm" in reply                              # UTC -> Eastern conversion
    assert "[" not in reply and "]" not in reply         # no emotion tags (safe for text)


def test_rate_limit_reply_missing_time_is_generic():
    reply = rate_limit_reply("You've hit your session limit, try again later.")
    assert reply is not None
    assert "rate-limited" in reply
    assert "a little while" in reply                      # generic tail, no clock claimed


def test_rate_limit_reply_matches_rate_and_usage_limits_too():
    assert rate_limit_reply("429 rate limit exceeded") is not None
    assert rate_limit_reply("monthly usage limit reached") is not None


def test_rate_limit_reply_returns_none_for_other_failures():
    # A generic model failure is NOT converted — the caller keeps re-raising.
    assert rate_limit_reply("oauth backend error: subtype='error' result=None") is None
    assert rate_limit_reply("model 500 internal error") is None
    assert rate_limit_reply("") is None


def test_parse_reset_eastern_direct_and_none():
    now = datetime(2026, 7, 12, 10, 0, tzinfo=EASTERN)
    assert _parse_reset_eastern("resets 7:10pm (UTC)", now=now) == "3:10pm"
    # bare hour, no minutes, defaults to UTC when no zone label is present
    assert _parse_reset_eastern("resets 7pm", now=now) == "3:00pm"
    assert _parse_reset_eastern("no reset time here", now=now) is None


# A limit more than a day away comes with its date, and with the year when that is another one (the CLI's own form).
@pytest.mark.parametrize("words,when", [
    ("You've hit your weekly limit · resets Dec 31, 5pm (UTC)", "12:00pm on Thursday, December 31."),
    ("You've hit your weekly limit · resets Jan 2, 2027, 5:30pm (UTC)", "12:30pm on Saturday, January 2."),
    ("You've hit your Opus limit · resets Jan 1, 2027, 3am (UTC)", "10:00pm on Thursday, December 31."),
    ("You're out of usage credits · resets 7:10pm (UTC)", "2:10pm."),
])
def test_rate_limit_reply_says_the_day_of_a_weekly_limit(words, when):
    now = datetime(2026, 12, 28, 10, 0, tzinfo=EASTERN)
    reply = rate_limit_reply(f"oauth backend error: subtype='success' result={words!r} num_turns=1", now=now)
    assert reply is not None and f"until about {when}" in reply


@pytest.mark.parametrize("when", ["Feb 30, 5pm (UTC)", "Dec 1, 5pm (UTC)"])
def test_a_date_that_cannot_be_right_is_not_said(when):
    now = datetime(2026, 12, 28, 10, 0, tzinfo=EASTERN)
    reply = rate_limit_reply(f"You've hit your weekly limit · resets {when}", now=now)
    assert reply is not None and "a little while" in reply


# ── FIX 2: honest reply wiring through ask() (all transports, one seam) ──────────

class RaisingGraph:
    """A chat/action graph whose invoke raises a chosen exception."""

    checkpointer = None

    def __init__(self, exc):
        self._exc = exc

    def invoke(self, _inp, _config):
        raise self._exc

    def get_state(self, _config):
        import types
        return types.SimpleNamespace(values={"messages": []})

    def update_state(self, *_a, **_k):
        pass


def test_rate_limited_chat_turn_emits_honest_reply_not_silence():
    rec = Recorder()
    out = ask(RaisingGraph(RuntimeError(SESSION_LIMIT_ERR)), "Are you sure?",
              identity=CHRIS, thread_id="cli", record_turn=rec)
    assert out.startswith("I'm rate-limited")            # a reply, never silence
    row = rec.wait(1)[0]
    assert row["emitted_reply"] == out                   # what the user heard is recorded
    assert row["raw_reply"] is None                      # the model produced nothing
    assert "turn_failed" in json.loads(row["degraded"])  # the failure stays visible


def test_rate_limited_action_turn_emits_honest_reply():
    rec = Recorder()
    graph = build_graph(fake_model("unused"), soul="s")
    out = ask(graph, "turn off the lights", identity=CHRIS, thread_id="discord:dm:1",
              router=action_router, action_graph=RaisingGraph(RuntimeError(SESSION_LIMIT_ERR)),
              record_turn=rec)
    assert out.startswith("I'm rate-limited")
    row = rec.wait(1)[0]
    assert row["classifier_intent"] == "action"
    assert row["emitted_reply"] == out
    assert "turn_failed" in json.loads(row["degraded"])


def _plan_and_local_both_down(plan_error):
    """Her chat graph on the real failover wrapper: the plan says no, and the local model isn't there either."""
    from langchain_core.language_models import BaseChatModel

    from aerys_v2.factory import LocalFailoverModel

    class Down(BaseChatModel):
        error: object

        @property
        def _llm_type(self):
            return "down"

        def _generate(self, *_a, **_k):
            raise self.error

    return build_graph(LocalFailoverModel(primary=Down(error=plan_error),
                                          lifeboat=Down(error=ConnectionError("Connection error."))), soul="s")


@pytest.mark.parametrize("window", ["session", "weekly"])
def test_a_used_up_plan_is_said_when_the_local_model_is_down_too(window):
    from aerys_v2.oauth_model import PlanRefused

    rec = Recorder()
    graph = _plan_and_local_both_down(PlanRefused(SESSION_LIMIT_ERR.replace("session", window), kind="limit"))
    out = ask(graph, "Are you sure?", identity={}, thread_id="cli", record_turn=rec)
    assert out.startswith("I'm rate-limited")
    row = rec.wait(1)[0]
    assert row["emitted_reply"] == out
    assert {"turn_failed", "local_model_fallback"} <= set(json.loads(row["degraded"]))


def test_an_outage_with_the_local_model_down_still_raises():
    with pytest.raises(ConnectionError):
        ask(_plan_and_local_both_down(RuntimeError("API Error: 529 Overloaded")), "hi", identity={}, thread_id="cli")


def test_non_limit_chat_failure_still_raises_unchanged():
    # A generic failure keeps the historical re-raise (only the rate-limit class is
    # converted). The row still records the failure before propagating.
    rec = Recorder()
    with pytest.raises(RuntimeError):
        ask(RaisingGraph(RuntimeError("model 500 internal error")), "hi",
            identity=CHRIS, thread_id="cli", record_turn=rec)
    row = rec.wait(1)[0]
    assert row["emitted_reply"] is None                  # nothing emitted — it raised
    assert "turn_failed" in json.loads(row["degraded"])


# ── FIX 3: the self-perception (audio-claim) gate — gap #33, approved 8/10 ──────

from aerys_v2.service import (  # noqa: E402  (grouped with their fix)
    AUDIO_CLAIM_CORRECTION,
    AUDIO_CLAIM_MARKER,
    audio_perception_claim,
)


def chat_router(_text: str) -> RouteDecision:
    return RouteDecision(route="chat", ack="")


THE_INCIDENT = "I'm hearing you on the speaker now, yeah. Voice is live."


def test_audio_claim_detector_positive_table():
    for text in (
        THE_INCIDENT,
        "I can hear the audio playing in the office.",
        "I heard the announcement go out just fine.",
        "I'm listening to the music with you right now.",
        "Yes — I just heard the chime from the satellite.",
    ):
        assert audio_perception_claim(text), text


def test_audio_claim_detector_negative_table():
    # Warmth and idiom survive: empathy phrasing, future intent, third parties,
    # and SIGHT (she reads state through tools — sight is legitimately hers).
    for text in (
        "I hear you, that's rough.",
        "I hear you — that sounds hard, honestly.",
        "Sounds good, I'll get that queued up.",
        "I'll listen for the chime and let you know what you report back.",
        "Chris said he could hear the audio fine.",
        "I can see the panel is unavailable in HA.",
        "The announce was accepted (200) — tell me if it actually reached you.",
        "Let's see — the speaker shows idle in Home Assistant.",
    ):
        assert not audio_perception_claim(text), text


def test_audio_claim_bounces_once_and_emits_the_honest_retry():
    rec = Recorder()
    honest = "The announce came back 200 — I can't hear the room, did it reach you?"
    graph = build_graph(fake_model(THE_INCIDENT, honest), soul="s")
    out = ask(graph, "did the voice fix take?", identity=CHRIS,
              thread_id="t-audio-bounce", router=chat_router, record_turn=rec)
    assert out == honest
    row = rec.wait(1)[0]
    # raw keeps the original claim — the operator dash's gate diff shows the save
    assert row["raw_reply"] == THE_INCIDENT
    assert row["emitted_reply"] == honest
    assert not row["degraded"] or AUDIO_CLAIM_MARKER not in json.loads(row["degraded"])


def test_audio_claim_surviving_the_bounce_is_emitted_with_the_marker():
    rec = Recorder()
    stubborn = "I definitely heard the audio play on the speaker."
    graph = build_graph(fake_model(THE_INCIDENT, stubborn), soul="s")
    out = ask(graph, "did the voice fix take?", identity=CHRIS,
              thread_id="t-audio-mark", router=chat_router, record_turn=rec)
    assert out == stubborn  # visibility, not censorship
    row = rec.wait(1)[0]
    assert AUDIO_CLAIM_MARKER in json.loads(row["degraded"])


def test_audio_claim_history_surgery_leaves_no_plumbing_behind():
    graph = build_graph(fake_model(THE_INCIDENT, "Honest answer, no ears."), soul="s")
    ask(graph, "did the voice fix take?", identity=CHRIS,
        thread_id="t-audio-surgery", router=chat_router)
    msgs = graph.get_state(
        {"configurable": {"thread_id": "t-audio-surgery", "identity": CHRIS}}
    ).values["messages"]
    joined = " || ".join(str(getattr(m, "content", "")) for m in msgs)
    assert AUDIO_CLAIM_CORRECTION[:40] not in joined   # plumbing never persists
    assert THE_INCIDENT not in joined                  # the fabricated claim is gone
    assert joined.count("Honest answer, no ears.") == 1


def test_audio_claim_correction_never_reaches_the_user():
    # Same internal-plumbing contract as FIX 1's correction.
    assert "internal plumbing" in AUDIO_CLAIM_CORRECTION
    for phrase in ("never mention it",):
        assert phrase in AUDIO_CLAIM_CORRECTION
