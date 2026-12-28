"""The API key's turn when the plan says no (Chris 2026-12-22). Offline: the SDK and the metered model are faked."""

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import anthropic
import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk

from aerys_v2 import factory, plan_key as pk
from aerys_v2.oauth_model import ClaudeOAuthChatModel, OAuthBackendError, PlanRefused
from tests.test_oauth_stream import _delta, _result, fake_sdk

LIMIT_WORDS = "You've hit your session limit · resets 7:10pm (UTC)"          # a real one, 2026-07
SIGN_IN_WORDS = "Failed to authenticate. API Error: 401 Invalid bearer token"  # the CLI with a made-up token, 2026-12-22
USAGE = {"input_tokens": 32000, "output_tokens": 100, "total_tokens": 32100,
         "input_token_details": {"cache_read": 0, "cache_creation": 30000}}
NOW = datetime(2026, 12, 22, 20, 0, tzinfo=timezone.utc)


def _no(words):
    r = _result(words)
    r.is_error = True
    return r


class Ledger:
    def __init__(self, used=0, broken=False):
        self.rows, self.broken, self.told = [used], broken, set()

    def used(self, since):
        if self.broken:
            raise OSError("db down")
        return sum(self.rows)

    def add(self, day, mills):
        if self.broken:
            raise OSError("db down")
        self.rows.append(mills)

    def first_today(self, day, kind):
        first = kind not in self.told
        self.told.add(kind)
        return first

    def not_told(self, day, kind):
        self.told.discard(kind)


@pytest.fixture(autouse=True)
def _someone_is_talking():
    token = factory.TURN_FLAGS.set(set())       # what service.ask() does for a person's turn
    yield
    factory.TURN_FLAGS.reset(token)


@pytest.fixture(autouse=True)
def _no_threads(monkeypatch):
    monkeypatch.setattr(pk.PlanKey, "_aside", staticmethod(lambda work, *args: work(*args)))


class Metered:
    """What ChatAnthropic gives: chunks with block content, usage on them, bind_tools -> a binding."""

    def __init__(self, fail=None, calls=(), pieces=("Hi ", "Chris."), fail_after=False, stop="end_turn"):
        self.fail, self.calls, self.pieces, self.asked, self.bound = fail, list(calls), pieces, [], None
        self.fail_after, self.stop = fail_after, stop

    def bind_tools(self, tools, **kw):
        self.bound = (tools, kw)
        return SimpleNamespace(bound=self, kwargs={"tools": tools, **kw})

    def _stream(self, messages, **kw):
        self.asked.append((messages, kw))
        if self.fail and not self.fail_after:
            raise self.fail
        for p in self.pieces:
            yield ChatGenerationChunk(message=AIMessageChunk(content=[{"type": "text", "text": p, "index": 0}]))
        if self.fail:
            raise self.fail
        yield ChatGenerationChunk(message=AIMessageChunk(
            content="", usage_metadata=USAGE, response_metadata={"stop_reason": self.stop},
            tool_call_chunks=[{"name": n, "args": "{}", "id": f"c{i}", "index": i + 1} for i, n in enumerate(self.calls)]))


def make(monkeypatch, scripts, metered=None, ledger=None, usd=50, tell=None, clock=None):
    made = fake_sdk(monkeypatch, scripts)
    metered = metered or Metered()
    key = pk.PlanKey(ledger or Ledger(), usd, build=lambda m: metered, tell=tell, now=clock or (lambda: NOW))
    return ClaudeOAuthChatModel(plan_key=key), key, metered, made


ASK = [HumanMessage("hi")]


@pytest.mark.parametrize("words", [LIMIT_WORDS, SIGN_IN_WORDS])
def test_plan_says_no_the_key_answers(monkeypatch, words):
    model, key, metered, _ = make(monkeypatch, [[_no(words)], [_no(words)], [_no(words)]])
    token = factory.TURN_FLAGS.set(set())
    try:
        out = model.invoke(ASK)
        assert pk.FLAG in factory.TURN_FLAGS.get()
    finally:
        factory.TURN_FLAGS.reset(token)
    assert out.content == "Hi Chris." and out.response_metadata["wallet"] == "api_key"
    assert len(metered.asked) == 1
    assert key.ledger.rows[1:] == [80]      # 2,000 fresh, 30,000 written, 100 out: $0.004 + $0.075 + $0.001


@pytest.mark.parametrize("scripts", [
    [[RuntimeError("the CLI died")], [RuntimeError("the CLI died")]],
    [[_no("API Error: 529 Overloaded")], [_no("API Error: 529 Overloaded")]],
    [[_no("API Error: 500 Internal server error")], [_no("API Error: 500 Internal server error")]],
])
def test_any_other_failure_never_reaches_the_key(monkeypatch, scripts):
    model, key, metered, _ = make(monkeypatch, scripts)
    with pytest.raises(OAuthBackendError) as err:
        model.invoke(ASK)
    assert not isinstance(err.value, PlanRefused) and metered.asked == [] and key.ledger.rows == [0]


def test_her_own_words_about_limits_are_not_a_no(monkeypatch):
    model, _, metered, _ = make(monkeypatch, [[_result("You've hit your usage limit on cookies, not logged in.")]])
    assert "cookies" in model.invoke(ASK).content and metered.asked == []


def test_off_is_exactly_as_before(monkeypatch):
    fake_sdk(monkeypatch, [[_no(LIMIT_WORDS)]] * 2)
    with pytest.raises(OAuthBackendError, match="session limit"):
        ClaudeOAuthChatModel().invoke(ASK)


@pytest.mark.parametrize("ledger", [Ledger(used=50_000), Ledger(broken=True)])
def test_amount_used_or_count_unreadable_means_no_key(monkeypatch, ledger):
    model, _, metered, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 2, ledger=ledger)
    with pytest.raises(PlanRefused):
        model.invoke(ASK)
    assert metered.asked == []


def test_key_fails_too_the_callers_failover_still_sees_an_outage(monkeypatch):
    model, _, metered, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 2, metered=Metered(fail=RuntimeError("low balance")))
    with pytest.raises(PlanRefused) as err:
        model.invoke(ASK)
    assert factory.is_lifeboat_failure(err.value) and len(metered.asked) == 1


def test_plan_is_skipped_while_it_is_out_then_asked_again(monkeypatch):
    clock = [NOW]
    model, key, metered, made = make(monkeypatch, [[_no(LIMIT_WORDS)]], clock=lambda: clock[0])
    model.invoke(ASK)
    assert key.plan_is_out(model.model) == pk.LIMIT and key.plan_is_out("claude-opus-5-5") is None
    monkeypatch.setattr(ClaudeOAuthChatModel, "_query", lambda self, p: pytest.fail("the plan was asked while out"))
    model.invoke(ASK)
    assert len(metered.asked) == 2
    clock[0] += timedelta(seconds=pk.RECHECK_LIMIT_S + 1)
    monkeypatch.setattr(ClaudeOAuthChatModel, "_query", lambda self, p: "back on the plan")
    assert model.invoke(ASK).content == "back on the plan" and len(metered.asked) == 2
    assert key.plan_is_out(model.model) is None


def test_asked_again_when_the_plan_said_it_is_back():
    key = pk.PlanKey(Ledger(), 50, now=lambda: NOW)
    key.refused("m", pk.LIMIT, (NOW + timedelta(minutes=5)).timestamp())
    key.now = lambda: NOW + timedelta(minutes=6)
    assert key.plan_is_out("m") is None


def test_stream_hands_each_piece_once(monkeypatch):
    model, key, _, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 2)
    chunks = list(model.stream(ASK))
    assert [c.content for c in chunks if c.content] == ["Hi ", "Chris."]
    whole = chunks[0]
    for c in chunks[1:]:
        whole += c
    assert whole.usage_metadata["input_tokens"] == 32000 and key.ledger.rows[1:] == [80]


def test_stream_never_starts_over_after_words_are_out(monkeypatch):
    model, _, metered, _ = make(monkeypatch, [[_delta("The first "), _no(LIMIT_WORDS)]])
    got = []
    with pytest.raises(PlanRefused):
        for c in model.stream(ASK):
            got.append(c.content)
    assert "".join(got) == "The first " and metered.asked == []


@pytest.mark.parametrize("name,forced", [("claude-sonnet-5-5", False), ("claude-haiku-5-5", True)])
def test_tools_go_along_and_forcing_follows_the_model(monkeypatch, name, forced):
    metered = Metered(calls=["home_control"], pieces=())
    model, _, _, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 3, metered=metered)
    model = model.model_copy(update={"model": name})
    tool = {"type": "function", "function": {"name": "home_control", "description": "d",
                                             "parameters": {"type": "object", "properties": {}}}}
    out = model.bind_tools([tool], tool_choice="any").invoke(ASK)
    assert [c["name"] for c in out.tool_calls] == ["home_control"]
    tools, kw = metered.bound
    assert tools[0]["function"]["name"] == "home_control" and (kw == {"tool_choice": "any"}) is forced


def test_real_metered_model_takes_what_we_hand_it():
    """The real class, no network: our tool shape binds, and its request carries the tools and our cache marks."""
    from aerys_v2.anthropic_model import _PrefixCached
    real = _PrefixCached(model="claude-sonnet-5-5", api_key="x", max_tokens=10, cache_prefix=True)
    bound = real.bind_tools([{"type": "function", "function": {"name": "t", "description": "d",
                                                               "parameters": {"type": "object", "properties": {}}}}])
    payload = bound.bound._get_request_payload(ASK, **bound.kwargs)
    assert payload["tools"][0]["name"] == "t" and "input_schema" in payload["tools"][0]


def test_he_is_told_once_a_day(monkeypatch):
    said = []
    key = pk.PlanKey(Ledger(used=1250), 50, tell=said.append, now=lambda: NOW)
    key._tell(pk.LIMIT)
    key._tell(pk.LIMIT)
    assert len(said) == 1 and "usage limit" in said[0] and "$1.25 of $50" in said[0]
    key._tell(pk.SIGN_IN)       # the one he has to fix himself is never hidden by the other
    assert len(said) == 2 and "sign-in" in said[1]


def test_a_message_that_did_not_go_out_is_tried_again():
    said = []

    def flaky(text):
        said.append(text)
        if len(said) == 1:
            raise OSError("discord down")
    key = pk.PlanKey(Ledger(), 50, tell=flaky, now=lambda: NOW)
    key._tell(pk.LIMIT)
    key._tell(pk.LIMIT)
    key._tell(pk.LIMIT)
    assert len(said) == 2


def test_he_is_not_told_when_the_key_did_not_answer(monkeypatch):
    said = []
    model, _, _, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 2, metered=Metered(fail=RuntimeError("low")), tell=said.append)
    token = factory.TURN_FLAGS.set(set())
    try:
        with pytest.raises(PlanRefused):
            model.invoke(ASK)
        assert said == [] and pk.FLAG not in factory.TURN_FLAGS.get()
    finally:
        factory.TURN_FLAGS.reset(token)


def _status_error(status):
    req = httpx.Request("POST", "https://x")
    return anthropic.APIStatusError("overloaded", response=httpx.Response(status, request=req), body=None)


def test_a_key_answer_that_breaks_off_is_counted_and_reads_as_an_outage(monkeypatch):
    model, key, _, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 2, metered=Metered(fail=_status_error(200), fail_after=True))
    got = []
    with pytest.raises(OAuthBackendError) as err:
        for c in model.stream([HumanMessage("x" * 90_000)]):
            got.append(c.content)
    assert "".join(got) == "Hi Chris." and factory.is_lifeboat_failure(err.value)
    assert 70 <= key.ledger.rows[-1] <= 80      # about 30,000 tokens written to the cache


def test_a_call_the_api_turned_away_is_free(monkeypatch):
    model, key, _, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 2, metered=Metered(fail=_status_error(400)))
    with pytest.raises(PlanRefused):
        model.invoke(ASK)
    assert key.ledger.rows == [0]


@pytest.mark.parametrize("stream", [False, True])
def test_the_key_is_tried_once_a_call(monkeypatch, stream):
    model, key, metered, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 3, metered=Metered(fail=RuntimeError("down")))
    key.refused(model.model, pk.LIMIT)
    with pytest.raises(PlanRefused):
        list(model.stream(ASK)) if stream else model.invoke(ASK)
    assert len(metered.asked) == 1


def test_one_passing_401_gets_its_second_try(monkeypatch):
    for on in (True, False):
        model, _, metered, _ = make(monkeypatch, [[_no(SIGN_IN_WORDS)], [_delta("Back."), _result("Back.")], [_result("")]])
        if not on:
            model = ClaudeOAuthChatModel()
        assert "".join(c.content for c in model.stream(ASK)) == "Back." and metered.asked == []


def test_half_a_tool_call_never_runs(monkeypatch):
    model, _, _, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 2, metered=Metered(calls=["send"], stop="max_tokens"))
    with pytest.raises(PlanRefused):
        model.invoke(ASK)


def test_the_meter_alone():
    out = {"status": "rejected", "overage_status": "rejected"}
    assert pk.refusal_kind("something", status=429, meter=out) == pk.LIMIT
    assert pk.refusal_kind("API Error: 529 Overloaded", status=529, meter=out) is None
    assert pk.refusal_kind("API Error: 529 Overloaded", meter=out) is None
    assert pk.refusal_kind("something", meter={**out, "overage_status": "allowed_warning"}) is None
    assert pk.refusal_kind("API Error: 403 forbidden by proxy", status=403) is None


def test_every_model_she_can_run_on_the_plan_has_its_price():
    from aerys_v2.config import Settings
    fields = Settings.model_fields
    for name in ("model", "tier_fast_model", "tier_standard_model", "tier_deep_model"):
        assert fields[name].default in pk.PRICES, name
    small = {"input_tokens": 14_000, "output_tokens": 0, "input_token_details": {"cache_creation": 14_000}}
    big = {"input_tokens": 200_000, "output_tokens": 0}
    assert pk.cost_mills("claude-haiku-5-5", small) == 2 and pk.cost_mills("claude-haiku-5-5", big) == 100


def test_unwritten_spend_still_counts():
    ledger = Ledger()
    key = pk.PlanKey(ledger, 0.1, now=lambda: NOW)
    ledger.broken = True
    key.spent("claude-sonnet-5-5", USAGE)
    key.spent("claude-sonnet-5-5", USAGE)
    ledger.broken = False
    assert key._unwritten == 160 and key.room() is False
    key.spent("claude-sonnet-5-5", USAGE)
    assert ledger.rows == [0, 240] and key._unwritten == 0


def test_cycle_and_unknown_price():
    assert pk.cycle_start(date(2026, 12, 22), 7) == date(2026, 12, 7)
    assert pk.cycle_start(date(2027, 1, 3), 7) == date(2026, 12, 7)
    assert pk.cost_mills("claude-new", USAGE) > pk.cost_mills("claude-opus-5-5", USAGE) > 80


@pytest.mark.parametrize("words,kind", [
    (LIMIT_WORDS, pk.LIMIT), ("You've hit your weekly limit · resets Dec 26", pk.LIMIT), (SIGN_IN_WORDS, pk.SIGN_IN),
    ("Not logged in · Please run /login", pk.SIGN_IN), ("API Error: 529 Overloaded", None),
    ("API Error: 400 cache_control", None), ("", None), ("API Error: 429 rate_limit_error", pk.BUSY),
    ("You've hit your session limit (API Error: 429)", pk.LIMIT),
    ("API Error: Server is temporarily limiting requests (not your usage limit)", pk.BUSY)])
def test_kinds(words, kind):
    assert pk.refusal_kind(words) == kind


#: How the CLI words a used-up plan, beside "You've hit your session limit" (its own list, read out of version 2.1.292).
USED_UP = ["You're out of usage credits · resets 7:10pm (UTC)", "You're out of extra usage · resets 7pm (UTC)",
           "You've reached your Fable limit. Switch to another model to continue.",
           "You've hit your org's monthly spend limit · ask your admin for a higher limit",
           "You've hit your team's shared budget · ask your admin to raise it",
           "Your org is out of usage · contact your admin"]


@pytest.mark.parametrize("status", [None, 429])
@pytest.mark.parametrize("words", USED_UP)
def test_every_way_the_plan_says_it_is_used_up(words, status):
    assert pk.refusal_kind(words, status=status) == pk.LIMIT


@pytest.mark.parametrize("words", ["Opus 5.6 requires usage credits. Switch to another model to continue.",
                                   "Usage credits are required for long context requests",
                                   "You're now using usage credits", "Your seat type doesn't include usage credits"])
def test_a_model_the_plan_never_had_is_not_a_used_up_plan(words):
    assert pk.refusal_kind(words) is None


def test_out_of_credits_he_is_told_and_the_plan_is_left_alone(monkeypatch):
    """Read as a passing "too many requests" (429), the key answered without a word to him, and the plan was asked again
    every two minutes."""
    said, no = [], _no(USED_UP[0])
    no.api_error_status = 429
    model, key, metered, _ = make(monkeypatch, [[no]] * 3, tell=said.append)
    assert model.invoke(ASK).response_metadata["wallet"] == "api_key" and len(metered.asked) == 1
    assert len(said) == 1 and "usage limit" in said[0]
    assert key._out[model.model] == (NOW + timedelta(seconds=pk.RECHECK_LIMIT_S), pk.LIMIT)


def test_needs_a_database_and_an_amount():
    s = SimpleNamespace(plan_key_monthly_usd=0, database_url="x", plan_key_cycle_day=7)
    assert pk.plan_key_for(s) is None
    assert pk.plan_key_for(SimpleNamespace(plan_key_monthly_usd=50, database_url=None, plan_key_cycle_day=7)) is None


def test_a_plan_that_answers_is_back_at_once(monkeypatch):
    model, key, metered, _ = make(monkeypatch, [], ledger=Ledger(used=50_000))      # no room, so the plan is asked
    key.refused(model.model, pk.LIMIT)
    monkeypatch.setattr(ClaudeOAuthChatModel, "_query", lambda self, p: "back on the plan")
    assert model.invoke(ASK).content == "back on the plan"
    assert key.plan_is_out(model.model) is None and metered.asked == []


@pytest.mark.parametrize("stream", [False, True])
def test_her_background_work_never_uses_the_key(monkeypatch, stream):
    model, key, metered, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 3)
    key.refused(model.model, pk.LIMIT)
    token = factory.TURN_FLAGS.set(None)
    try:
        with pytest.raises(PlanRefused):
            list(model.stream(ASK)) if stream else model.invoke(ASK)
    finally:
        factory.TURN_FLAGS.reset(token)
    assert metered.asked == []


@pytest.mark.parametrize("voice", [False, True])
def test_a_persons_turn_reaches_the_key_through_the_real_door(monkeypatch, voice):
    """service.ask and the real chat graph, not a flag set by the test: LangGraph runs her node in its own context."""
    from langgraph.checkpoint.memory import InMemorySaver
    from aerys_v2 import service

    factory.TURN_FLAGS.set(None)
    model, _, metered, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 3)
    rows = []
    graph = factory.build_graph(model, soul="You are Aerys.", checkpointer=InMemorySaver())
    reply = service.ask(graph, "hi", identity={"person_id": "p", "channel": "voice" if voice else "dm"},
                        thread_id="voice:p" if voice else "dm:p", record_turn=rows.append)
    assert reply == "Hi Chris." and len(metered.asked) == 1
    assert pk.FLAG in str(rows)


def test_her_actions_reach_the_key_through_the_real_loop(monkeypatch):
    from langchain_core.tools import tool
    from aerys_v2.action_loop import AgentToolModels, build_agent_action_graph

    @tool
    def timer(minutes: int) -> str:
        """Start a timer."""
        return "started"
    model, _, metered, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 3)
    loop = build_agent_action_graph(AgentToolModels(model, (model, False)), "You are Aerys.", [timer])
    out = loop.invoke({"messages": [HumanMessage("hi")]}, {"configurable": {"thread_id": "t"}})
    assert out["messages"][-1].content == "Hi Chris." and metered.asked


def test_too_many_requests_is_a_short_pause_and_no_message(monkeypatch):
    said, clock = [], [NOW]
    busy = _no("API Error: 429 This request would exceed your account's rate limit")
    model, key, metered, _ = make(monkeypatch, [[busy], [busy], [busy]], tell=said.append, clock=lambda: clock[0])
    assert model.invoke(ASK).content == "Hi Chris." and said == []
    clock[0] += timedelta(seconds=pk.RECHECK_BUSY_S - 1)
    assert key.plan_is_out(model.model) == pk.BUSY
    clock[0] += timedelta(seconds=2)
    assert key.plan_is_out(model.model) is None
    assert pk.refusal_kind("x", status=429, meter={"status": "rejected", "overage_status": "rejected"}) == pk.LIMIT


def test_he_hears_once_a_month_that_the_amount_is_used(monkeypatch):
    said = []
    model, key, metered, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 8, ledger=Ledger(used=50_000), tell=said.append)
    for _ in range(3):
        with pytest.raises(PlanRefused):
            model.invoke(ASK)
    assert len(said) == 1 and "$50" in said[0] and "January 7" in said[0] and metered.asked == []


def test_an_unreadable_count_is_not_called_used_up(monkeypatch):
    said = []
    model, _, _, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 2, ledger=Ledger(broken=True), tell=said.append)
    with pytest.raises(PlanRefused):
        model.invoke(ASK)
    assert said == []


def test_a_trickling_answer_has_an_end(monkeypatch):
    model, key, _, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 2, metered=Metered(pieces=("a", "b", "c")))
    ticks = iter([0, 0, 1, 61, 62, 63, 64])
    monkeypatch.setattr("aerys_v2.oauth_model.time", SimpleNamespace(monotonic=lambda: next(ticks, 99)))
    gen, got = model._on_key([HumanMessage("x" * 30_000)], pk.LIMIT), []
    with pytest.raises(OAuthBackendError, match="took over"):
        for piece in gen:
            got.append(piece)
    assert got and "c" not in got and key.ledger.rows[-1] >= 1      # what came was billed


NOT_YOURS = "API Error: Server is temporarily limiting requests (not your usage limit)"


def test_used_up_is_never_said_for_a_passing_429(monkeypatch):
    said = []
    model, _, _, _ = make(monkeypatch, [[_no(NOT_YOURS)]] * 4, ledger=Ledger(used=50_000), tell=said.append)
    with pytest.raises(PlanRefused):
        model.invoke(ASK)
    assert said == []


@pytest.mark.parametrize("stream", [False, True])
def test_used_up_is_not_said_when_the_plan_then_answers(monkeypatch, stream):
    said = []
    model, key, _, _ = make(monkeypatch, [[_delta("Back."), _result("Back.")]] * 2, ledger=Ledger(used=50_000), tell=said.append)
    key.refused(model.model, pk.LIMIT)
    out = "".join(c.content for c in model.stream(ASK)) if stream else model.invoke(ASK).content
    assert out == "Back." and said == []


def test_used_up_names_a_broken_sign_in_even_after_a_limit(monkeypatch):
    said = []
    model, key, _, _ = make(monkeypatch, [[_no(LIMIT_WORDS)], [_no(LIMIT_WORDS)]] + [[_no(SIGN_IN_WORDS)]] * 4,
                            ledger=Ledger(used=50_000), tell=said.append)
    with pytest.raises(PlanRefused):
        model.invoke(ASK)
    for _ in range(3):
        with pytest.raises(PlanRefused):
            model.invoke(ASK)
    assert len(said) == 2 and "usage limit" in said[0] and "needs you" in said[1]


def test_one_passing_429_gets_its_second_try_on_the_stream(monkeypatch):
    for on in (True, False):
        model, _, metered, _ = make(monkeypatch, [[_no(NOT_YOURS)], [_delta("Back."), _result("Back.")], [_result("")]])
        if not on:
            model = ClaudeOAuthChatModel()
        assert "".join(c.content for c in model.stream(ASK)) == "Back." and metered.asked == []


def test_a_finished_answer_is_kept_even_a_moment_late(monkeypatch):
    model, _, _, _ = make(monkeypatch, [[_no(LIMIT_WORDS)]] * 2)
    ticks = iter([0, 1, 2, 61])
    monkeypatch.setattr("aerys_v2.oauth_model.time", SimpleNamespace(monotonic=lambda: next(ticks, 99)))
    got = list(model._on_key(ASK, pk.LIMIT))
    assert got[:2] == ["Hi ", "Chris."] and got[-1].usage_metadata
