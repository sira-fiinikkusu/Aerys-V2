"""Chris 12/04 10:22: "password check: if i ask her to keep a code she should be allowed to keep it".

Scope (said to him the same morning, on #257): his OWN explicit ask, i.e. the remember tool when he is the caller
(owner_person_id, not a voice only assumed to be him) and his own words this turn ask to keep exactly this fact
(Jev's keep-ask question, asked only when the said-code question would refuse), his /aerys-tell, and the new value
in his /aerys-correct. Card numbers, keys, tokens, URL credentials and random labelled secrets still refuse; anything
mined, overheard or inherited still goes through Jev. Codex on cd7d32d (NOT READY): a word match proved the words
were his, not that he asked; an unrelated negation refused his real ask; /correct exempted the old row's words."""
from types import SimpleNamespace

import pytest

from aerys_v2.services import secret_guard as sg
from aerys_v2.services.secret_guard import SECRET_REFUSAL, memory_secret_kind
from aerys_v2.tools.remember import (CURRENT_TURN_TEXT, KEPT_PREFIX, build_remember_tool, owner_asked_to_keep,
                                     refusal_for)
from aerys_v2.state import VOICE_OWNER_ASSUMED_KEY

OWNER = "6e6bcbed-03ef-4d17-95d2-89c467414335"
OTHER = "00000000-0000-4000-8000-000000000002"
SAID = "remember the side door code is tulip"
FACT = "the side door code is tulip"
CARD = "my card is 4111 1111 1111 1111"
KEY = "my api key is sk-ant-api03-" + "A" * 40
LONG = "Xk9mP2qR7vT4wZ8nL3bY"
PASSWORD = "the wifi password is " + LONG
ASKS = []


def fake_keep_ask(speaker, message, fact):
    """Stands in for Jev: yes only for 'remember <fact>' said in the speaker's own voice, nothing added."""
    ASKS.append((speaker, message, fact))
    m = message.lower()
    own = not any(w in m for w in ("said remember", "told me", "don't save", "do not save"))
    return 0.95 if own and ("remember " + fact.lower()) in m else 0.02


@pytest.fixture(autouse=True)
def _jev():
    ASKS.clear()
    sg.set_said_check(lambda t: 0.99 if "tulip" in t or "4417" in t else 0.0)
    sg.set_keep_ask_check(fake_keep_ask)
    token = CURRENT_TURN_TEXT.set("")
    yield
    CURRENT_TURN_TEXT.reset(token)
    sg.set_said_check(None)
    sg.set_keep_ask_check(None)


def cfg(user_id=OWNER, **extra):
    return {"configurable": {"identity": {"user_id": user_id, "display_name": "Chris", "privacy_context": "private",
                                           "platform": "discord", "channel_id": "1", **extra}}}


def tool_with(records, owner=OWNER):
    return build_remember_tool(lambda r: records.append(r) or "insert", key_labeler=lambda f: "home.side_door",
                               owner_person_id=owner)


# --- the guard itself ------------------------------------------------------------------------------------

def test_owner_asked_skips_only_jevs_said_code_question():
    assert memory_secret_kind(FACT) == sg.SAID_KIND
    assert memory_secret_kind(FACT, owner_asked=True) is None
    assert memory_secret_kind(CARD, owner_asked=True) == "card number"
    assert memory_secret_kind(KEY, owner_asked=True) == "API key"
    assert memory_secret_kind("wifi password: Xk9mP2qR7vT4wZ8nL3bY", owner_asked=True) is None      # 12/04 10:47
    assert memory_secret_kind("my token is " + LONG, owner_asked=True) == "labelled secret"
    assert memory_secret_kind(FACT, owner_asked="yes") == sg.SAID_KIND      # only a real True counts


def test_the_keep_ask_line_and_its_outages():
    for p, want in ((0.8, True), (0.79, False), (None, False)):
        sg.set_keep_ask_check(lambda s, m, f, p=p: p)
        assert sg.owner_asked_to_keep_this("Chris", SAID, FACT) is want
    sg.set_keep_ask_check(None)
    assert sg.owner_asked_to_keep_this("Chris", SAID, FACT) is False         # not installed: not his ask
    sg.set_keep_ask_check(lambda s, m, f: 0.99)
    assert sg.owner_asked_to_keep_this("Chris", SAID + ". " + "x" * 9000, FACT) is True    # no length cut (Codex r2)
    assert sg.owner_asked_to_keep_this("Chris", "", FACT) is False


def test_the_jev_keep_ask_client():
    class Ok:
        def __init__(self, v): self.v = v
        def system_one(self, **kw):
            assert kw["state"] == {"speaker": "Chris", "message": SAID, "fact": FACT}
            assert kw["questions"]["q"]["type"] == "noul"
            return SimpleNamespace(answers={"q": SimpleNamespace(noul=self.v)})
    class Boom:
        def system_one(self, **kw): raise RuntimeError("down")
    assert sg.jev_keep_ask_check("k", client=Ok(0.91))("Chris", SAID, FACT) == 0.91
    assert sg.jev_keep_ask_check("k", client=Ok(True))("Chris", SAID, FACT) is None
    assert sg.jev_keep_ask_check("k", client=Boom())("Chris", SAID, FACT) is None


def test_install_sets_and_clears_both_checks():
    key = SimpleNamespace(get_secret_value=lambda: "k")
    assert sg.install_said_check(SimpleNamespace(memory_secret_jev=True, typesafe_api_key=key)) is True
    assert sg._said_check is not None and sg._keep_ask_check is not None
    assert sg.install_said_check(SimpleNamespace(memory_secret_jev=False, typesafe_api_key=key)) is False
    assert sg._said_check is None and sg._keep_ask_check is None


# --- the remember tool ------------------------------------------------------------------------------------

def test_his_own_ask_keeps_the_code_and_the_writer_is_told():
    records = []
    CURRENT_TURN_TEXT.set(SAID)
    assert tool_with(records).invoke({"fact": FACT}, config=cfg()).startswith(KEPT_PREFIX)
    assert records[0]["owner_asked"] is True
    assert ASKS == [("Chris", SAID, FACT)]


def test_an_unrelated_negation_in_his_turn_does_not_refuse_his_ask():
    """Codex finding 2: the word check compared negations across the whole turn and refused this."""
    records = []
    CURRENT_TURN_TEXT.set(SAID + ". I do not need the lights changed")
    assert tool_with(records).invoke({"fact": FACT}, config=cfg()).startswith(KEPT_PREFIX)
    assert records[0]["owner_asked"] is True


@pytest.mark.parametrize("turn", [
    FACT,                                                   # Codex finding 1: he only said it, never asked to keep
    "Alex said remember the side door code is tulip",      # someone else's request, relayed
    "the side door code is tulip, don't save that",
    "what do you know about the side door?",
    "",
])
def test_words_that_are_not_his_ask_are_refused(turn):
    records = []
    CURRENT_TURN_TEXT.set(turn)
    assert tool_with(records).invoke({"fact": FACT}, config=cfg()) == SECRET_REFUSAL
    assert records == []


@pytest.mark.parametrize("who", ["someone else", "assumed voice", "no owner configured"])
def test_nobody_but_the_owner_and_never_on_an_assumed_voice(who):
    records = []
    owner, config = OWNER, cfg()
    CURRENT_TURN_TEXT.set(SAID)
    if who == "someone else":
        config = cfg(OTHER)
    elif who == "assumed voice":
        config = cfg(**{VOICE_OWNER_ASSUMED_KEY: True})
    else:
        owner = None
    assert tool_with(records, owner).invoke({"fact": FACT}, config=config) == SECRET_REFUSAL
    assert records == [] and ASKS == []                     # Jev is never even asked


@pytest.mark.parametrize("fact", [CARD, KEY])
def test_his_own_ask_never_keeps_a_card_or_a_key(fact):
    records = []
    CURRENT_TURN_TEXT.set("remember " + fact)
    assert tool_with(records).invoke({"fact": fact}, config=cfg()) == SECRET_REFUSAL
    assert records == [] and ASKS == []


def test_no_extra_jev_call_for_an_ordinary_fact():
    records = []
    CURRENT_TURN_TEXT.set("remember the pool guy comes on Tuesdays")
    assert tool_with(records).invoke({"fact": "the pool guy comes on Tuesdays"}, config=cfg()).startswith(KEPT_PREFIX)
    assert ASKS == [] and records[0]["owner_asked"] is False


def test_owner_asked_to_keep_reads_code_owned_facts_only():
    CURRENT_TURN_TEXT.set(SAID)
    ident = cfg()["configurable"]["identity"]
    assert owner_asked_to_keep(FACT, ident, OWNER) is True
    assert owner_asked_to_keep(FACT, dict(ident, user_id=OTHER), OWNER) is False
    assert owner_asked_to_keep(FACT + " and the alarm is 4417", ident, OWNER) is False   # added to what he said


# --- the writer funnel ------------------------------------------------------------------------------------

class _NoSql:
    def execute(self, *a, **k):
        raise _Reached


class _Reached(Exception):
    pass


def _triage(value=FACT, **kw):
    from aerys_v2.workers.extraction import triage_memory
    return triage_memory(_NoSql(), person_id=OWNER, key_label="home.side_door", value_text=value, content=value,
                         context=None, event_date=None, embedding="[0.1]", source_platform="discord",
                         privacy_level="private", created_at="2026-12-04T15:00:00+00:00", **kw)


def test_triage_keeps_it_only_when_the_tool_says_he_asked():
    assert _triage() == "skipped"                                  # the extractor's path: refused as before
    with pytest.raises(_Reached):
        _triage(owner_asked=True)                                  # past the guard, on to the dedup SQL
    assert _triage(owner_asked="true") == "skipped"
    assert _triage(CARD, owner_asked=True) == "skipped"


def test_the_house_writer_passes_the_flag_through():
    import inspect
    from aerys_v2 import factory
    assert 'owner_asked=record.get("owner_asked") is True' in inspect.getsource(factory.remember_writer_for)


# --- /aerys-tell and /aerys-correct -----------------------------------------------------------------------

def test_tell_keeps_his_code_and_refuses_everyone_elses():
    from test_discord_commands import FakeConn, PERSON
    from aerys_v2.transports.discord_commands import tell
    conn = FakeConn()
    assert tell(conn, PERSON, FACT, lambda t: [0.1], "private") == SECRET_REFUSAL and conn.calls == []
    assert tell(conn, PERSON, FACT, lambda t: [0.1], "private", owner=True) != SECRET_REFUSAL and conn.writes()
    conn = FakeConn()
    assert tell(conn, PERSON, CARD, lambda t: [0.1], "private", owner=True) == SECRET_REFUSAL and conn.calls == []


def test_correct_exempts_only_his_new_value_never_the_old_rows_words():
    from test_discord_commands import FakeConn, PERSON, CREATED
    from aerys_v2.transports.discord_commands import correct
    old = ("mem-1", "likes flowers", "basic.note", "chat", "private", CREATED)
    conn = FakeConn([("ILIKE", [old])])
    assert correct(conn, PERSON, "flowers", "the side door code is 4417", lambda t: [0.1]) == SECRET_REFUSAL
    conn = FakeConn([("ILIKE", [old])])
    reply = correct(conn, PERSON, "flowers", "the side door code is 4417", lambda t: [0.1], owner=True)
    assert "4417" in reply and conn.writes()
    # Codex finding 3: a mined code in the old row's context would be copied into the replacement.
    old = ("mem-1", "likes flowers", "basic.note", "the side door code is tulip", "private", CREATED)
    conn = FakeConn([("ILIKE", [old])])
    assert correct(conn, PERSON, "flowers", "likes roses", lambda t: [0.1], owner=True) == SECRET_REFUSAL
    assert conn.writes() == []
    old = ("mem-1", "the side door code is tulip", "home.side_door", None, "private", CREATED)
    conn = FakeConn([("ILIKE", [old])])
    reply = correct(conn, PERSON, "side door", "the side door code is 4417", lambda t: [0.1], owner=True)
    assert "tulip" not in reply and conn.writes()


def test_the_slash_commands_decide_owner_from_owner_person_id_only():
    import inspect
    from aerys_v2.transports import discord_interactions as di
    src = inspect.getsource(di.attach_interactions)
    assert "owner=_is_owner(pid)" in src and 'str(person_id) == str(owner_person_id)' in src


# --- the card path -----------------------------------------------------------------------------------------

def test_the_card_precheck_asks_only_when_the_code_check_refuses():
    calls = []
    assert refusal_for(FACT) == SECRET_REFUSAL
    assert refusal_for(FACT, owner_ask=lambda: calls.append(1) or True) is None and calls == [1]
    assert refusal_for(FACT, owner_ask=lambda: False) == SECRET_REFUSAL
    assert refusal_for(CARD, owner_ask=lambda: calls.append(2) or True) == SECRET_REFUSAL and calls == [1]
    assert refusal_for("likes tea", owner_ask=lambda: calls.append(3) or True) is None and calls == [1]


def _card_and_tap(identity, fact, said, messages=()):
    from test_hands_gate import OWNER as GATE_OWNER, Box
    from test_outside_guard import OWNER_THREAD, request
    from aerys_v2.outside_guard import OUTSIDE_ACTION, action_executor, outside_guard
    records = []
    b = Box(executors={OUTSIDE_ACTION: action_executor([build_remember_tool(
        lambda r: records.append(r) or "insert", owner_person_id=GATE_OWNER)])})
    req = request(list(messages), name="remember", args={"fact": fact})
    req.runtime.config["configurable"].update(identity=identity, thread_id=OWNER_THREAD)
    token = CURRENT_TURN_TEXT.set(said)
    try:
        out = outside_guard(req, lambda r: pytest.fail("direct"), gate=b.gate)
    finally:
        CURRENT_TURN_TEXT.reset(token)
    row = next(iter(b.approval_store.rows.values()), None)
    if row is not None:
        b.tap()
        b.watcher.tick()
    return records, row, out


def test_an_unsure_voice_card_carries_his_ask_and_his_tap_keeps_it():
    """The card asks "was this you?" (an unsure voice); his tap settles who spoke, and his words were the ask."""
    from test_hands_gate import UNTAGGED
    records, row, _ = _card_and_tap(UNTAGGED, FACT, SAID)
    assert row is not None and row.summary.startswith("Was this you?")
    assert records and records[0]["owner_asked"] is True


def test_a_code_he_only_mentioned_or_she_read_never_reaches_his_card():
    from langchain_core.messages import ToolMessage
    from test_hands_gate import TEXT, UNTAGGED
    page = ToolMessage(content=FACT, name="read_web_page", tool_call_id="r")
    for ident, said, msgs in ((TEXT, "what does that page say?", [page]), (UNTAGGED, FACT, [])):
        records, row, _ = _card_and_tap(ident, FACT, said, msgs)
        assert row is None and records == []


# --- Chris 12/04 10:47: "she should be allowed to store long passwords" -------------------------------------------

@pytest.mark.parametrize("text,want", [
    (PASSWORD, True), ("passphrase: " + LONG, True), ("pwd=" + LONG, True), ("my password is " + LONG + ".", True),
    ("my token is " + LONG, False), ("api key: " + LONG, False), ("client_secret = '" + LONG + "'", False),
    ("Bearer " + LONG, False), ("key: " + LONG, False), ("SOME_SERVICE_KEY=" + LONG, False),
    (PASSWORD + " and my token is " + LONG, False), ("password " + LONG + " card 4111 1111 1111 1111", False),
    ("the password is tulip", False), ("likes tea", False),
])
def test_password_only_is_a_password_and_nothing_else(text, want):
    assert sg.password_only(text) is want


def test_his_ask_keeps_a_long_password():
    records = []
    CURRENT_TURN_TEXT.set("remember " + PASSWORD)
    assert tool_with(records).invoke({"fact": PASSWORD}, config=cfg()).startswith(KEPT_PREFIX)
    assert records[0]["owner_asked"] is True and ASKS == [("Chris", "remember " + PASSWORD, PASSWORD)]
    with pytest.raises(_Reached):
        _triage(PASSWORD, owner_asked=True)


@pytest.mark.parametrize("turn,ident,fact", [
    (PASSWORD, None, PASSWORD),                              # he only said it
    ("remember " + PASSWORD, OTHER, PASSWORD),               # someone else asks
    ("remember my token is " + LONG, None, "my token is " + LONG),   # a token is not a password
])
def test_a_long_password_stays_refused_otherwise(turn, ident, fact):
    records = []
    CURRENT_TURN_TEXT.set(turn)
    assert tool_with(records).invoke({"fact": fact}, config=cfg(ident or OWNER)) == SECRET_REFUSAL
    assert records == []
    assert _triage(fact) == "skipped"


def test_tell_keeps_his_long_password_but_never_a_token():
    from test_discord_commands import FakeConn, PERSON
    from aerys_v2.transports.discord_commands import tell
    conn = FakeConn()
    assert tell(conn, PERSON, PASSWORD, lambda t: [0.1], "private") == SECRET_REFUSAL and conn.calls == []
    assert tell(conn, PERSON, PASSWORD, lambda t: [0.1], "private", owner=True) != SECRET_REFUSAL and conn.writes()
    conn = FakeConn()
    assert tell(conn, PERSON, "my token is " + LONG, lambda t: [0.1], "private", owner=True) == SECRET_REFUSAL
    assert conn.calls == []


# --- Codex on b52ed4a: his ask covers his words, never the generated label ---------------------------------------

def test_a_generated_label_carrying_a_code_never_rides_on_his_ask():
    """The labeler is a model: a label like basic.alarm_code_is_bluebird is not what he approved."""
    sg.set_said_check(lambda t: 0.99 if "tulip" in t or "bluebird" in t else 0.0)
    records = []
    tool = build_remember_tool(lambda r: records.append(r) or "insert",
                               key_labeler=lambda f: "basic.alarm_code_is_bluebird", owner_person_id=OWNER)
    CURRENT_TURN_TEXT.set(SAID)
    assert tool.invoke({"fact": FACT}, config=cfg()).startswith(KEPT_PREFIX)
    assert records[0]["key_label"].startswith("remember.") and "bluebird" not in records[0]["key_label"]
    from aerys_v2.workers.extraction import triage_memory
    assert triage_memory(_NoSql(), person_id=OWNER, key_label="basic.alarm_code_is_bluebird", value_text=FACT,
                         content=FACT, context=None, event_date=None, embedding="[0.1]", source_platform="discord",
                         privacy_level="private", created_at="2026-12-04T15:00:00+00:00",
                         owner_asked=True) == "skipped"
    assert triage_memory(_NoSql(), person_id=OWNER, key_label="home.side_door", value_text=FACT, content=FACT,
                         context="the alarm code is bluebird", event_date=None, embedding="[0.1]",
                         source_platform="discord", privacy_level="private",
                         created_at="2026-12-04T15:00:00+00:00", owner_asked=True) == "skipped"


# --- through the real ask() and the real action graph (advisor 12/04: the keep-ask tests set the turn by hand) ---------

def _through_ask(turns, owner):
    """turns: [(his text, [scripted model steps])]. Returns (records written, what Jev's keep-ask was handed)."""
    pytest.importorskip("langchain.agents")
    from langchain_core.messages import AIMessage  # noqa: F401
    from test_action_loop_agent import Rec
    from test_d79_text_one_loop import NoCalls, run
    from aerys_v2.action_loop import AgentToolModels, build_agent_action_graph
    from aerys_v2.factory import build_graph
    records, script, log = [], [], []
    for _, steps in turns:
        script.extend(steps)
    remember = build_remember_tool(lambda r: records.append(r) or "insert", key_labeler=lambda f: "home.side_door",
                                   owner_person_id=owner)
    rec = lambda n: Rec(label=n, script=script, log=log)  # noqa: E731
    action = build_agent_action_graph(AgentToolModels(rec("conv"), (rec("std"), True), (rec("fast"), True)), "SOUL",
                                      [remember])
    chat = build_graph(NoCalls(), soul="s")
    for text, _ in turns:
        run(text, graph=chat, action=action)
    return records, list(ASKS)


def _keep(fact):
    from langchain_core.messages import AIMessage
    return [AIMessage(content="", tool_calls=[{"id": "r1", "name": "remember", "args": {"fact": fact}}]),
            AIMessage(content="Kept it.")]


def test_through_ask_his_own_ask_reaches_jev_as_his_turn_and_is_kept():
    from test_d79_text_one_loop import OWNER as D79_OWNER
    records, asks = _through_ask([(SAID, _keep(FACT))], D79_OWNER)
    assert asks and asks[-1][1].endswith(SAID) and asks[-1][2] == FACT
    assert records and records[0]["owner_asked"] is True and records[0]["fact"] == FACT


def test_through_ask_a_code_he_only_mentioned_is_refused_even_if_she_tries_to_keep_it():
    from test_d79_text_one_loop import OWNER as D79_OWNER
    records, asks = _through_ask([(FACT, _keep(FACT))], D79_OWNER)
    assert records == [] and asks and asks[-1][1].endswith(FACT)


def test_through_ask_someone_elses_ask_never_asks_jev_and_is_refused():
    from test_d79_text_one_loop import OWNER as D79_OWNER
    records, asks = _through_ask([(SAID, _keep(FACT))], OTHER)        # the owner is someone else
    assert records == [] and asks == []
    assert D79_OWNER != OTHER
