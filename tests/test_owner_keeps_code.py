"""Chris 12/04 10:22: "password check: if i ask her to keep a code she should be allowed to keep it".

Scope (said to him the same morning, on #257): his OWN explicit ask, i.e. the remember tool when he is the caller
(owner_person_id, not a voice only assumed to be him) and the fact is his own words this turn, his /aerys-tell, and
his /aerys-correct. Only Jev's said-code question is skipped. The shapes (card numbers, keys, tokens, credentials in
a link, random labelled secrets) still refuse, and anything mined or overheard (the extractor, the Kael line) still
goes through Jev."""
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


@pytest.fixture(autouse=True)
def _jev_says_code():
    sg.set_said_check(lambda t: 0.99 if "tulip" in t or "4417" in t else 0.0)
    token = CURRENT_TURN_TEXT.set("")
    yield
    CURRENT_TURN_TEXT.reset(token)
    sg.set_said_check(None)


def cfg(user_id=OWNER, **extra):
    return {"configurable": {"identity": {"user_id": user_id, "display_name": "Chris", "privacy_context": "private",
                                           "platform": "discord", "channel_id": "1", **extra}}}


def tool_with(records, owner=OWNER):
    return build_remember_tool(lambda r: records.append(r) or "insert", key_labeler=lambda f: "home.side_door",
                               owner_person_id=owner)


# --- the guard itself ------------------------------------------------------------------------------------

def test_owner_asked_skips_only_jevs_question():
    assert memory_secret_kind(FACT) == sg.SAID_KIND
    assert memory_secret_kind(FACT, owner_asked=True) is None
    assert memory_secret_kind(CARD, owner_asked=True) == "card number"
    assert memory_secret_kind(KEY, owner_asked=True) == "API key"
    assert memory_secret_kind("wifi password: Xk9mP2qR7vT4wZ8nL3bY", owner_asked=True) == "labelled secret"


def test_only_a_real_true_counts():
    assert memory_secret_kind(FACT, owner_asked="yes") == sg.SAID_KIND
    assert memory_secret_kind(FACT, owner_asked=1) == sg.SAID_KIND


# --- the remember tool ------------------------------------------------------------------------------------

def test_his_own_ask_keeps_the_code_and_the_writer_is_told():
    records = []
    CURRENT_TURN_TEXT.set(SAID)
    assert tool_with(records).invoke({"fact": FACT}, config=cfg()).startswith(KEPT_PREFIX)
    assert records[0]["owner_asked"] is True and records[0]["trust"] == "owner"


@pytest.mark.parametrize("why", ["someone else", "assumed voice", "not his words", "no turn", "no owner configured"])
def test_everyone_and_everything_else_is_still_refused(why):
    records = []
    owner, config = OWNER, cfg()
    CURRENT_TURN_TEXT.set(SAID)
    if why == "someone else":
        config = cfg(OTHER)
    elif why == "assumed voice":
        config = cfg(**{VOICE_OWNER_ASSUMED_KEY: True})
    elif why == "not his words":
        CURRENT_TURN_TEXT.set("what do you know about the side door?")
    elif why == "no turn":
        CURRENT_TURN_TEXT.set("")
    elif why == "no owner configured":
        owner = None
    assert tool_with(records, owner).invoke({"fact": FACT}, config=config) == SECRET_REFUSAL
    assert records == []


@pytest.mark.parametrize("fact", [CARD, KEY])
def test_his_own_ask_never_keeps_a_card_or_a_key(fact):
    records = []
    CURRENT_TURN_TEXT.set("remember " + fact)
    assert tool_with(records).invoke({"fact": fact}, config=cfg()) == SECRET_REFUSAL
    assert records == []


def test_a_their_words_veto_ends_the_exemption():
    """trust_for says his words, but the Jev their-words check vetoes (same words, meaning changed): the record
    goes out as assistant trust WITHOUT owner_asked, so the writer's own check refuses it."""
    from types import SimpleNamespace
    records = []
    veto = lambda *a, **k: SimpleNamespace(veto=True, theirs=False)  # noqa: E731
    tool = build_remember_tool(lambda r: records.append(r) or "insert", key_labeler=lambda f: "home.side_door",
                               their_words=veto, owner_person_id=OWNER)
    CURRENT_TURN_TEXT.set(SAID)
    tool.invoke({"fact": FACT}, config=cfg())
    assert all(r["owner_asked"] is False for r in records)


def test_owner_asked_to_keep_reads_code_owned_facts_only():
    CURRENT_TURN_TEXT.set(SAID)
    ident = cfg()["configurable"]["identity"]
    assert owner_asked_to_keep(FACT, ident, OWNER) is True
    assert owner_asked_to_keep(FACT, dict(ident, user_id=OTHER), OWNER) is False
    assert owner_asked_to_keep("the side door code is tulip and the alarm is 4417", ident, OWNER) is False


# --- the writer funnel ------------------------------------------------------------------------------------

class _NoSql:
    def execute(self, *a, **k):
        raise _Reached


class _Reached(Exception):
    pass


def _triage(**kw):
    from aerys_v2.workers.extraction import triage_memory
    return triage_memory(_NoSql(), person_id=OWNER, key_label="home.side_door", value_text=FACT, content=FACT,
                         context=None, event_date=None, embedding="[0.1]", source_platform="discord",
                         privacy_level="private", created_at="2026-12-04T15:00:00+00:00", **kw)


def test_triage_keeps_it_only_when_the_tool_says_he_asked():
    assert _triage() == "skipped"                                  # the extractor's path: refused as before
    with pytest.raises(_Reached):
        _triage(owner_asked=True)                                  # past the guard, on to the dedup SQL
    assert _triage(owner_asked="true") == "skipped"


def test_triage_still_refuses_a_card_he_asked_for():
    from aerys_v2.workers.extraction import triage_memory
    assert triage_memory(_NoSql(), person_id=OWNER, key_label="money.card", value_text=CARD, content=CARD,
                         context=None, event_date=None, embedding="[0.1]", source_platform="discord",
                         privacy_level="private", created_at="2026-12-04T15:00:00+00:00",
                         owner_asked=True) == "skipped"


def test_the_house_writer_passes_the_flag_through(monkeypatch):
    """factory.remember_writer_for hands record['owner_asked'] to triage_memory (and nothing else sets it)."""
    import inspect
    from aerys_v2 import factory
    src = inspect.getsource(factory.remember_writer_for)
    assert 'owner_asked=record.get("owner_asked") is True' in src


# --- /aerys-tell and /aerys-correct -----------------------------------------------------------------------

def test_tell_keeps_his_code_and_refuses_everyone_elses():
    from test_discord_commands import FakeConn, PERSON
    from aerys_v2.transports.discord_commands import tell
    conn = FakeConn()
    assert tell(conn, PERSON, FACT, lambda t: [0.1], "private") == SECRET_REFUSAL and conn.calls == []
    reply = tell(conn, PERSON, FACT, lambda t: [0.1], "private", owner=True)
    assert reply != SECRET_REFUSAL and conn.writes()
    conn = FakeConn()
    assert tell(conn, PERSON, CARD, lambda t: [0.1], "private", owner=True) == SECRET_REFUSAL and conn.calls == []


def test_correct_lets_him_set_a_code_and_shows_him_his_old_one():
    from test_discord_commands import FakeConn, PERSON, CREATED
    from aerys_v2.transports.discord_commands import correct
    old = ("mem-1", "the side door code is tulip", "home.side_door", None, "private", CREATED)
    conn = FakeConn([("ILIKE", [old])])
    assert correct(conn, PERSON, "side door", "the side door code is 4417", lambda t: [0.1]) == SECRET_REFUSAL
    conn = FakeConn([("ILIKE", [old])])
    reply = correct(conn, PERSON, "side door", "the side door code is 4417", lambda t: [0.1], owner=True)
    assert "4417" in reply and "tulip" in reply and conn.writes()


def test_the_slash_commands_decide_owner_from_owner_person_id_only():
    import inspect
    from aerys_v2.transports import discord_interactions as di
    src = inspect.getsource(di.attach_interactions)
    assert "owner=_is_owner(pid)" in src and 'str(person_id) == str(owner_person_id)' in src


# --- the card path -----------------------------------------------------------------------------------------

def test_the_card_precheck_follows_the_same_rule():
    assert refusal_for(FACT) == SECRET_REFUSAL
    assert refusal_for(FACT, owner_asked=True) is None
    assert refusal_for(CARD, owner_asked=True) == SECRET_REFUSAL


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


def test_an_unsure_voice_card_carries_his_code_and_his_tap_keeps_it():
    """The card asks "was this you?" (an unsure voice); his tap settles it, and then it is his own ask."""
    from test_hands_gate import UNTAGGED
    records, row, _ = _card_and_tap(UNTAGGED, FACT, SAID)
    assert row is not None and row.summary.startswith("Was this you?")
    assert records and records[0]["owner_asked"] is True


def test_a_code_she_read_on_a_page_never_reaches_his_card():
    from langchain_core.messages import ToolMessage
    from test_hands_gate import TEXT
    page = ToolMessage(content=FACT, name="read_web_page", tool_call_id="r")
    records, row, out = _card_and_tap(TEXT, FACT, "what does that page say?", [page])
    assert row is None and records == []
