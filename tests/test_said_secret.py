"""#257 (Chris 12/03 19:49): Jev's "is this a password or code?" for the words a memory would keep.

The patterns in secret_guard can't see "the code is tulip"; a Jev check installed per process can. Its
probability is the input and keeping is decided at SAID_YES (the TypeSafe rule). An outage is None and
the patterns alone decide, as before. Every writer goes through memory_secret_kind."""
import json
from types import SimpleNamespace

import pytest

from aerys_v2.services import secret_guard as sg
from aerys_v2.services.secret_guard import SECRET_REFUSAL, memory_secret_kind


@pytest.fixture(autouse=True)
def _clean():
    sg.set_said_check(None)
    yield
    sg.set_said_check(None)


def says(p, seen=None):
    def check(text):
        if seen is not None:
            seen.append(text)
        return p
    return check


def test_off_by_default_the_patterns_alone_decide():
    assert memory_secret_kind("the code is tulip") is None


def test_jev_yes_at_or_above_the_line_is_a_password_or_code():
    sg.set_said_check(says(0.7))
    assert memory_secret_kind("the code is tulip") == sg.SAID_KIND
    sg.set_said_check(says(0.69))
    assert memory_secret_kind("the code is tulip") is None


def test_an_outage_fails_closed():
    """Chris 12/04 10:50 ("shouldnt we fail close here?"): an installed check that can't answer keeps nothing.
    (Before: an outage let the patterns alone decide, so a plain-words code was kept.)"""
    sg.set_said_check(says(None))
    assert memory_secret_kind("the code is tulip") == sg.UNCHECKED_KIND
    assert memory_secret_kind("likes tea") == sg.UNCHECKED_KIND
    assert sg.refusal_text(sg.UNCHECKED_KIND) == sg.CHECK_DOWN_REFUSAL != SECRET_REFUSAL


def test_switched_off_is_not_an_outage():
    sg.set_said_check(None)
    assert memory_secret_kind("the code is tulip") is None


def test_a_yes_in_one_window_still_names_it_when_another_window_is_down():
    sg.set_said_check(lambda t: 0.99 if "the code is tulip" in t else None)
    assert memory_secret_kind("likes flowers. " * 160 + "the code is tulip") == sg.SAID_KIND


def test_one_call_on_the_distinct_texts_and_none_when_the_shape_already_decided():
    seen = []
    sg.set_said_check(says(0.0, seen))
    memory_secret_kind("a", None, "a", "  ", "b", 7)
    assert seen == ["a | b"]
    seen.clear()
    assert memory_secret_kind("card 4111 1111 1111 1111") == "card number" and seen == []


def test_install_needs_the_switch_and_a_key():
    key = SimpleNamespace(get_secret_value=lambda: "k")
    assert sg.install_said_check(SimpleNamespace(memory_secret_jev=False, typesafe_api_key=key)) is False
    assert sg.install_said_check(SimpleNamespace(memory_secret_jev=True, typesafe_api_key=None)) is False
    assert sg._said_check is None


def test_the_jev_client_failure_is_none(monkeypatch):
    class Boom:
        def system_one(self, **kw):
            raise RuntimeError("down")
    assert sg.jev_said_check("k", client=Boom())("the code is tulip") is None


def test_the_jev_answer_is_read_as_a_probability():
    class Ok:
        def __init__(self, v): self.v = v
        def system_one(self, **kw):
            assert kw["questions"]["q"]["type"] == "noul" and kw["state"] == {"fact": "x"}
            return SimpleNamespace(answers={"q": SimpleNamespace(noul=self.v)})
    assert sg.jev_said_check("k", client=Ok(0.93))("x") == 0.93
    assert sg.jev_said_check("k", client=Ok(True))("x") is None
    assert sg.jev_said_check("k", client=Ok(1.5))("x") is None


# --- every writer -------------------------------------------------------------------------------------

def test_tell_refuses_a_said_password():
    from test_discord_commands import FakeConn, PERSON
    from aerys_v2.transports.discord_commands import tell
    sg.set_said_check(says(0.95))
    conn = FakeConn()
    assert tell(conn, PERSON, "the side door code is tulip", lambda t: [0.1], "private") == SECRET_REFUSAL
    assert conn.calls == []


def test_triage_skips_a_said_password():
    from aerys_v2.workers.extraction import triage_memory
    sg.set_said_check(says(0.95))
    class Conn:
        def __init__(self): self.calls = []
        def execute(self, *a, **k): self.calls.append(a); raise AssertionError("no SQL for a refused memory")
    conn = Conn()
    assert triage_memory(conn, person_id="p", key_label="home.door", value_text="tulip",
                         content="home.door: the side door code is tulip", context=None, event_date=None,
                         embedding="[0.1]", source_platform="discord", privacy_level="private",
                         created_at="2026-12-03T23:00:00+00:00") == "skipped"


def test_the_kael_line_skips_a_said_password():
    from test_a2a_memory import writer_with
    sg.set_said_check(says(0.95))
    log = []
    writer_with(log)("kael:checkin", "the storage unit opens with tulip", "got it, I will hold that for you")
    assert log == []


# --- Codex review of 9348a76 (NOT READY, four must-fixes) -------------------------------------------------

def test_every_word_kept_is_asked_about_not_only_the_first_2000():
    seen = []
    sg.set_said_check(lambda t: seen.append(t) or (0.99 if "the code is tulip" in t else 0.0))
    long = "likes flowers. " * 160 + "the code is tulip"
    assert memory_secret_kind(long) == sg.SAID_KIND
    assert len(seen) > 1 and all(len(w) <= sg.SAID_WINDOW for w in seen)


def test_correct_never_copies_or_repeats_a_said_secret_from_the_old_row():
    from test_discord_commands import FakeConn, PERSON, CREATED
    from aerys_v2.transports.discord_commands import correct
    sg.set_said_check(lambda t: 0.99 if "tulip" in t else 0.0)
    old = ("mem-1", "likes flowers", "basic.note", "the code is tulip", "private", CREATED)
    conn = FakeConn([("ILIKE", [old])])
    assert correct(conn, PERSON, "flowers", "Likes roses", lambda t: [0.1]) == SECRET_REFUSAL
    assert conn.writes() == []
    old = ("mem-1", "the code is tulip", "basic.note", "chat", "private", CREATED)
    conn = FakeConn([("ILIKE", [old])])
    reply = correct(conn, PERSON, "code", "Likes roses", lambda t: [0.1])
    (action, details), = conn.audit_entries()
    assert "tulip" not in reply and "tulip" not in json.dumps(details)


def test_ordinary_threads_never_reach_jev_and_kael_words_are_asked_in_the_writer():
    from test_a2a_memory import writer_with
    seen = []
    sg.set_said_check(lambda t: seen.append(t) or 0.0)
    log = []
    w = writer_with(log)
    w("http:default", "ordinary user turn", "ordinary assistant response here")
    assert seen == [] and log == []
    w("kael:checkin", "the demo went well today", "glad to hear it went that well")
    assert len(seen) == 1 and "the demo went well today" in seen[0] and log


def test_the_sdk_never_logs_the_words(caplog):
    import logging
    sg._quiet_sdk_bodies()
    try:
        from typesafe_sdk._core.logging import LOGGER_NAME
    except Exception:
        LOGGER_NAME = "typesafe_sdk"
    sdk = logging.getLogger(LOGGER_NAME)
    old = sdk.level
    sdk.setLevel(logging.DEBUG)
    try:
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            sdk.debug("%(method)s %(url)s body=%(body)r", {"method": "POST", "url": "u", "body": b'{"state":{"fact":"the code is tulip"}}'})
            sdk.info("POST u retry 1")
        assert "tulip" not in caplog.text and "retry" in caplog.text
    finally:
        sdk.setLevel(old)


# --- fail closed, every writer (Chris 12/04 10:50) ------------------------------------------------------------

def test_remember_says_the_check_is_down_and_writes_nothing():
    from aerys_v2.tools.remember import CURRENT_TURN_TEXT, build_remember_tool
    sg.set_said_check(says(None))
    records = []
    tool = build_remember_tool(lambda r: records.append(r) or "insert", key_labeler=lambda f: "basic.tea")
    CURRENT_TURN_TEXT.set("remember I like tea")
    cfg = {"configurable": {"identity": {"user_id": "6e6bcbed-03ef-4d17-95d2-89c467414335",
                                          "privacy_context": "private", "platform": "discord"}}}
    assert tool.invoke({"fact": "I like tea"}, config=cfg) == sg.CHECK_DOWN_REFUSAL
    assert records == []


def test_the_owners_ask_does_not_lift_an_outage():
    from aerys_v2.tools.remember import CURRENT_TURN_TEXT, build_remember_tool
    sg.set_said_check(says(None))
    sg.set_keep_ask_check(lambda *a: 0.99)
    try:
        owner = "6e6bcbed-03ef-4d17-95d2-89c467414335"
        records = []
        tool = build_remember_tool(lambda r: records.append(r) or "insert", key_labeler=lambda f: "home.door",
                                   owner_person_id=owner)
        CURRENT_TURN_TEXT.set("remember the side door code is tulip")
        cfg = {"configurable": {"identity": {"user_id": owner, "display_name": "Chris",
                                              "privacy_context": "private", "platform": "discord"}}}
        assert tool.invoke({"fact": "the side door code is tulip"}, config=cfg) == sg.CHECK_DOWN_REFUSAL
        assert records == []
    finally:
        sg.set_keep_ask_check(None)


def test_a_writer_held_reply_is_the_check_down_refusal():
    from aerys_v2.tools.remember import CURRENT_TURN_TEXT, build_remember_tool
    tool = build_remember_tool(lambda r: "held", key_labeler=lambda f: "basic.tea")
    CURRENT_TURN_TEXT.set("remember I like tea")
    cfg = {"configurable": {"identity": {"user_id": "6e6bcbed-03ef-4d17-95d2-89c467414335",
                                          "privacy_context": "private", "platform": "discord"}}}
    assert tool.invoke({"fact": "I like tea"}, config=cfg) == sg.CHECK_DOWN_REFUSAL


def test_triage_holds_instead_of_skipping():
    from aerys_v2.workers.extraction import triage_memory
    sg.set_said_check(says(None))
    class Conn:
        def execute(self, *a, **k): raise AssertionError("no SQL while the check is down")
    assert triage_memory(Conn(), person_id="p", key_label="basic.tea", value_text="likes tea",
                         content="basic.tea: likes tea", context=None, event_date=None, embedding="[0.1]",
                         source_platform="discord", privacy_level="private",
                         created_at="2026-12-04T15:00:00+00:00") == "held"


def test_the_live_extractor_holds_the_conversation_for_its_next_run():
    """An outage must not lose the memory: the watermark stays below the conversation, as for a parse failure."""
    from test_extraction import CHRIS, OBS, FakeConn, FakeLlm, fake_embedder, lease_conn, row
    from aerys_v2.workers.extraction import run_live_extraction
    sg.set_said_check(says(None))
    raw = "2026-07-03 12:00:00.000001+00"
    prod = FakeConn([("FROM n8n_chat_histories", [row(CHRIS, "I live in Exampleville", raw=raw)])])
    staging = lease_conn(holder="brain")
    prod_write = FakeConn([("FROM memories", [])])
    summary = run_live_extraction(prod, staging, prod_write, FakeLlm([OBS]), fake_embedder)
    assert summary["held_total"] == 1 and summary["inserted_total"] == 0
    assert not any(s.lstrip().upper().startswith("INSERT") for s, _ in prod_write.calls)
    saves = [p for s, p in staging.calls if "v2_extraction_watermark" in s and "INSERT" in s]
    assert saves and all(p.get("raw") != raw for p in saves)


def test_tell_and_correct_say_the_check_is_down():
    from test_discord_commands import FakeConn, PERSON, CREATED
    from aerys_v2.transports.discord_commands import correct, tell
    sg.set_said_check(says(None))
    conn = FakeConn()
    assert tell(conn, PERSON, "I like tea", lambda t: [0.1], "private") == sg.CHECK_DOWN_REFUSAL
    assert conn.calls == []
    assert correct(conn, PERSON, "tea", "I like green tea", lambda t: [0.1]) == sg.CHECK_DOWN_REFUSAL
    assert conn.calls == []


def test_the_kael_line_drops_the_exchange_while_the_check_is_down():
    from test_a2a_memory import writer_with
    sg.set_said_check(says(None))
    log = []
    writer_with(log)("kael:checkin", "the demo went well today", "glad to hear it went that well")
    assert log == []


# --- Codex review of bfcbc24 -----------------------------------------------------------------------------------

def test_the_watermark_never_jumps_past_a_held_turn_by_a_portable_observation_time():
    """Codex blocker 1: a held turn inserted 11:00, a portable turn observed 08:00 but inserted 12:00. Comparing
    created_at (observation) while saving created_at_raw (insert) put the mark at 12:00, past the held turn."""
    from datetime import datetime, timezone
    from aerys_v2.workers.extraction import _safe_watermark
    held = {"id": "a", "created_at": datetime(2026, 12, 4, 11, tzinfo=timezone.utc),
            "created_at_raw": "2026-12-04 11:00:00.000001+00"}
    portable = {"id": "b", "created_at": datetime(2026, 12, 4, 8, tzinfo=timezone.utc),
                "created_at_raw": "2026-12-04 12:00:00.000001+00"}
    assert _safe_watermark([held, portable], {"a"}, "2026-12-04 10:00:00+00") == "2026-12-04 10:00:00+00"
    assert _safe_watermark([held, portable], set(), "x") == "2026-12-04 12:00:00.000001+00"   # newest INSERT


def test_shadow_staging_holds_while_the_check_is_down():
    """Codex blocker 2: shadow extraction staged words with no said-code check, and moved the shared watermark."""
    from test_extraction import CHRIS, OBS, FakeConn, FakeLlm, fake_embedder, row
    from aerys_v2.workers.extraction import run_extraction
    sg.set_said_check(says(None))
    existing = "2026-07-03 11:00:00+00"
    prod = FakeConn([("FROM n8n_chat_histories", [row(CHRIS, "I live in Exampleville", id="a",
                                                         raw="2026-07-03 12:00:00.000001+00")])])
    staging = FakeConn([("last_processed_at", [(existing,)])])
    summary = run_extraction(prod, staging, FakeLlm([OBS]), fake_embedder)
    assert not any("v2_memories_staging" in s for s, _ in staging.calls)
    saves = [p for s, p in staging.calls if "v2_extraction_watermark" in s and "INSERT" in s]
    assert saves and saves[0]["raw"] == existing
    assert summary["sources"]["prod_chat"]["held"] == 1


def test_shadow_staging_drops_a_said_code():
    from test_extraction import CHRIS, FakeConn, FakeLlm, fake_embedder, row
    from aerys_v2.workers.extraction import run_extraction
    sg.set_said_check(lambda t: 0.99 if "tulip" in t else 0.0)
    obs = json.dumps([{"key_label": "home.side_door", "value_text": "side door code is tulip", "context": None,
                       "event_date": None, "privacy_level": "private", "asserted_by": "self", "confidence": 0.9,
                       "source_text": "the side door code is tulip"}])
    prod = FakeConn([("FROM n8n_chat_histories", [row(CHRIS, "the side door code is tulip")])])
    staging = FakeConn([("last_processed_at", [("2026-07-03 11:00:00+00",)])])
    summary = run_extraction(prod, staging, FakeLlm([obs]), fake_embedder)
    assert not any("v2_memories_staging" in s for s, _ in staging.calls)
    assert summary["sources"]["prod_chat"]["skipped"] == 1


@pytest.mark.parametrize("runner", ["live", "shadow"])
@pytest.mark.parametrize("where", ["key_label", "value_text", "context", "source_text", "event_date", "nowhere"])
def test_both_extractors_ask_about_every_word_they_would_keep(runner, where):
    """12/24: the two check at different places (live inside triage_memory, shadow before it stages); neither may let a
    code through in a field the other looks at. 12/28 (Chris): the quote is evidence, never stored, so a code in it
    alone doesn't cost the fact beside it."""
    kept_whole = where in ("nowhere", "source_text")
    from test_extraction import CHRIS, FakeConn, FakeLlm, fake_embedder, lease_conn, row
    from aerys_v2.workers.extraction import run_extraction, run_live_extraction
    sg.set_said_check(lambda t: 0.99 if "tulip" in t else 0.0)
    fact = {"key_label": "home.side_door", "value_text": "Has a side door", "context": "about the house",
            "source_text": "the side door sticks", "event_date": None, "privacy_level": "private"}
    fact.update({"key_label": {"key_label": "home.tulip"}, "source_text": {"source_text": "its code is tulip"},
                 "nowhere": {}}.get(where, {where: "tulip"}))
    prod = FakeConn([("FROM n8n_chat_histories", [row(CHRIS, "the side door sticks and its code is tulip")])])
    model, write, sent = FakeLlm([json.dumps([fact])]), FakeConn([("FROM memories", [])]), []

    def embedder(words):
        sent.append(words)
        return fake_embedder(words)
    if runner == "live":
        summary, kept = run_live_extraction(prod, lease_conn(holder="brain"), write, model, embedder), write
    else:
        kept = FakeConn([("last_processed_at", [("2026-07-03 11:00:00+00",)])])
        summary = run_extraction(prod, kept, model, embedder)
    # and a refused fact never went to the embedding service, which is outside the house
    assert any(w.startswith(f"{fact['key_label']}: ") for w in sent) == kept_whole, sent
    rows = [sql for sql, _ in kept.calls if "INSERT" in sql and "memories" in sql]
    assert bool(rows) == kept_whole, summary
    assert summary["sources"]["prod_chat"]["skipped"] == (not kept_whole)


def test_his_own_tell_is_his_ask_so_an_outage_of_the_code_check_does_not_refuse_it():
    """Deliberate (Codex raised it, Kael kept it): /aerys-tell from the owner IS his explicit ask (code-owned:
    owner_person_id + the command he typed), and his ruling lets his ask keep a code, so the said-code verdict
    cannot refuse it and its outage changes nothing. Shapes (cards, keys, tokens) still refuse him; anyone else's
    /aerys-tell during an outage is refused (test_tell_and_correct_say_the_check_is_down)."""
    from test_discord_commands import FakeConn, PERSON
    from aerys_v2.transports.discord_commands import tell
    sg.set_said_check(says(None))
    conn = FakeConn()
    assert tell(conn, PERSON, "the side door code is tulip", lambda t: [0.1], "private", owner=True) not in (
        SECRET_REFUSAL, sg.CHECK_DOWN_REFUSAL)
    assert conn.writes()
    conn = FakeConn()
    assert tell(conn, PERSON, "card 4111 1111 1111 1111", lambda t: [0.1], "private", owner=True) == SECRET_REFUSAL


def test_the_batch_cut_never_splits_an_insert_time_tie_between_portable_rows():
    """Codex review of 4eafe5c: inserted [11:00, 12:00, 12:00], observed [00:00, 01:00, 02:00], limit 2. Trimming on
    observation time kept the first 12:00 row, the mark saved 12:00, and the second 12:00 row was gone for good."""
    from datetime import datetime, timezone
    from aerys_v2.workers.extraction import _safe_watermark, _trim_tie_boundary
    rows = [{"id": str(i), "created_at": datetime(2026, 12, 4, i, tzinfo=timezone.utc),
             "created_at_raw": raw} for i, raw in enumerate(["2026-12-04 11:00:00+00", "2026-12-04 12:00:00+00",
                                                             "2026-12-04 12:00:00+00"])]
    kept = _trim_tie_boundary(rows, 2)
    assert [r["id"] for r in kept] == ["0"]
    assert _safe_watermark(kept, set(), "x") == "2026-12-04 11:00:00+00"
