"""What the read-through of 12/24 found in her memory, one test per finding."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from aerys_v2.services import household, memory, recall_search as rs
from aerys_v2.tools import log_gap
from aerys_v2.workers import extraction as ex
from aerys_v2.workers.extraction import LlmReply

NOW = datetime(2026, 12, 24, 17, 0, tzinfo=timezone.utc)
CHRIS, SAM = "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"


def shown(content, key=None, at=NOW):
    return memory.format_memory_context([{"content": content, "key_label": key, "created_at": at, "source_platform": None}], now=NOW)


@pytest.mark.parametrize("fact", ["My mom's flight lands at 8:30 on Saturday", "The recipe is at https://example.com/pie",
                                  "Garage: the left door sticks"])
def test_a_fact_kept_on_purpose_is_recalled_whole(fact):
    assert fact in shown(fact, "remember.3b07")
    assert fact in household.shelf_text(fact, "remember.3b07")
    assert rs._fact({"content": fact, "key_label": "remember.3b07"}) == fact


def test_an_extracted_fact_still_loses_only_its_own_key():
    assert shown("event.flight: Mom lands at 8:30", "event.flight").startswith("* Mom lands at 8:30 (")
    assert ex._value_text_from_content("event.flight: Mom lands at 8:30 -- on the phone (Dec 26)", "event.flight") == "Mom lands at 8:30"
    assert ex._value_text_from_content("Garage: the left door sticks", "remember.1") == "Garage: the left door sticks"


def test_two_kept_facts_with_the_same_opening_are_both_shown():
    rows = [{"content": c, "key_label": k, "created_at": NOW, "source_platform": None}
            for c, k in (("Garage: the left door sticks", "remember.1"), ("Garage: the light is out", "remember.2"))]
    out = memory.format_memory_context(rows, now=NOW)
    assert "door sticks" in out and "light is out" in out


def test_the_day_shown_is_the_houses_day():
    said = datetime(2026, 12, 24, 1, 0, tzinfo=timezone.utc)          # 8 PM on the 23rd at home
    assert "(2026-12-23," in shown("x", "basic.x", said) and memory.house_day(said) == "2026-12-23"


FACTS = ["Is allergic to peanuts", "Can't stand cilantro", "Will's birthday is March 3", "Does not eat dairy", "Can play the guitar",
         "Will be in Tampa on Jan 5", "Would rather have tea than coffee", "Will is my brother and he lives with us",
         "When I was a kid we lived in Ohio", "When talking about the marina", "Is the owner of two boats"]


@pytest.mark.parametrize("text", FACTS)
def test_a_fact_is_not_a_question(text):
    assert not ex.asks(text)
    kept = ex.parse_observations('[{"key_label":"user.x","value_text":"%s","source_text":"%s","context":"When talking about the marina"}]' % (text, text))
    assert len(kept) == 1


@pytest.mark.parametrize("text", ["What is my wife's name?", "Do you know my birthday", "what does he drive", "Is he coming tomorrow",
                                  "Can you turn on the light", "what's her favorite drink", "where is the key"])
def test_a_question_is_still_a_question(text):
    assert ex.asks(text) and ex.question_shaped(text)


@pytest.mark.parametrize("text", ["Can't stand cilantro", "Will's birthday is March 3", "Will is my brother", "Would rather have tea"])
def test_his_own_line_that_states_is_a_source(text):
    assert not ex.question_shaped(text)


@pytest.mark.parametrize("text", ["Can't you do it", "Isn't he coming", "Will he be there", "Can Rowan drive", "Is tea hot", "Don't the lights work"])
def test_his_own_question_is_never_a_source(text):
    assert ex.question_shaped(text)


def test_news_behind_do_you_remember_is_kept_as_an_asking_line():
    assert not ex.test_shaped("Do you remember my friend Sam? He just got engaged to Robin")
    assert not ex.test_shaped("What do you know about me? By the way I start my new job Monday")
    for probe in ("Do you remember what my truck is?", "do you know my birthday? just say yes or no",
                  "Do you remember my friend Sam? What is his name?", "memory test. My favorite color is blue, say it back"):
        assert ex.test_shaped(probe), probe


def m(text, *, platform="voice", thread="person:1", reply=None, at=NOW, **kw):
    return {"id": "1", "person_id": CHRIS, "content": text, "source_platform": platform, "source_thread": thread, "created_at": at,
            "speaker_name": "Chris", "privacy_level": "private", "reply": reply, **kw}


@pytest.mark.parametrize("platform,thread", [("kael", "kael:line"), ("http", "KAEL:desk")])
def test_kaels_words_are_never_his(platform, thread):
    group = {"messages": [m("He likes the blue version of the memory page.", platform=platform, thread=thread, reply="Aerys will tell him.")]}
    assert ex.model_messages(group) == []
    turns = ex.transcript_turns(group)
    assert [t["role"] for t in turns] == ["kael", "aerys"] and "[Kael, not the speaker" in ex.build_transcript(turns)
    obs = [{"key_label": "preference.page", "value_text": "Prefers the blue version", "source_text": "He likes the blue version of the memory page."}]
    assert ex.quoted_observations(obs, group, {}, lambda text, facts: [1.0]) == []


def test_midnight_gets_its_own_date_line():
    late, early = datetime(2026, 12, 24, 4, 40, tzinfo=timezone.utc), datetime(2026, 12, 24, 5, 10, tzinfo=timezone.utc)
    out = ex.build_transcript([m("My surgery is tomorrow at 8", at=late), m("night", at=early)]).splitlines()
    assert out[0] == "Conversation date: Wednesday, Dec 23, 2026" and out[2] == "Conversation date: Thursday, Dec 24, 2026"


def test_someone_else_speaking_is_named():
    rows = [{**m("I love orchids"), "person_id": SAM, "speaker_name": "Sam"}, m("I love trucks")]
    groups = ex.group_by_person(rows, owner_person_id=CHRIS)
    texts = [ex.build_transcript(ex.transcript_turns(g)) for g in groups]
    assert texts[0].startswith("Speaker: Sam, not Chris.") and "Speaker:" not in texts[1]


def test_an_undated_fact_gets_no_made_up_date():
    assert ex._compose_content({"key_label": "event.band", "value_text": "Saw the band live"}) == ("event.band: Saw the band live", None)
    assert ex._compose_content({"key_label": "event.x", "value_text": "y", "event_date": ""})[1] is None


def test_a_cut_off_reply_with_nothing_in_it_is_no_answer():
    said = []

    def llm(system, prompt, **kw):
        said.append(kw)
        return LlmReply("[]", True)
    stats = {"format_retries": 0, "format_empty": 0}
    got, reply = ex._extract_messages(llm, [m("I bought a boat.")], stats)
    assert got is None and reply.truncated and len(said) == 2           # retried plain, then the batch is held
    assert ex._extract_messages(lambda s, p, **k: LlmReply("[]", False), [m("hm.")], stats)[0] == []


class GapConn:
    def __init__(self, row):
        self.row, self.params = row, None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params):
        self.params = params
        return SimpleNamespace(fetchone=lambda: self.row)


def test_her_gap_report_is_whole_and_says_when_a_fixed_one_came_back():
    conn = GapConn((7, 2, "built"))
    tool = log_gap.build_log_gap_tool(lambda: conn)
    long = "the kitchen speaker answers twice " * 12
    out = tool.func(summary=long, details="d" * 3000)
    assert "broken again" in out and len(conn.params["summary"]) <= 200
    assert " ".join(long.split()) in conn.params["diagnosis"] and "d" * 3000 in conn.params["diagnosis"]
    conn.row = (7, 3, "wont_fix")
    assert "nobody" in tool.func(summary="x", details="")


def test_the_mail_watcher_tells_kael_when_it_keeps_failing(monkeypatch):
    from aerys_v2.workers import __main__ as main
    told, state = [], {"ok": False}
    monkeypatch.setattr(main, "_mail_fails", 0)
    monkeypatch.setattr(main, "_email_watch_once", lambda s, n: {"ok": state["ok"], "error": "bad password"})
    for _ in range(25):
        main._email_watch_tick(None, None, told.append)
    assert len(told) == 1 and "20 checks" in told[0] and "bad password" in told[0]
    state["ok"] = True
    main._email_watch_tick(None, None, told.append)
    main._email_watch_tick(None, None, told.append)
    assert len(told) == 2 and "works again" in told[1]


def test_a_cut_line_can_be_read_whole():
    scope = rs.RecallScope(person_id=CHRIS, own=True, levels=("public", "private"))
    row = {"id": 42, "channel": "voice", "channel_id": "", "person_id": CHRIS, "display_name": "Chris", "input_text": "the list?",
           "emitted_reply": "Let me check", "then": "milk, " * 200, "said_at": NOW}
    short, whole = rs.format_history([row], "list", scope), rs.format_turn(row, scope)
    assert "(turn 42, cut here)" in short and "…" in short and whole.count("milk") == 200
