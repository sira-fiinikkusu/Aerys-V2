"""#324, 12/25: when the "did he state it?" check gives no answer, that costs an hour, not the fact. The conversation
is held behind the watermark, as it is when the password check is down. Made-up people (the repo is public)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from aerys_v2.workers import extraction as ex
from aerys_v2.workers.extraction import jev_stated_check, run_extraction, run_live_extraction
from test_extraction import CHRIS, FakeConn, FakeCursor, FakeLlm, lease_conn, row

VISIT = "My sister Jenna is visiting on Friday, can you remind me to clean?"
FACTS = [{"key_label": "event.visit", "value_text": "His sister Jenna is visiting on Friday", "context": "", "event_date": "",
          "source_text": "My sister Jenna is visiting on Friday", "privacy_level": "private", "replaces": ""},
         {"key_label": "vehicle.truck", "value_text": "Drives a Ram", "context": "", "event_date": "",
          "source_text": "I drive a Ram", "privacy_level": "private", "replaces": ""}]
AFTER = "2026-12-20 11:00:00+00"
RAW = "2026-12-20 12:00:00.000001+00"


# ---- item 29: the "did he state it?" check ---------------------------------------------------------------------------

class Jev:
    """The TypeSafe client: each entry is the answer to one request, a number for every fact or an exception."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def system_one(self, *, state, questions, model):
        self.asked.append(sorted(questions))
        got = self.answers.pop(0) if self.answers else TimeoutError("slow")
        if isinstance(got, Exception):
            raise got
        got = got if isinstance(got, dict) else dict.fromkeys(questions, got)
        return SimpleNamespace(answers={q: SimpleNamespace(noul=got[q]) for q in questions if q in got})


def one_pass(stated, *, live=True):
    rows = [row(CHRIS, VISIT, id="1", raw=RAW, platform="discord_dm"),
            row(CHRIS, "I drive a Ram", id="2", raw=RAW, platform="discord_dm")]
    routes = [("FROM v2_turns", rows), ("last_processed_at", [(AFTER,)])]
    llm, write = FakeLlm([json.dumps(FACTS)]), FakeConn([("RETURNING id", [("n1",)]), ("FROM memories", [])])
    if live:
        staging = lease_conn(holder="brain", routes=routes)
        summary = run_live_extraction(FakeConn(), staging, write, llm, lambda t: [0.5], stated=stated)
        written = [p["key_label"] for s, p in write.calls if s.lstrip().startswith("INSERT INTO memories")]
    else:
        staging = FakeConn(routes)
        summary = run_extraction(FakeConn(), staging, llm, lambda t: [0.5], stated=stated)
        written = [p["key_label"] for s, p in staging.calls if "INSERT INTO v2_memories_staging" in s]
    return summary, summary["sources"]["v2_turns"], written


@pytest.mark.parametrize("live", [True, False])
def test_no_answer_holds_the_conversation_and_the_next_pass_keeps_it(live):
    summary, stats, written = one_pass(jev_stated_check("k", client=Jev()), live=live)
    assert stats["watermark"] == AFTER and stats["held"] == 1 and stats["stated_unavailable"] == 1
    assert written == []                                       # none of it yet, so a second reading doubles nothing
    if live:
        assert summary["held_total"] == 1 and stats["skipped"] == 0
    summary, stats, written = one_pass(jev_stated_check("k", client=Jev(0.95)), live=live)
    assert stats["watermark"] == RAW and stats["held"] == 0 and sorted(written) == ["event.visit", "vehicle.truck"]
    # a "no" is an answer, and with the check switched off nothing waits for it: neither holds, neither keeps the visit
    for answered in (jev_stated_check("k", client=Jev(0.1)), None):
        summary, stats, written = one_pass(answered, live=live)
        assert stats["watermark"] == RAW and stats["held"] == 0 and written == ["vehicle.truck"]


def test_one_quick_second_try_for_what_got_no_answer():
    client = Jev(TimeoutError("slow"), 0.9)
    assert jev_stated_check("k", client=client)("m", ["a", "b"]) == [0.9, 0.9] and len(client.asked) == 2
    client = Jev({"f0": 0.9}, {"f1": 0.2})
    assert jev_stated_check("k", client=client)("m", ["a", "b"]) == [0.9, 0.2] and client.asked == [["f0", "f1"], ["f1"]]
    client = Jev(*[TimeoutError("slow")] * 5)
    assert jev_stated_check("k", client=client)("m", ["a"]) == [None] and len(client.asked) == 2
    client = Jev(0.9)
    assert jev_stated_check("k", client=client)("m", ["a"]) == [0.9] and len(client.asked) == 1


def test_a_check_that_stays_down_reaches_the_same_alarm(monkeypatch):
    from aerys_v2.workers import __main__ as wm

    sent = []
    monkeypatch.setattr(wm, "_stall_alarm", sent.append)
    monkeypatch.setattr(wm, "_reject_streak", 0)
    summary = {"sources": {"v2_turns": {"observations": 3, "unquoted": 0, "rejected": {}, "stated_unavailable": 2}}}
    for _ in range(wm.REJECT_PASSES):
        wm._check_rejections(summary)
    assert len(sent) == 1 and '"rejected": 2' in sent[0]
    wm._check_rejections({"sources": {"v2_turns": {"observations": 3, "stated_refused": 3}}})      # a "no" is no outage
    assert wm._reject_streak == 0


def test_a_message_the_service_can_never_read_is_not_kept_and_holds_nothing(monkeypatch):
    from aerys_v2.workers import __main__ as wm

    class TooLong(Exception):
        status = 400

    class Down(Exception):
        status = 529

    client = Jev(TooLong())
    summary, stats, written = one_pass(jev_stated_check("k", client=client))
    assert stats["watermark"] == RAW and stats["held"] == 0 and written == ["vehicle.truck"] and len(client.asked) == 1
    assert stats["stated_unreadable"] == 1 and "stated_refused" not in stats
    assert wm._rejection_counts(summary)[1] == 1                    # if it says so to everything, the alarm hears it
    summary, stats, written = one_pass(jev_stated_check("k", client=Jev(Down(), Down())))
    assert stats["watermark"] == AFTER and stats["held"] == 1


# ---- what a held conversation makes wait -------------------------------------------------------------------------------

OTHER = "99999999-8888-7777-6666-555555555555"


class Days:
    """v2_turns and the memories table over several hourly passes: rows come back until the mark is past them."""

    def __init__(self, *rows):
        self.rows, self.mark, self.memories = list(rows), AFTER, []

    def read(self, sql, params=None):
        if "FROM v2_writer_lease" in sql:
            return [("brain",)]
        if "pg_try_advisory_xact_lock" in sql:
            return [(True,)]
        if "INTO v2_extraction_watermark" in sql and params["source"] == "v2_turns":
            self.mark = params["raw"]
        if "SELECT last_processed_at" in sql:
            return [(self.mark,)] if params["source"] == "v2_turns" else []
        if "FROM v2_turns t" in sql:
            return [r for r in self.rows if r[6] > params["after"]]
        return []

    def write(self, sql, params=None):
        if sql.lstrip().startswith("INSERT INTO memories"):
            self.memories.append(params["content"])
            return [(str(len(self.memories)),)]
        return []

    def run(self, llm, stated=None):
        def conn(answer):
            return SimpleNamespace(execute=lambda sql, params=None: FakeCursor(answer(sql, params)))
        return run_live_extraction(FakeConn(), conn(self.read), conn(self.write), llm, lambda t: [0.5],
                                   stated=stated)["sources"]["v2_turns"]


def at(minute, person, text, id):
    return row(person, text, id=id, raw=f"2026-12-20 12:{minute:02d}:00.000001+00", platform="discord_dm")


def reworded(hour):
    """The model words the same event anew every pass."""
    said = ["Went kayaking with Priya at the lake", "Kayaked at the lake with Priya", "Was out on the lake with Priya in a kayak"][hour]
    fact = {"key_label": "event.kayaking", "value_text": said, "source_text": "I went kayaking with Priya at the lake"}

    def llm(system, user, **_):
        found = [f for f in [*FACTS, fact, EARLY] if f["source_text"] in user]
        return ex.LlmReply(json.dumps(found), False)
    return llm


EARLY = {"key_label": "event.move", "value_text": "Moved to Riverton", "source_text": "I moved to Riverton"}


@pytest.mark.parametrize("which", ["stated", "password", "truncated"])
def test_nothing_beyond_a_held_conversation_is_written_until_the_mark_can_pass_it(which, monkeypatch):
    from aerys_v2.services import secret_guard as sg

    down = {"now": True}
    if which == "password":
        monkeypatch.setattr(sg, "_said_check", lambda text: None if "Jenna" in text and down["now"] else 0.0)
    stated = (lambda m, f: [None if which == "stated" and down["now"] else 0.95] * len(f))
    days = Days(at(0, OTHER, "I moved to Riverton", "0"), at(1, CHRIS, VISIT, "1"), at(2, CHRIS, "I drive a Ram", "2"),
                at(3, OTHER + "0", "I went kayaking with Priya at the lake", "3"))

    def model(hour):
        words = reworded(hour)
        return lambda system, user, **k: (ex.LlmReply("[{", True) if which == "truncated" and down["now"] and "Jenna" in user
                                          else words(system, user))
    for hour in range(2):
        stats = days.run(model(hour), stated)
        # written: what lies wholly before the held conversation, once; the mark stands exactly behind it
        assert days.memories == ["event.move: Moved to Riverton"] and days.mark == days.rows[0][6]
    assert stats["held"] == (which != "truncated") and stats["groups_waiting"] == 1
    down["now"] = False
    stats = days.run(model(2), stated)
    assert days.mark == days.rows[3][6] and stats["held"] == 0
    assert sorted(m.split(":")[0] for m in days.memories) == ["event.kayaking", "event.move", "event.visit", "vehicle.truck"]


def test_a_conversation_that_reaches_around_the_held_one_waits_with_its_first_line():
    """OTHER spoke before and after it: his first line can't be passed, so what lies between THAT and the held one isn't
    written either, though it is wholly before the held one."""
    days = Days(at(0, OTHER + "0", "I moved to Riverton", "0"), at(1, OTHER, "I drive a Ram", "1"),
                at(2, OTHER + "1", "I went kayaking with Priya at the lake", "2"), at(3, CHRIS, VISIT, "3"),
                at(4, OTHER, "that was that", "4"))
    stats = days.run(reworded(0), lambda m, f: [None] * len(f))
    assert days.memories == ["event.move: Moved to Riverton"] and days.mark == days.rows[0][6] and stats["groups_waiting"] == 2


def test_the_password_question_is_asked_once_and_a_code_is_still_refused(monkeypatch):
    from aerys_v2.services import secret_guard as sg

    asked = []
    monkeypatch.setattr(sg, "_said_check", lambda text: asked.append(text) or (0.99 if "Riverton" in text else 0.0))
    days = Days(at(0, OTHER, "I moved to Riverton", "0"), at(3, CHRIS, "I went kayaking with Priya at the lake", "3"))
    stats = days.run(reworded(0))
    assert days.memories == ["event.kayaking: Went kayaking with Priya at the lake"] and stats["skipped"] == 1 and len(asked) == 2


def test_a_hold_that_stays_is_heard_whatever_else_was_written(monkeypatch):
    from aerys_v2.workers import __main__ as wm

    sent = []
    monkeypatch.setattr(wm, "_stall_alarm", sent.append)
    monkeypatch.setattr(wm, "_zero_insert_streak", 0)
    monkeypatch.setattr(wm, "_last_watermarks", {})

    def hour(mark, held=1, inserted=1):
        wm._check_stalled({"inserted_total": inserted, "sources": {"v2_turns": {"rows": 4, "held": held, "watermark": mark}}})
    for mark in "abcdef":
        hour(mark)                       # held, but moving: each outage was over by the next pass
    assert sent == []
    for _ in range(wm.STALL_PASSES):
        hour("f")
    assert len(sent) == 1 and '"held": {"v2_turns": 1}' in sent[0]
    hour("g", held=0)
    assert wm._zero_insert_streak == 0
