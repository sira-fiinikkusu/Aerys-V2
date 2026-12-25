"""#324, 12/25: when the "did he state it?" check gives no answer, that costs an hour, not the fact. The conversation
is held behind the watermark, as it is when the password check is down. Made-up people (the repo is public)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from aerys_v2.workers.extraction import jev_stated_check, run_extraction, run_live_extraction
from test_extraction import CHRIS, FakeConn, FakeLlm, lease_conn, row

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
