"""What waits for his tap (board #176, Stage 4). D10 (11/08): "Voice can start anything text can but
requires me to approve via discord button. Else read only jobs". D12 (11/09): the first message to
anyone new waits for his button, which shows exactly who and where; no match or several: she asks.
Fail closed: nothing is done without his Approve, and nothing he approved is done twice."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from aerys_v2.approvals import Approvals, MemoryApprovalStore
from aerys_v2.hands_gate import (
    HOME_JOB,
    MESSAGE,
    OTHER,
    OWNER_TEXT,
    OWNER_VOICE,
    VOICE_UNSURE,
    HandsGate,
    HandsWatcher,
    MemoryGatedActionStore,
    asker,
    hands_gate_for,
    home_job_middleware,
)
from aerys_v2.state import VOICE_OWNER_ASSUMED_KEY

import aerys_v2.hands_gate as hands_gate

OWNER_ASK = getattr(hands_gate, "OWNER_ASK", "owner_ask")

NOW = datetime(2026, 11, 9, 15, 0, tzinfo=timezone.utc)
OWNER = "6e6bcbed-0000-4000-8000-000000000001"
SAM = "00000000-0000-4000-8000-000000000002"
OWNER_THREAD = f"person:{OWNER}"

TEXT = {"user_id": OWNER, "display_name": "Chris", "platform": "discord", "channel_kind": "dm"}
STRONG = {"user_id": OWNER, "display_name": "Chris", "voice": True,
          "speaker": {"id": "chris", "confidence": 0.82, "demoted": False}}
UNTAGGED = {"user_id": OWNER, "display_name": "Chris", "voice": True, VOICE_OWNER_ASSUMED_KEY: True}
UNSURE = {"user_id": OWNER, "display_name": "Chris", "voice": True, VOICE_OWNER_ASSUMED_KEY: True,
          "speaker": {"id": "unknown", "confidence": 0.3, "demoted": False}}
GUEST_VOICE = {"user_id": "guest-voice", "display_name": "Guest", "voice": True,
               "speaker": {"id": "unknown", "confidence": 0.1, "demoted": True}}
KAEL_ASK = {"user_id": OWNER, "display_name": "Kael", "privacy_context": "private"}
LENS_ASK = {"user_id": OWNER, "display_name": "Chris", "privacy_context": "private", "surface": "lens"}
PANEL_ASK = {"user_id": OWNER, "display_name": "Chris", "privacy_context": "private", "device_id": "panel-1"}
STRANGER_ASK = {"user_id": "someone-else", "display_name": "Someone", "privacy_context": "private"}
KAEL_THREAD = "kael:escape-test"
SAM_TEXT = {"user_id": SAM, "display_name": "Sam", "platform": "discord", "channel_kind": "guild"}

START_WRITE = {"description": "Build the fridge planner page", "subagent_type": "home"}
START_READ = {"description": "Read the planner notes and summarize them", "subagent_type": "home-readonly"}

PEOPLE = {
    ("discord", "sam_42"): [{"person_id": SAM, "name": "Sam", "address": "100000000000000002", "handle": "sam_42"}],
    ("discord", "sam"): [{"person_id": SAM, "name": "Sam", "address": "100000000000000002", "handle": "sam_42"}],
    ("discord", "chris_h"): [{"person_id": OWNER, "name": "Chris", "address": "100000000000000001", "handle": "chris_h"}],
    ("email", "sam@example.net"): [{"person_id": SAM, "name": "Sam", "address": "sam@example.net",
                                    "handle": "sam@example.net"}],
    # the mail tests' own recipients (12/24: an Approve card is raised only for someone in the records)
    **{("email", address): [{"person_id": f"person-{address}", "name": address, "address": address, "handle": address}]
       for address in ("sam@example.com", "sam@example.test", "kit@example.test", "new@example.test")},
    ("discord", "chris"): [{"person_id": OWNER, "name": "Chris", "address": "1", "handle": "chris_h"},
                           {"person_id": "orphan-chris", "name": "Chris", "address": "2", "handle": "chris2"}],
}


class Box:
    """A gate over in-memory stores, with a clock and executors that record what they did."""

    def __init__(self, *, executors=None, read_only=("home-readonly",), people=None, lean=()):
        self.clock = {"now": NOW}
        self.approval_store = MemoryApprovalStore()
        self.pinged = []
        self.approvals = Approvals(self.approval_store, notify=lambda t, m: self.pinged.append((t, m)),
                                   clock=lambda: self.clock["now"], sleep=lambda s: None)
        self.store = MemoryGatedActionStore()
        self.done = []
        default = {HOME_JOB: lambda row: self.done.append(("job", row.args)) or (True, "task_id: t-1"),
                   MESSAGE: lambda row: self.done.append(("msg", row.args)) or (True, "sent")}
        lookup = people if people is not None else (lambda platform, to: PEOPLE.get((platform, to.lower()), []))
        self.gate = HandsGate(self.approvals, self.store, owner_person_id=OWNER, people=lookup,
                              executors=default if executors is None else executors,
                              read_only_agents=read_only, clock=lambda: self.clock["now"], lean_send_devices=lean)
        self.notes = []
        self.watcher = HandsWatcher(self.gate, note=lambda thread, text: self.notes.append((thread, text)))

    def tap(self, approve=True, approval_id=None):
        approval_id = approval_id or max(self.approval_store.rows)
        return self.approval_store.decide(approval_id, approve, 1, self.clock["now"])


# --- who is asking --------------------------------------------------------------------------


@pytest.mark.parametrize("identity,expected", [
    (TEXT, OWNER_TEXT),
    ({**TEXT, "platform": "telegram"}, OWNER_TEXT),
    (STRONG, OWNER_VOICE),
    (UNTAGGED, VOICE_UNSURE),
    (UNSURE, VOICE_UNSURE),
    ({**STRONG, "speaker": {"id": "chris", "confidence": 0.5, "demoted": False}, VOICE_OWNER_ASSUMED_KEY: True},
     VOICE_UNSURE),
    ({"user_id": OWNER, "voice": True, "speaker": {"id": "unknown", "confidence": 0.5}}, VOICE_UNSURE),
    ({"user_id": OWNER, "voice": True}, VOICE_UNSURE),          # the HA chat shim: no speaker verdict at all
    (GUEST_VOICE, OTHER),
    (KAEL_ASK, OWNER_ASK),                 # /ask carries his id: his own line, but not proof he typed it (D17 Q4)
    (LENS_ASK, OWNER_ASK),
    (PANEL_ASK, OWNER_ASK),
    (STRANGER_ASK, OTHER),
    (SAM_TEXT, OTHER),
    ({}, OTHER),
    (None, OTHER),
])
def test_who_is_asking(identity, expected):
    assert asker(identity, OWNER_THREAD, OWNER) == expected


def test_without_an_owner_nobody_is_him():
    assert asker(TEXT, OWNER_THREAD, None) == OTHER


# --- D10: what voice may start at home --------------------------------------------------------


def test_his_text_starts_any_job_without_a_button():
    b = Box()
    assert b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task", START_WRITE).go
    assert not b.approval_store.rows and not b.store.rows


def test_his_voice_on_a_strong_match_goes_the_way_his_typed_words_do():
    """12/24, his 12/14 answer (#324): "if her confidence in my identity is high then she doesnt need my tap period"."""
    b = Box(read_only=())
    state = {"async_tasks": {"t-rw": {"agent_name": "home"}}}
    assert b.gate.home_job(STRONG, OWNER_THREAD, "start_async_task", START_WRITE).go
    assert b.gate.home_job(STRONG, OWNER_THREAD, "update_async_task", {"task_id": "t-rw", "message": "make it blue"},
                           state).go
    assert not b.approval_store.rows and not b.store.rows
    # what she read from outside in the turn still keeps his tap, as for his typed words
    assert not b.gate.home_job(STRONG, OWNER_THREAD, "start_async_task", START_WRITE, tainted=("read_email",)).go
    assert len(b.approval_store.rows) == 1


@pytest.mark.parametrize("identity", [
    UNTAGGED, UNSURE,
    {**STRONG, VOICE_OWNER_ASSUMED_KEY: True},                                              # his by default only
    {**UNSURE, "speaker": {"id": "unknown", "confidence": 0.38, "leans_owner": True}},      # only leans his way
    {**UNSURE, "speaker": {"id": "unknown", "confidence": 0.2, "carried": True}},           # carried from his last turn
    {**STRONG, "speaker": {"id": "chris", "confidence": 0.5, "unsure": True}},
    {**STRONG, "speaker": {"id": "chris", "confidence": 0.5, "band": "unsure"}},
    {**STRONG, "speaker": {"id": "chris", "confidence": 0.5, "demoted": True}},
])
def test_a_voice_that_is_his_only_by_default_or_by_a_lean_still_waits(identity):
    b = Box()
    v = b.gate.home_job(identity, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "Waiting for Chris" in v.text and "Nothing has been done" in v.text
    (a,) = b.approval_store.rows.values()
    assert a.kind == "home job" and "Build the fridge planner page" in a.summary and a.status == "pending"
    assert "wasn't sure" in a.detail and "home" in a.detail
    (row,) = b.store.rows.values()
    assert row.action == HOME_JOB and row.status == "waiting" and row.approval_id == a.id
    assert len(b.pinged) == 1 and not b.done


def test_a_voice_it_wasnt_sure_of_waits_for_the_button_even_for_a_read_only_job():
    for identity in (UNTAGGED, UNSURE):
        b = Box()
        v = b.gate.home_job(identity, OWNER_THREAD, "start_async_task", START_READ)
        assert not v.go and len(b.approval_store.rows) == 1
        assert "wasn't sure" in next(iter(b.approval_store.rows.values())).detail


def test_guests_unknown_voices_and_lines_that_arent_his_are_refused_with_no_button():
    for identity in (GUEST_VOICE, STRANGER_ASK, SAM_TEXT, None):
        b = Box()
        for tool in ("start_async_task", "update_async_task", "check_async_task", "cancel_async_task",
                     "list_async_tasks"):
            v = b.gate.home_job(identity, OWNER_THREAD, tool, START_WRITE)
            assert not v.go and "only Chris" in v.text
        assert not b.approval_store.rows and not b.store.rows


def test_checking_and_listing_his_jobs_are_his_any_way_he_asks():
    b = Box()
    for identity in (TEXT, STRONG, UNTAGGED, UNSURE, KAEL_ASK, LENS_ASK):
        for tool in ("check_async_task", "list_async_tasks"):
            assert b.gate.home_job(identity, OWNER_THREAD, tool, {"task_id": "t-1"}).go
    assert not b.approval_store.rows


def test_his_typed_words_and_his_voice_on_a_strong_match_stop_a_job_directly():
    b = Box()
    for identity in (TEXT, STRONG):
        assert b.gate.home_job(identity, OWNER_THREAD, "cancel_async_task", {"task_id": "t-1"}).go
    assert not b.approval_store.rows


def test_a_voice_it_wasnt_sure_of_stopping_a_job_waits_for_his_button():
    """D17 Q3 (11/09): it could be someone else in the house, and a cancel can end a job 40 minutes in."""
    state = {"async_tasks": {"t-rw": {"agent_name": "home", "status": "running"}}}
    for identity in (UNTAGGED, UNSURE):
        b = Box()
        v = b.gate.home_job(identity, OWNER_THREAD, "cancel_async_task", {"task_id": "t-rw"}, state)
        assert not v.go and "Waiting for Chris" in v.text
        (a,) = b.approval_store.rows.values()
        assert a.kind == "home job" and a.summary.startswith("Stop a running home job (home)")
        assert "wasn't sure" in a.detail and "t-rw" in a.detail
        b.tap()
        assert b.watcher.tick()["done"] == 1
        assert b.done == [("job", {"tool": "cancel_async_task", "task_id": "t-rw",
                                   "what": "stopping the home job, asked by voice", "_asked_on": "voice"})]


@pytest.mark.parametrize("identity,thread,source", [
    (KAEL_ASK, KAEL_THREAD, "Kael's line"),
    (LENS_ASK, OWNER_THREAD, "the G2 lens"),
    (PANEL_ASK, OWNER_THREAD, "the panel or Sticky"),
])
def test_his_own_lines_get_his_button_instead_of_a_no(identity, thread, source):
    """D17 Q4 (11/09): the G2 lens, the panel, Sticky and Kael's line carry his id but can't show
    he typed it: starting, changing or stopping a job waits for his tap; nothing is refused."""
    b = Box()
    v = b.gate.home_job(identity, thread, "start_async_task", START_READ)
    assert not v.go and "Waiting for Chris" in v.text            # even a read-only agent: not his voice
    (a,) = b.approval_store.rows.values()
    assert source in a.summary and source in a.detail
    state = {"async_tasks": {"t-rw": {"agent_name": "home"}}}
    assert not b.gate.home_job(identity, thread, "update_async_task", {"task_id": "t-rw", "message": "x"}, state).go
    assert not b.gate.home_job(identity, thread, "cancel_async_task", {"task_id": "t-rw"}, state).go
    assert len(b.approval_store.rows) == 3 and not b.done
    b.tap(approval_id=a.id)
    assert b.watcher.tick()["done"] == 1 and b.done[0][1]["tool"] == "start_async_task"


def test_changing_a_running_job_by_an_unsure_voice_names_the_job_on_his_button():
    b = Box()
    state = {"async_tasks": {"t-ro": {"agent_name": "home-readonly"}, "t-rw": {"agent_name": "home"}}}
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "update_async_task",
                        {"task_id": "t-rw", "message": "make it blue"}, state)
    assert not v.go
    (a,) = b.approval_store.rows.values()
    assert "Change a running home job (home)" in a.summary and "make it blue" in a.summary
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "update_async_task", {"task_id": "nope", "message": "x"}, state)
    assert not v.go and len(b.approval_store.rows) == 2


def test_asking_again_before_he_answers_is_the_same_button():
    b = Box()
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "Still waiting" in v.text
    assert len(b.approval_store.rows) == 1 and len(b.store.rows) == 1 and len(b.pinged) == 1


def test_his_approve_starts_the_job_once_and_she_hears_it_started():
    b = Box()
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert b.watcher.tick() == {"done": 0, "failed": 0, "dropped": 0} and not b.done
    b.tap()
    assert b.watcher.tick()["done"] == 1
    assert b.done == [("job", {"tool": "start_async_task", **START_WRITE,
                               "what": "the home job you asked for by voice", "_asked_on": "voice"})]
    assert b.notes and b.notes[0][0] == OWNER_THREAD and "has started" in b.notes[0][1] and "t-1" in b.notes[0][1]
    assert b.watcher.tick()["done"] == 0 and len(b.done) == 1
    # her asking again after the tap never starts it a second time
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "isn't done twice" in v.text and len(b.done) == 1
    assert len(b.approval_store.rows) == 1


@pytest.mark.parametrize("later", [timedelta(minutes=11), timedelta(days=1), timedelta(days=14)])
def test_a_job_he_approved_before_can_be_asked_for_again_with_the_same_words(later):
    """12/24: 'done' had no end, so the daily thing he OK'd yesterday was refused for good."""
    b = Box()
    job = {"description": "Play today's Wordle", "subagent_type": "home"}
    b.gate.home_job(UNTAGGED, "wake:7", "start_async_task", job)
    b.tap()
    b.watcher.tick()
    b.clock["now"] = NOW + later
    v = b.gate.home_job(UNTAGGED, "wake:7", "start_async_task", job)
    assert not v.go and "Waiting for Chris" in v.text and len(b.approval_store.rows) == 2     # a fresh card
    b.tap()
    b.watcher.tick()
    assert len(b.done) == 2


def test_an_outside_action_he_approved_before_gets_a_fresh_card_too():
    b = Box(executors={"outside_action": lambda row: (True, "Alarm armed")})
    ask = lambda: b.gate._ask("outside_action", "outside:k", OWNER_THREAD, {"tool": "sticky_note", "what": "the note"},
                              kind="outside text", summary="Approve sticky_note", detail="d", what="the note")
    ask(); b.tap(); b.watcher.tick()
    b.clock["now"] = NOW + timedelta(minutes=9)
    assert "isn't done twice" in ask().text and len(b.approval_store.rows) == 1
    b.clock["now"] = NOW + timedelta(minutes=11)
    assert "Waiting for Chris" in ask().text and len(b.approval_store.rows) == 2


def test_approved_but_not_yet_carried_out_is_never_started_by_her():
    b = Box()
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "being done now" in v.text and not b.done


def test_declined_or_unanswered_is_dropped_never_done_and_she_hears_why():
    b = Box()
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap(approve=False)
    assert b.watcher.tick()["dropped"] == 1 and not b.done
    assert "declined" in b.notes[-1][1] and "wasn't done" in b.notes[-1][1]
    (row,) = b.store.rows.values()
    assert row.status == "dropped"
    b2 = Box()
    b2.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b2.clock["now"] = NOW + timedelta(hours=6)              # 12/14: a card lives a day; hours later it still waits
    assert b2.watcher.tick()["dropped"] == 0
    b2.clock["now"] = NOW + timedelta(days=1, minutes=1)
    assert b2.watcher.tick()["dropped"] == 1 and not b2.done
    assert "didn't answer in time" in b2.notes[-1][1]


def test_after_a_no_the_next_day_asking_again_is_a_new_button_not_the_old_answer():
    b = Box()
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap(approve=False)
    b.watcher.tick()
    b.clock["now"] = NOW + timedelta(days=1)
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "Waiting for Chris" in v.text
    assert len(b.approval_store.rows) == 2 and sorted(r.attempt for r in b.store.rows.values()) == [1, 2]


def test_a_job_that_fails_after_his_ok_is_told_honestly_and_never_retried():
    calls = []

    def boom(row):
        calls.append(row.id)
        raise ConnectionError("home server down")

    b = Box(executors={HOME_JOB: boom})
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    assert b.watcher.tick()["failed"] == 1
    assert "didn't go through" in b.notes[-1][1] and "ConnectionError" in b.notes[-1][1]
    assert "done" not in b.notes[-1][1].split("don't say it's done")[0]
    b.watcher.tick()
    assert len(calls) == 1


def test_a_failure_after_his_ok_reaches_him_too_not_only_her_thread():
    """11/19 (a side agent, fair): he tapped Approve on a home-skill edit at 14:50, it failed, and only her
    thread heard; he found out by asking. Anything he approved that doesn't go through now reaches HIM,
    once, as quiet text; a success, a decline or an expiry doesn't add a message."""
    told = []

    def boom(row):
        raise ConnectionError("home server down")

    b = Box(executors={HOME_JOB: boom})
    b.watcher.owner_notice = lambda key, text: told.append((key, text))
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    b.watcher.tick()
    assert len(told) == 1
    key, text = told[0]
    assert key.startswith("approved-failed:") and "didn't go through" in text and "ConnectionError" in text
    b.watcher.tick()
    assert len(told) == 1, "told once"

    ok = Box()
    ok.watcher.owner_notice = lambda key, text: told.append((key, text))
    ok.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    ok.tap()
    ok.watcher.tick()
    assert len(told) == 1, "a success adds no message to him"


def test_a_lost_notice_is_offered_again_until_the_desk_has_it():
    """Codex 11/19: a restart between finish() and the notice, or a desk hiccup, must not lose it."""
    told, fail = [], {"n": 1}

    def boom(row):
        raise ConnectionError("down")

    def notice(key, text):
        if fail["n"]:
            fail["n"] -= 1
            raise RuntimeError("desk hiccup")
        told.append(key)

    b = Box(executors={HOME_JOB: boom})
    b.watcher.owner_notice = notice
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    b.watcher.tick()
    assert len(told) == 1                   # the first hand-off failed; the same pass's drain re-offered it
    b.watcher.tick()
    assert len(told) == 1                   # and not again by this process
    fresh = HandsWatcher(b.gate, owner_notice=lambda key, text: told.append(key))
    fresh.tick()                            # a restart re-offers it; the desk's add_new keeps one row per key
    assert told[-1] == told[0]


def test_a_broken_owner_notice_never_stops_the_watcher():
    def boom(row):
        raise ConnectionError("down")

    b = Box(executors={HOME_JOB: boom})
    b.watcher.owner_notice = lambda key, text: (_ for _ in ()).throw(RuntimeError("desk down"))
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    assert b.watcher.tick()["failed"] == 1 and "didn't go through" in b.notes[-1][1]


def test_two_watchers_never_both_carry_it_out():
    b = Box()
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    other = HandsWatcher(b.gate)
    (row,) = b.store.rows.values()
    assert b.store.claim(row.id)                 # the other watcher got there first
    assert b.watcher.tick()["done"] == 0 and not b.done
    assert other.tick()["done"] == 0


def test_an_answer_it_cant_read_is_never_an_approval():
    b = Box()
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()

    def down(_):
        raise ConnectionError("nas")

    b.approval_store.get = down
    assert b.watcher.tick() == {"done": 0, "failed": 0, "dropped": 0} and not b.done
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "couldn't check" in v.text


def test_nothing_to_carry_it_out_means_refused_not_queued():
    b = Box(executors={})
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "waits until he types it" in v.text
    assert not b.approval_store.rows and not b.store.rows


def test_a_button_that_cant_be_backed_is_withdrawn():
    b = Box()

    def broken(*a, **k):
        raise ConnectionError("nas")

    b.store.add = broken
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "couldn't put this to Chris" in v.text
    (a,) = b.approval_store.rows.values()
    assert a.status == "withdrawn"


def test_a_request_it_cant_write_is_a_no():
    b = Box()

    def broken(*a, **k):
        raise ConnectionError("nas")

    b.approval_store.request = broken
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and not b.store.rows


# --- D12: her first message to anyone new -------------------------------------------------------


def test_messages_to_him_go():
    b = Box()
    assert b.gate.message(OWNER_THREAD, "discord", "chris_h", "hi").go
    assert not b.approval_store.rows


def test_a_first_message_waits_for_a_button_naming_exactly_who_and_where():
    b = Box()
    v = b.gate.message(OWNER_THREAD, "discord", "@sam_42", "Hey Sam, Chris asked me to send the list.")
    assert not v.go and "Waiting for Chris" in v.text and "Nothing has been done" in v.text
    (a,) = b.approval_store.rows.values()
    assert a.kind == "first message" and a.summary == "First message to Sam · Discord: sam_42"
    assert "Chris asked me to send the list" in a.detail
    assert not b.done


def test_a_name_is_resolved_to_the_person_and_the_tap_confirms_it():
    b = Box()
    v = b.gate.message(OWNER_THREAD, "discord", "Sam", "Hey Sam")
    assert not v.go
    (a,) = b.approval_store.rows.values()
    assert a.summary == "First message to Sam · Discord: sam_42"
    b.tap()
    assert b.watcher.tick()["done"] == 1
    kind, args = b.done[0]
    assert kind == "msg" and args["address"] == "100000000000000002" and args["text"] == "Hey Sam"
    assert "was sent" in b.notes[-1][1]
    # confirmed: the next message to Sam on Discord goes without a button
    assert b.gate.message(OWNER_THREAD, "discord", "sam_42", "one more thing").go
    assert len(b.approval_store.rows) == 1


def test_a_confirmed_contact_is_that_address_only():
    b = Box()
    b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi")
    b.tap()
    b.watcher.tick()
    v = b.gate.message(OWNER_THREAD, "email", "sam@example.net", "hi by email")
    assert not v.go and len(b.approval_store.rows) == 2
    assert list(b.approval_store.rows.values())[-1].summary == "First message to Sam · email: sam@example.net"


def test_an_address_that_matches_nobody_means_ask_him_and_no_button():
    b = Box()
    v = b.gate.message(OWNER_THREAD, "discord", "stranger99", "hi")
    assert not v.go and "don't know who" in v.text and "Ask Chris" in v.text
    assert not b.approval_store.rows and not b.store.rows


def test_more_than_one_match_means_ask_him_which_and_no_button():
    b = Box()
    v = b.gate.message(OWNER_THREAD, "discord", "Chris", "hi")
    assert not v.go and "more than one person" in v.text and "chris_h" in v.text and "chris2" in v.text
    assert not b.approval_store.rows


def test_a_second_message_while_the_first_waits_is_not_a_second_button():
    b = Box()
    b.gate.message(OWNER_THREAD, "discord", "sam_42", "first")
    v = b.gate.message(OWNER_THREAD, "discord", "sam_42", "second")
    assert not v.go and "Still waiting" in v.text and "first message to Sam" in v.text
    assert len(b.approval_store.rows) == 1 and len(b.store.rows) == 1


def test_a_declined_first_message_is_never_sent_and_the_contact_stays_unconfirmed():
    b = Box()
    b.gate.message(OWNER_THREAD, "discord", "sam_42", "first")
    b.tap(approve=False)
    assert b.watcher.tick()["dropped"] == 1 and not b.done
    assert not b.gate.message(OWNER_THREAD, "discord", "sam_42", "again").go


def test_people_records_it_cant_read_mean_nothing_sent():
    def down(platform, to):
        raise ConnectionError("prod db")

    b = Box(people=down)
    v = b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi")
    assert not v.go and "can't check who" in v.text and not b.approval_store.rows
    b2 = Box()
    b2.gate.people = None
    assert not b2.gate.message(OWNER_THREAD, "discord", "sam_42", "hi").go


def test_a_message_needs_a_platform_and_a_recipient():
    b = Box()
    assert not b.gate.message(OWNER_THREAD, "sms", "sam_42", "hi").go
    assert not b.gate.message(OWNER_THREAD, "discord", "  ", "hi").go
    assert not b.approval_store.rows


def test_confirmations_it_cant_read_mean_nothing_sent():
    b = Box()
    b.gate.message(OWNER_THREAD, "discord", "sam_42", "first")
    b.tap()
    b.watcher.tick()

    def down(_):
        raise ConnectionError("nas")

    b.approval_store.get = down
    assert not b.gate.message(OWNER_THREAD, "discord", "sam_42", "again").go


# --- the middleware: D10 at the moment a job is created -------------------------------------------


def _request(name, args, identity, state=None, thread=OWNER_THREAD):
    config = {"configurable": {"thread_id": thread, "identity": identity}}
    return SimpleNamespace(tool_call={"name": name, "args": args, "id": "call-1"},
                           runtime=SimpleNamespace(config=config), state=state or {})


def test_the_middleware_lets_his_text_through_and_stops_everything_else():
    b = Box()
    mw = home_job_middleware(b.gate)
    ran = []

    def handler(req):
        ran.append(req.tool_call["name"])
        return "launched"

    assert mw.wrap_tool_call(_request("start_async_task", START_WRITE, TEXT), handler) == "launched"
    out = mw.wrap_tool_call(_request("start_async_task", START_WRITE, UNTAGGED), handler)
    assert out.tool_call_id == "call-1" and "Waiting for Chris" in out.content
    out = mw.wrap_tool_call(_request("start_async_task", START_WRITE, GUEST_VOICE), handler)
    assert "only Chris" in out.content
    assert ran == ["start_async_task"]
    # tools that aren't hers at home pass untouched, whoever asks
    assert mw.wrap_tool_call(_request("web_search", {"q": "x"}, GUEST_VOICE), handler) == "launched"


def test_the_middleware_refuses_when_the_gate_itself_breaks():
    b = Box()

    def broken(*a, **k):
        raise RuntimeError("bug")

    b.gate.home_job = broken
    mw = home_job_middleware(b.gate)
    out = mw.wrap_tool_call(_request("start_async_task", START_WRITE, TEXT), lambda req: "launched")
    assert out != "launched" and "nothing happened" in out.content


def test_the_middleware_async_path_gates_the_same():
    b = Box()
    mw = home_job_middleware(b.gate)

    async def handler(req):
        return "launched"

    assert asyncio.run(mw.awrap_tool_call(_request("start_async_task", START_WRITE, TEXT), handler)) == "launched"
    out = asyncio.run(mw.awrap_tool_call(_request("start_async_task", START_WRITE, UNTAGGED), handler))
    assert "Waiting for Chris" in out.content


# --- arming --------------------------------------------------------------------------------------


def test_not_armed_unless_switched_on_with_the_button_armed():
    base = dict(hands_gates=True, database_url="postgresql://x/aerys_v2", owner_person_id=OWNER,
                approvals=True, reach_notify_service="mobile_app_phone", storm_notify_service="",
                ha_token=SimpleNamespace(get_secret_value=lambda: "t"), ha_base_url="http://ha:8123",
                memories_database_url="postgresql://x/aerys", home_read_only_agents=" home-readonly , ")
    assert hands_gate_for(SimpleNamespace(**{**base, "hands_gates": False})) is None
    assert hands_gate_for(SimpleNamespace(**{**base, "approvals": False})) is None
    assert hands_gate_for(SimpleNamespace(**{**base, "reach_notify_service": ""})) is None
    assert hands_gate_for(SimpleNamespace(**{**base, "owner_person_id": None})) is None
    g = hands_gate_for(SimpleNamespace(**base))
    assert g is not None and g.read_only_agents == frozenset({"home-readonly"}) and g.people is not None
    assert g.executors == {}                    # nothing carries out an approved action until wired


# --- Codex review 1 (11/09) -------------------------------------------------------------------


def test_two_first_messages_racing_never_send_words_he_didnt_see():
    b = Box()
    real_add = b.store.add
    raced, started = [], []

    def add_after_the_other_turn(*a, **k):
        if not started:                                  # her other turn gets in between ask and record
            started.append(True)
            raced.append(b.gate.message(OWNER_THREAD, "discord", "sam_42", "UNSHOWN replacement"))
        return real_add(*a, **k)

    b.store.add = add_after_the_other_turn
    first = b.gate.message(OWNER_THREAD, "discord", "sam_42", "SHOWN original")
    b.store.add = real_add
    assert not first.go and not raced[0].go
    for a in b.approval_store.rows.values():
        if a.status == "pending":
            b.tap(approval_id=a.id)
    b.watcher.tick()
    assert len(b.done) == 1
    sent = b.done[0][1]["text"]
    (row,) = [r for r in b.store.rows.values() if r.status == "done"]
    assert sent in b.approval_store.rows[row.approval_id].detail      # what went is what he saw


def test_retrying_an_approved_first_message_never_sends_it_twice():
    b = Box()
    b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam")
    b.tap()
    v = b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam")      # before the watcher sends it
    assert not v.go and "being done now" in v.text
    b.watcher.tick()
    assert len(b.done) == 1
    v = b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam")      # after: the same words again
    assert not v.go and "already" in v.text
    assert b.gate.message(OWNER_THREAD, "discord", "sam_42", "and a new thing").go
    assert len(b.done) == 1


def test_two_addresses_for_one_person_means_ask_which():
    two = [{"person_id": SAM, "name": "Sam", "address": "111", "handle": "sam_old"},
           {"person_id": SAM, "name": "Sam", "address": "222", "handle": "sam_42"},
           {"person_id": SAM, "name": "Sam", "address": "222", "handle": "sam_42"}]
    b = Box(people=lambda platform, to: two)
    v = b.gate.message(OWNER_THREAD, "discord", "Sam", "hi")
    assert not v.go and "more than one" in v.text and "sam_old" in v.text and "sam_42" in v.text
    assert not b.approval_store.rows
    same = Box(people=lambda platform, to: two[1:])                       # the same address twice is one
    assert not same.gate.message(OWNER_THREAD, "discord", "Sam", "hi").go
    assert next(iter(same.approval_store.rows.values())).summary == "First message to Sam · Discord: sam_42"


@pytest.mark.parametrize("result", [(False, "Not done: refused by home server"), "Not done: refused", None, (True,)])
def test_only_an_explicit_success_is_done(result):
    b = Box(executors={HOME_JOB: lambda row: result})
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    out = b.watcher.tick()
    assert out["failed"] == 1 and out["done"] == 0
    assert "has started" not in b.notes[-1][1] and "didn't go through" in b.notes[-1][1]


# --- Codex review 2 (11/09) -------------------------------------------------------------------


def test_long_words_go_to_his_button_whole_and_what_goes_is_exactly_that():
    """12/24: over about 1,000 characters it was refused ("Shorten it"), so he got a thinner job or mail."""
    from aerys_v2.approvals import message_parts

    long = "Build the garden page. " + "Every bed gets its own row, with what grows there and when. " * 60 + "And then stop."
    b = Box()
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", {"description": long, "subagent_type": "home"})
    assert not v.go and "Waiting for Chris" in v.text
    (a,) = b.approval_store.rows.values()
    assert long in a.detail and long in "".join(message_parts(a)[:-1])
    b.tap()
    b.watcher.tick()
    assert b.done[0][1]["description"] == long
    b.gate.message(OWNER_THREAD, "discord", "sam_42", long)
    assert long in b.approval_store.rows[2].detail


def test_a_first_message_that_may_have_gone_needs_his_tap_to_send_again():
    sent = []

    def flaky(row):
        sent.append(row.args["text"])
        raise TimeoutError("no ack")

    b = Box(executors={MESSAGE: flaky})
    b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam")
    b.tap()
    assert b.watcher.tick()["failed"] == 1 and sent == ["hi Sam"]
    v = b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam")
    assert not v.go and "Waiting for Chris" in v.text
    again = max(b.approval_store.rows.values(), key=lambda a: a.id)
    assert again.status == "pending" and "may" in again.summary and "sam_42" in again.summary
    assert sent == ["hi Sam"]
    assert b.gate.message(OWNER_THREAD, "discord", "sam_42", "something else").go   # still a known contact


def test_who_and_where_are_shown_whole_on_the_button():
    addr, name = "x" * 200 + "@example.net", "N" * 78
    b = Box(people=lambda platform, to: [{"person_id": SAM, "name": name, "address": addr, "handle": addr}])
    b.gate.message(OWNER_THREAD, "email", addr, "hi")
    (a,) = b.approval_store.rows.values()
    assert addr in a.detail and name in a.detail and "hi" in a.detail


def test_the_resend_warning_is_in_what_he_reads_whole():
    def flaky(row):
        raise TimeoutError("no ack")

    b = Box(executors={MESSAGE: flaky})
    b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam")
    b.tap()
    b.watcher.tick()
    b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam")
    again = max(b.approval_store.rows.values(), key=lambda a: a.id)
    assert "may have gone through" in again.detail and "sam_42" in again.detail


# --- D17 Q5 (11/09): after his no, she leaves it for the day ----------------------------------
# "ok, keep it adaptive. She can resurface it later if it makes sense to ask again": a no holds
# for the rest of that day (Eastern); from the next day she may ask again. Him raising it himself
# (his typed words, or his voice on a strong match) is never held.


def _declined(b, identity, thread=OWNER_THREAD, args=START_WRITE):
    b.gate.home_job(identity, thread, "start_async_task", args)
    b.tap(approve=False)
    b.watcher.tick()


def test_after_his_no_she_leaves_the_same_job_for_the_rest_of_the_day():
    b = Box()
    _declined(b, UNTAGGED)
    b.clock["now"] = NOW + timedelta(hours=5)                    # 3 PM Eastern, same day
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "said no" in v.text and "10:00 AM" in v.text and "today" in v.text
    assert len(b.approval_store.rows) == 1 and len(b.pinged) == 1 and not b.done
    # a different job is a different request: it gets its own button
    assert "Waiting for Chris" in b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task",
                                                  {"description": "Something else", "subagent_type": "home"}).text
    # the next day she may bring it back
    b.clock["now"] = NOW + timedelta(days=1)
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "Waiting for Chris" in v.text and len(b.approval_store.rows) == 3


def test_the_day_is_his_eastern_day_not_utc():
    b = Box()
    b.clock["now"] = datetime(2026, 11, 10, 3, 30, tzinfo=timezone.utc)      # 10:30 PM Eastern, 11/9
    _declined(b, KAEL_ASK, KAEL_THREAD)
    b.clock["now"] = datetime(2026, 11, 10, 4, 30, tzinfo=timezone.utc)      # 11:30 PM Eastern: same day
    v = b.gate.home_job(KAEL_ASK, KAEL_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "10:30 PM" in v.text and len(b.approval_store.rows) == 1
    b.clock["now"] = datetime(2026, 11, 10, 5, 30, tzinfo=timezone.utc)      # 12:30 AM Eastern, 11/10
    assert "Waiting for Chris" in b.gate.home_job(KAEL_ASK, KAEL_THREAD, "start_async_task", START_WRITE).text


def test_him_raising_it_again_himself_is_never_held():
    b = Box()
    _declined(b, UNTAGGED)
    assert b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task", START_WRITE).go      # his typed words
    assert b.gate.home_job(STRONG, OWNER_THREAD, "start_async_task", START_WRITE).go    # his voice, strong match


def test_a_request_that_ran_out_or_was_withdrawn_isnt_a_no():
    b = Box()
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.clock["now"] = NOW + timedelta(days=1, minutes=1)          # expired unanswered
    b.watcher.tick()
    v = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "Waiting for Chris" in v.text and len(b.approval_store.rows) == 2


def test_a_declined_first_message_isnt_asked_again_today_but_new_words_are():
    b = Box()
    b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam")
    b.tap(approve=False)
    b.watcher.tick()
    v = b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam")
    assert not v.go and "said no" in v.text and "today" in v.text and len(b.approval_store.rows) == 1
    v = b.gate.message(OWNER_THREAD, "discord", "sam_42", "a different message")
    assert not v.go and "Waiting for Chris" in v.text and len(b.approval_store.rows) == 2


def test_him_asking_for_the_same_message_again_gets_a_new_button():
    b = Box()
    b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam")
    b.tap(approve=False)
    b.watcher.tick()
    # her own asking (no identity, a voice it wasn't sure of, one of his /ask lines) stays held
    for identity in (None, UNSURE, KAEL_ASK):
        assert "said no" in b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam", identity=identity).text
    v = b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi Sam", identity=TEXT)
    assert not v.go and "Waiting for Chris" in v.text and len(b.approval_store.rows) == 2


def test_his_no_holds_for_the_same_job_asked_from_another_line_too():
    """Gemini review (11/09): the same request from another thread is still the same request."""
    b = Box()
    _declined(b, KAEL_ASK, KAEL_THREAD)
    v = b.gate.home_job(LENS_ASK, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "said no" in v.text and len(b.approval_store.rows) == 1
    v = b.gate.home_job(UNTAGGED, "person:elsewhere", "start_async_task", START_WRITE)
    assert not v.go and "said no" in v.text and len(b.approval_store.rows) == 1


def test_a_request_already_waiting_on_his_button_isnt_asked_again_from_another_thread():
    """Gemini recheck (11/09): one live button per request, whichever thread asks; both approved
    would have run it twice."""
    b = Box()
    b.gate.home_job(KAEL_ASK, KAEL_THREAD, "start_async_task", START_WRITE)
    v = b.gate.home_job(LENS_ASK, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and "Still waiting" in v.text and len(b.approval_store.rows) == 1
    b.tap()
    v = b.gate.home_job(UNTAGGED, "person:elsewhere", "start_async_task", START_WRITE)
    assert not v.go and "being done now" in v.text and len(b.approval_store.rows) == 1
    assert b.watcher.tick()["done"] == 1 and len(b.done) == 1


# --- Codex owed pass (11/09 15:05): one execution per request, and a "." can't escape a no ------

def test_his_typed_twin_of_an_approved_queued_job_runs_once():
    # Codex's blocker: a voice start he approved, then the same job typed before the watcher ticks.
    b = Box()
    assert not b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task", START_WRITE).go
    b.tap()                                                    # approved; the watcher hasn't run it yet
    direct = b.gate.home_job(TEXT, "telegram:thread-2", "start_async_task", START_WRITE)
    b.watcher.tick()
    runs = (1 if direct.go else 0) + len(b.done)
    assert runs == 1
    assert direct.go and not b.done                            # his typed words are the one execution
    assert next(iter(b.store.rows.values())).status == "dropped"


def test_his_typed_twin_while_the_queued_one_is_already_running_is_refused():
    b = Box()
    b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    row = next(iter(b.store.rows.values()))
    assert b.store.claim(row.id)                               # the watcher has it, mid-run
    direct = b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not direct.go and "already" in direct.text


def test_his_typed_twin_of_a_job_still_waiting_for_his_tap_takes_its_place():
    b = Box()
    b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task", START_WRITE)
    assert b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task", START_WRITE).go
    approval = b.approval_store.rows[max(b.approval_store.rows)]
    assert approval.status == "withdrawn"                      # a later tap does nothing
    b.tap()
    b.watcher.tick()
    assert not b.done


@pytest.mark.parametrize("asked, typed", [("home_local", "home"), ("home", "home_local")])
def test_a_card_for_the_same_job_on_the_other_engine_goes_when_he_types_where(asked, typed):
    """#335: a voice asked for it on the local model, he then typed it for his plan (or the other way round): tapping the old
    card ran it a second time."""
    b = Box()
    b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task", {**START_WRITE, "subagent_type": asked})
    assert b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task", {**START_WRITE, "subagent_type": typed}).go
    assert b.approval_store.rows[max(b.approval_store.rows)].status == "withdrawn"
    b.tap()
    b.watcher.tick()
    assert not b.done


def test_a_job_running_on_one_engine_does_not_stop_him_asking_for_the_other():
    b = Box()
    b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task", {**START_WRITE, "subagent_type": "home_local"})
    b.tap()
    row = next(iter(b.store.rows.values()))
    assert b.store.claim(row.id)
    assert b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task", {**START_WRITE, "subagent_type": "home"}).go
    assert next(iter(b.store.rows.values())).status == "running"


@pytest.mark.parametrize("approve", [True, False])
@pytest.mark.parametrize("asked, goes", [("home_local", True), ("home", False)])
def test_a_card_answered_in_the_moment_he_types_stops_only_the_same_engine(asked, goes, approve):
    """12/26 review: he tapped the other engine's card between the gate's read and its drop, and the job he typed was
    refused as "already being done" (after a no, nothing ran at all)."""
    b = Box()
    b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task", {**START_WRITE, "subagent_type": asked})
    drop = b.store.drop

    def racing(*a):
        b.store.drop = drop
        b.tap(approve)
        b.watcher.tick()
        return drop(*a)

    b.store.drop = racing
    v = b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task", START_WRITE)
    assert v.go is goes and not v.retired and len(b.done) == (1 if approve else 0)
    assert goes or "already being done" in v.text


def test_a_card_withdrawn_before_the_check_broke_is_named():
    """Two cards wait, one per engine; the second can't be withdrawn, so nothing starts, and the first is gone."""
    b = Box()
    for engine in ("home", "home_local"):
        b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task", {**START_WRITE, "subagent_type": engine})
    drop = b.store.drop

    def once(*a):
        b.store.drop = lambda *a: (_ for _ in ()).throw(ConnectionError("database away"))
        return drop(*a)

    b.store.drop = once
    v = b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not v.go and v.text == hands_gate.GATE_DOWN + hands_gate.CARD_GONE
    assert [r.status for r in b.approval_store.rows.values()] == ["withdrawn", "pending"]


def test_an_approved_unsure_voice_cancel_and_his_strong_voice_cancel_stop_it_once():
    b = Box()
    cancel = {"task_id": "t-1"}
    assert not b.gate.home_job(UNSURE, OWNER_THREAD, "cancel_async_task", cancel).go
    b.tap()
    direct = b.gate.home_job(STRONG, OWNER_THREAD, "cancel_async_task", cancel)
    b.watcher.tick()
    assert (1 if direct.go else 0) + len(b.done) == 1


def test_a_no_isnt_escaped_by_punctuation_case_or_spacing():
    b = Box()
    _declined(b, PANEL_ASK, OWNER_THREAD)
    for words in ("Build the fridge planner page.", "build the fridge  planner page!", "“Build the fridge planner page”"):
        v = b.gate.home_job(PANEL_ASK, "panel:thread-9", "start_async_task",
                            {"description": words, "subagent_type": "home"})
        assert not v.go and "said no" in v.text, words
    assert len(b.approval_store.rows) == 1
    # a genuinely different job still gets its own button
    v = b.gate.home_job(PANEL_ASK, "panel:thread-9", "start_async_task",
                        {"description": "Build the fridge planner page for Sam", "subagent_type": "home"})
    assert "Waiting for Chris" in v.text


# --- Codex low recheck of the fixes (11/09 15:40) -------------------------------------------

def test_a_twin_the_watcher_just_dispatched_isnt_started_again_by_his_typed_words():
    # Codex's repro: the watcher finishes the queued twin between the gate's read and its decision.
    b = Box()
    b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    real = b.store.same_request

    def racing(action, args, **kw):
        b.watcher.tick()
        return real(action, args, **kw)

    b.store.same_request = racing
    direct = b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task", START_WRITE)
    assert (1 if direct.go else 0) + len(b.done) == 1 and not direct.go and "already" in direct.text
    # Later, the same job typed again is his to ask for: a new run.
    b.store.same_request = real
    b.clock["now"] = NOW + timedelta(minutes=11)
    assert b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task", START_WRITE).go


def test_requests_that_differ_only_in_case_are_different_work():
    b = Box()
    b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task",
                    {"description": "Create /tmp/Report.txt", "subagent_type": "home"})
    b.tap()
    assert b.store.claim(next(iter(b.store.rows.values())).id)        # the watcher has it, mid-run
    assert b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task",
                           {"description": "Create /tmp/report.txt", "subagent_type": "home"}).go


MEMBER_ID = "22222222-2222-2222-2222-222222222222"
MEMBER_TEXT = {"user_id": MEMBER_ID, "platform": "discord"}
MEMBER_STRONG = {**MEMBER_TEXT, "voice": True, "speaker": {"id": "robin", "demoted": False}}
MEMBER_START = {"description": "Make a calendar", "subagent_type": "home-member"}


def member_box():
    b = Box()
    b.gate.members = {MEMBER_ID: "home-member"}
    b.gate.discord_id = lambda person: {OWNER: 1, MEMBER_ID: 2}.get(person)
    return b


def test_member_text_and_voice_have_separate_start_rules():
    b = member_box()
    assert b.gate.home_job(MEMBER_TEXT, "person:member", "start_async_task", MEMBER_START).go
    assert not b.gate.home_job(MEMBER_TEXT, "person:member", "start_async_task", START_WRITE).go
    assert not b.gate.home_job(MEMBER_STRONG, "person:member", "start_async_task", MEMBER_START).go
    assert next(iter(b.approval_store.rows.values())).approvers == ["2"]


def test_unsure_start_is_owned_by_first_approver():
    from aerys_v2.approvals import handle_click
    for winner, person, project in ((1, OWNER, "home"), (2, MEMBER_ID, "home-member")):
        b = member_box()
        assert not b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task", START_WRITE).go
        a = next(iter(b.approval_store.rows.values()))
        assert a.approvers == ["1", "2"]
        assert handle_click(b.approval_store, a.id, True, winner, 1, NOW)[1]
        assert handle_click(b.approval_store, a.id, True, 3 - winner, 1, NOW)[1] is None
        b.watcher.tick()
        assert len(b.done) == 1
        assert b.done[0][1]["_job_owner"] == person
        assert b.done[0][1]["subagent_type"] == project


def test_member_cannot_change_owner_tasks_and_clear_voice_cancels_own():
    b = member_box()
    state = {"async_tasks": {"owner-task": {"agent_name": "home", "owner": OWNER},
                             "mine": {"agent_name": "home-member", "owner": MEMBER_ID}}}
    for identity in (MEMBER_TEXT, MEMBER_STRONG):
        for tool in ("update_async_task", "cancel_async_task", "check_async_task"):
            assert not b.gate.home_job(identity, "person:member", tool, {"task_id": "owner-task"}, state).go
    assert b.gate.home_job(MEMBER_STRONG, "person:member", "cancel_async_task", {"task_id": "mine"}, state).go
    assert not b.gate.home_job(MEMBER_STRONG, "person:member", "cancel_async_task", {"task_id": "missing"}, state).go


def test_unsure_owner_change_and_cancel_remain_owner_only():
    from aerys_v2.approvals import handle_click
    for tool in ("update_async_task", "cancel_async_task"):
        b = member_box()
        b.gate.home_job(UNSURE, OWNER_THREAD, tool, {"task_id": "owner-task"})
        a = next(iter(b.approval_store.rows.values()))
        assert a.approvers is None
        assert handle_click(b.approval_store, a.id, True, 2, 1, NOW)[1] is None


def test_member_grant_is_not_house_control_and_unknown_tools_are_refused():
    from aerys_v2.config import Settings, home_job_member_map
    settings = Settings(_env_file=None, anthropic_api_key="placeholder", home_job_members=f"{MEMBER_ID}=home-member")
    assert home_job_member_map(settings) == {MEMBER_ID: "home-member"}
    assert settings.house_control_person_ids == ""
    b = member_box()
    assert not b.gate.home_job(MEMBER_TEXT, "person:member", "other_tool", {},
                              {"async_tasks": {None: {"owner": MEMBER_ID}}}).go


def test_under_floor_member_start_asks_everyone_but_changes_only_own_jobs():
    b = member_box()
    unsure = {**MEMBER_STRONG, "speaker": {"id": "robin", "unsure": True}}
    assert not b.gate.home_job(unsure, "person:member", "start_async_task", MEMBER_START).go
    assert next(iter(b.approval_store.rows.values())).approvers == ["1", "2"]
    assert not b.gate.home_job(unsure, "person:member", "cancel_async_task",
                              {"task_id": "other"}, {"async_tasks": {"other": {"owner": OWNER}}}).go


def test_missing_recipient_or_decider_never_dispatches():
    b = member_box()
    b.gate.discord_id = lambda person: None
    assert not b.gate.home_job(MEMBER_STRONG, "person:member", "start_async_task", MEMBER_START).go
    assert not b.store.rows
    b = member_box()
    b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task", START_WRITE)
    approval = next(iter(b.approval_store.rows.values()))
    approval.status = "approved"
    approval.decided_by = "999"
    assert b.watcher.tick()["failed"] == 1
    assert not b.done


def test_owner_winning_a_named_unsure_member_start_uses_owner_project():
    from aerys_v2.approvals import handle_click
    b = member_box()
    identity = {**MEMBER_STRONG, "speaker": {"id": "robin", "unsure": True}}
    b.gate.home_job(identity, "person:member", "start_async_task", MEMBER_START)
    approval = next(iter(b.approval_store.rows.values()))
    handle_click(b.approval_store, approval.id, True, 1, 1, NOW)
    assert b.watcher.tick()["done"] == 1
    assert b.done[0][1]["_job_owner"] == OWNER
    assert b.done[0][1]["subagent_type"] == "home"


def test_member_typed_twin_retires_pending_voice_start():
    b = member_box()
    b.gate.home_job(MEMBER_STRONG, "person:member", "start_async_task", MEMBER_START)
    assert b.gate.home_job(MEMBER_TEXT, "person:member", "start_async_task", MEMBER_START).go
    assert next(iter(b.approval_store.rows.values())).status == "withdrawn"
    assert b.watcher.tick()["done"] == 0


def test_member_lists_only_when_every_job_in_sight_is_hers():
    b = member_box()
    assert b.gate.home_job(MEMBER_TEXT, "person:member", "list_async_tasks", {}).go          # none yet
    assert b.gate.home_job(MEMBER_TEXT, "person:member", "list_async_tasks", {},
                           {"async_tasks": {"mine": {"owner": MEMBER_ID}}}).go
    for leaked in ({"owner": OWNER}, {}, "not a record"):
        assert not b.gate.home_job(MEMBER_TEXT, "person:member", "list_async_tasks", {},
                                   {"async_tasks": {"mine": {"owner": MEMBER_ID}, "his": leaked}}).go
    assert b.gate.home_job(MEMBER_TEXT, "person:member", "check_async_task", {"task_id": "mine"},
                           {"async_tasks": {"mine": {"owner": MEMBER_ID}}}).go
    assert not b.store.rows and not b.approval_store.rows                                    # reads ask no one


def test_his_starts_stay_out_of_her_project_but_an_unsure_voice_goes_to_whoever_taps():
    b = member_box()
    assert not b.gate.home_job(TEXT, OWNER_THREAD, "start_async_task", MEMBER_START).go
    assert not b.store.rows and not b.approval_store.rows
    assert not b.gate.home_job(UNSURE, OWNER_THREAD, "start_async_task", MEMBER_START).go   # waits for a tap
    assert next(iter(b.approval_store.rows.values())).approvers == ["1", "2"]


# --- G1: an approved action cut off mid-run is never stuck forever --------------------------------


def _approved_and_claimed(b, *, claimed_at=None):
    """His voice start, approved, then claimed by a watcher that died before finishing (a crash or a
    restart mid-run): the row is 'running' and nothing will ever finish it."""
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    if claimed_at is not None:
        b.clock["now"] = claimed_at
    (row,) = b.store.rows.values()
    assert b.store.claim(row.id)
    return row


def test_an_action_cut_off_mid_run_is_marked_failed_and_he_is_told_never_redone():
    told = []
    b = Box()
    b.watcher.owner_notice = lambda key, text: told.append((key, text))
    row = _approved_and_claimed(b)
    b.clock["now"] = NOW + timedelta(minutes=1)
    assert b.watcher.tick() == {"done": 0, "failed": 0, "dropped": 0}     # first seen running: not yet
    b.clock["now"] = NOW + timedelta(minutes=20)
    b.watcher.tick()
    assert row.status == "running" and not told                           # still inside the threshold
    b.clock["now"] = NOW + hands_gate.STUCK_AFTER + timedelta(minutes=2)
    assert b.watcher.tick()["failed"] == 1
    assert row.status == "failed" and row.outcome == hands_gate.INTERRUPTED
    assert row.finished_at == b.clock["now"]
    assert not b.done, "the action itself is never run again"
    assert "didn't go through" in b.notes[-1][1] and "may have run" in b.notes[-1][1]
    assert len(told) == 1 and told[0][0] == f"approved-failed:{row.id}" and "may have run" in told[0][1]
    b.clock["now"] += timedelta(hours=1)
    b.watcher.tick()
    assert not b.done and len(told) == 1 and row.status == "failed"


def test_after_the_sweep_she_is_no_longer_told_it_is_being_done():
    b = Box()
    _approved_and_claimed(b)
    stuck = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not stuck.go and "being done now" in stuck.text
    b.clock["now"] = NOW + timedelta(minutes=1)
    b.watcher.tick()
    b.clock["now"] = NOW + hands_gate.STUCK_AFTER + timedelta(minutes=2)
    b.watcher.tick()
    again = b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    assert not again.go and "being done now" not in again.text and "Waiting for Chris" in again.text
    assert len(b.approval_store.rows) == 2 and not b.done        # a new button, his call; nothing redone


def test_a_message_cut_off_mid_run_unblocks_the_contact_with_the_may_have_gone_card():
    b = Box()
    first = b.gate.message(OWNER_THREAD, "discord", "sam_42", "hello there", TEXT)
    assert not first.go
    b.tap()
    (row,) = b.store.rows.values()
    assert b.store.claim(row.id)
    blocked = b.gate.message(OWNER_THREAD, "discord", "sam_42", "another note", TEXT)
    assert not blocked.go and "being done now" in blocked.text
    b.clock["now"] = NOW + timedelta(minutes=1)
    b.watcher.tick()
    b.clock["now"] = NOW + hands_gate.STUCK_AFTER + timedelta(minutes=2)
    b.watcher.tick()
    assert row.status == "failed" and not b.done
    resend = b.gate.message(OWNER_THREAD, "discord", "sam_42", "hello there", TEXT)
    assert not resend.go and "Waiting for Chris" in resend.text
    assert "may have gone through" in b.approval_store.rows[max(b.approval_store.rows)].summary


def test_a_late_claim_after_a_long_outage_is_not_swept_while_it_runs():
    """His tap was hours ago (every watcher was down); a watcher claims it now. Its approval is old, but
    nobody has seen it running for the threshold, so another watcher's sweep leaves it to finish."""
    b = Box()
    row = _approved_and_claimed(b, claimed_at=NOW + timedelta(hours=3))
    other = HandsWatcher(b.gate)
    other.tick()
    b.clock["now"] += timedelta(minutes=5)
    other.tick()
    assert row.status == "running"
    assert b.store.finish(row.id, "done", "started", b.clock["now"])   # the claiming watcher finishes it
    b.clock["now"] += hands_gate.STUCK_AFTER
    other.tick()
    assert row.status == "done" and row.outcome == "started"


def test_two_watchers_sweeping_the_same_row_tell_him_once():
    told = []
    b = Box()
    b.watcher.owner_notice = lambda key, text: told.append(key)
    other = HandsWatcher(b.gate, note=lambda thread, text: b.notes.append((thread, text)),
                         owner_notice=lambda key, text: told.append(key))
    row = _approved_and_claimed(b)
    b.clock["now"] = NOW + timedelta(minutes=1)
    b.watcher.tick()
    other.tick()
    b.clock["now"] = NOW + hands_gate.STUCK_AFTER + timedelta(minutes=2)
    stale = list(b.store.running())          # the other watcher read the running rows before this one marked
    assert b.watcher.tick()["failed"] == 1 and row.status == "failed"
    b.store.running = lambda: stale
    assert other.tick()["failed"] == 0, "the compare-and-set lets only one watcher mark it"
    assert row.status == "failed" and row.outcome == hands_gate.INTERRUPTED
    assert sum("may have run" in text for _, text in b.notes) == 1
    assert set(told) == {f"approved-failed:{row.id}"}    # one key: the desk keeps one row per key


def test_an_outcome_that_couldnt_be_recorded_is_recorded_on_a_later_pass_not_called_interrupted():
    """finish() failing used to leave the row 'running' forever. The watcher that ran it knows what
    happened: it records that on a later pass instead of the sweep's 'may have run'."""
    told = []
    b = Box()
    b.watcher.owner_notice = lambda key, text: told.append(key)
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    real_finish, broken = b.store.finish, {"n": 2}        # the run's own finish, and the same pass's retry

    def flaky(*args, **kwargs):
        if broken["n"]:
            broken["n"] -= 1
            raise ConnectionError("nas")
        return real_finish(*args, **kwargs)

    b.store.finish = flaky
    assert b.watcher.tick()["done"] == 1 and len(b.done) == 1
    (row,) = b.store.rows.values()
    assert row.status == "running" and not b.notes          # told only once its outcome is on record
    b.watcher.tick()
    assert row.status == "done" and "t-1" in row.outcome and not told
    assert len(b.notes) == 1 and "has started" in b.notes[0][1]
    b.clock["now"] = NOW + hands_gate.STUCK_AFTER * 3
    b.watcher.tick()
    assert row.status == "done" and len(b.done) == 1 and not told


def test_postgres_sweep_is_a_compare_and_set_on_running_and_the_decision_age(monkeypatch):
    from aerys_v2.hands_gate import PostgresGatedActionStore

    calls = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def execute(self, sql, args):
            calls.append((" ".join(sql.split()), args))
            return SimpleNamespace(fetchone=lambda: (7,), fetchall=lambda: [])

    store = PostgresGatedActionStore("unused")
    monkeypatch.setattr(store, "_connect", Conn)
    assert store.running() == []
    assert "WHERE status = 'running'" in calls[-1][0]
    cutoff = NOW - hands_gate.STUCK_AFTER
    assert store.interrupt(7, hands_gate.INTERRUPTED, NOW, cutoff) is True
    sql, args = calls[-1]
    assert sql.startswith("UPDATE v2_gated_actions") and "status = 'failed'" in sql
    assert "status = 'running'" in sql and "v2_approvals" in sql and "decided_at < %s" in sql
    assert args == (hands_gate.INTERRUPTED, NOW, 7, cutoff)
    assert store.finish(7, "done", "ok", NOW) is True


# --- G5: the branch that let a message go is on the verdict ----------------------------------------


def test_a_message_that_goes_says_which_branch_let_it():
    b = Box()
    assert b.gate.message(OWNER_THREAD, "discord", "chris_h", "hi", TEXT).basis == "to_owner"
    assert b.gate.message(OWNER_THREAD, "discord", "chris_h", "hi", TEXT,
                          tainted=("read_web_page",)).basis == "to_owner_carve_out_D58"
    first = b.gate.message(OWNER_THREAD, "discord", "sam_42", "first", TEXT)
    assert not first.go and first.basis == ""
    b.tap()
    b.watcher.tick()
    later = b.gate.message(OWNER_THREAD, "discord", "sam_42", "later", TEXT)
    assert later.go and later.basis == "confirmed_contact"



def _sweeping_watcher(b, told):
    return HandsWatcher(b.gate, note=lambda thread, text: b.notes.append((thread, text)),
                        owner_notice=lambda key, text: told.append(key))


def test_a_late_result_after_another_watcher_swept_it_never_publishes_a_second_outcome():
    """Codex round 1 (G1): a run that outlived the threshold was swept by another watcher, then finished;
    its compare-and-set lost, and it still announced "has started" beside "interrupted". The stored
    state wins: one outcome is told."""
    told = []
    b = Box()
    other = _sweeping_watcher(b, told)

    def slow(row):
        b.clock["now"] = NOW + timedelta(minutes=1)
        other.tick()                                                   # the other watcher sees it running
        b.clock["now"] = NOW + hands_gate.STUCK_AFTER + timedelta(minutes=2)
        other.tick()                                                   # ... and sweeps it
        return True, "task_id: t-1"

    b.gate.executors[HOME_JOB] = slow
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    b.watcher.tick()
    (row,) = b.store.rows.values()
    assert row.status == "failed" and row.outcome == hands_gate.INTERRUPTED
    assert [text for _, text in b.notes if "has started" in text] == []
    assert len([text for _, text in b.notes if "may have run" in text]) == 1
    assert set(told) == {f"approved-failed:{row.id}"}


def test_an_unrecorded_result_that_was_swept_meanwhile_is_never_announced():
    told = []
    b = Box()
    other = _sweeping_watcher(b, told)
    b.gate.home_job(UNTAGGED, OWNER_THREAD, "start_async_task", START_WRITE)
    b.tap()
    real_finish, down = b.store.finish, {"on": True}

    def flaky(*args, **kwargs):
        if down["on"]:
            raise ConnectionError("nas")
        return real_finish(*args, **kwargs)

    b.store.finish = flaky
    b.watcher.tick()                                                   # ran it; can't record it; told nobody
    (row,) = b.store.rows.values()
    assert row.status == "running" and not b.notes
    b.clock["now"] = NOW + timedelta(minutes=1)
    other.tick()
    b.clock["now"] = NOW + hands_gate.STUCK_AFTER + timedelta(minutes=2)
    stale = list(b.store.running())                                    # this watcher's read, just before...
    other.tick()                                                       # ... the other watcher sweeps it
    down["on"] = False
    b.store.running = lambda: stale
    b.watcher.tick()                                                   # the retry loses its compare-and-set
    assert row.status == "failed" and row.outcome == hands_gate.INTERRUPTED
    assert [text for _, text in b.notes if "has started" in text] == []
    assert len([text for _, text in b.notes if "may have run" in text]) == 1


# --- #315: on the office speaker, a voice that leans him messages a confirmed contact untapped ---------------

OFFICE = "office-satellite-1"
LEANS = {"user_id": OWNER, "display_name": "Chris", "voice": True, VOICE_OWNER_ASSUMED_KEY: True,
         "device_id": OFFICE,
         "speaker": {"id": "unknown", "confidence": 0.36, "demoted": False, "leans_owner": True}}
SPEAKER_ONLY = ("outside speaker",)


def _confirmed_sam(b):
    b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi")          # his typed first message: the button
    b.tap()
    b.watcher.tick()
    return len(b.approval_store.rows)


def test_315_office_lean_messages_a_confirmed_contact_without_a_button():
    b = Box(lean=(OFFICE,))
    n = _confirmed_sam(b)
    v = b.gate.message(OWNER_THREAD, "discord", "sam_42", "running late", LEANS, tainted=SPEAKER_ONLY)
    assert v.go and v.basis == "confirmed_contact_office_lean"
    assert len(b.approval_store.rows) == n                              # no new button
    v2 = b.gate.message(OWNER_THREAD, "discord", "sam_42", "see you soon", LEANS,
                        tainted=("outside speaker", "unsure voice"))
    assert v2.go and v2.basis == "confirmed_contact_office_lean"


def test_315_a_first_message_from_the_office_lean_still_waits_for_him():
    b = Box(lean=(OFFICE,))
    v = b.gate.message(OWNER_THREAD, "discord", "sam_42", "hi", LEANS, tainted=SPEAKER_ONLY)
    assert not v.go and len(b.approval_store.rows) == 1
    row = list(b.approval_store.rows.values())[-1]
    assert row.summary.startswith("Message to Sam") or row.summary.startswith("First message to Sam")


@pytest.mark.parametrize("identity,tainted,lean", [
    ({**LEANS, "device_id": "kitchen-satellite"}, SPEAKER_ONLY, (OFFICE,)),          # another speaker: D28 #5 stays
    (LEANS, ("outside speaker", "read_web_page"), (OFFICE,)),                       # she read something too
    (LEANS, ("outside speaker", "relay"), (OFFICE,)),
    ({**LEANS, "speaker": {"id": "unknown", "confidence": 0.3, "demoted": False}}, SPEAKER_ONLY, (OFFICE,)),  # no lean
    ({**LEANS, "speaker": {**LEANS["speaker"], "household": True}}, SPEAKER_ONLY, (OFFICE,)),
    ({**LEANS, "speaker": {**LEANS["speaker"], "demoted": True}}, SPEAKER_ONLY, (OFFICE,)),
    ({k: v for k, v in LEANS.items() if k != VOICE_OWNER_ASSUMED_KEY}, SPEAKER_ONLY, (OFFICE,)),
    ({**LEANS, "user_id": "household-voice"}, SPEAKER_ONLY, (OFFICE,)),
    (LEANS, SPEAKER_ONLY, ()),                                                        # not configured: no loosening
])
def test_315_everything_else_keeps_the_button(identity, tainted, lean):
    b = Box(lean=lean)
    n = _confirmed_sam(b)
    v = b.gate.message(OWNER_THREAD, "discord", "sam_42", "running late", identity, tainted=tainted)
    assert not v.go
    assert len(b.approval_store.rows) == n + 1                          # his button, as before


def test_315_the_office_satellite_is_the_default_lean_device():
    from aerys_v2.config import Settings
    assert "185bd720dd074d798a6094ad4f22e525" in Settings.model_fields["voice_lean_send_devices"].default
