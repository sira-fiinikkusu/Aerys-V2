"""Follow-up home jobs she starts on her own when a job reports back (board #276; job_chain.py).

Chris, 11/29 16:54: "do we really need a tap for chained jobs?"; 17:02: "chained jobs, yes build that."
19:28, after a first build that added a count of three and a "same ask only" limit he had not asked for:
"parity please" (the rule Kael works under, nothing added).
The rule under test: from a job-return turn a START or CHANGE of a home job goes with no card when the only
outside text the turn has read is the returned job's own report (screened clean). No count. Any job of his.
What reaches other people, a stop, "keep going" and a household member's own project stay as they were.

These tests run the REAL middlewares in their real order (the outside guard with the job-return gate, then the
ledger, then the second hands gate) around a stand-in for the official tool."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from aerys_v2 import job_chain
from aerys_v2.hands_gate import HOME_JOB, START, UPDATE, home_job_middleware
from aerys_v2.home_jobs import (ASKED_ON, MemoryHomeTaskLedger, home_job_executor, home_ledger_middleware,
                                home_subagent_middleware, keep_asked_on)
from aerys_v2.home_notices import (FOLLOW_UPS_OPEN, FOLLOW_UPS_SHUT, Notice, open_follow_ups, return_note)
from aerys_v2.outside_guard import HOME_JOB_RETURN, outside_middleware
from aerys_v2.wakeups import ReturnGate, return_identity
from test_home_job_return import NOW
from test_home_jobs import HOME_URL, TOKEN, home  # noqa: F401 -- the fixture
from test_wakeups import OWNER, gate_box

RUN, THREAD, JOB_THREAD = "run-7", "home-return:run-7", "job-thread-1"


def record(tid="root-1", thread=None, **more):
    thread = thread or (JOB_THREAD if tid == "root-1" else f"thread-{tid}")
    return {"task_id": tid, "agent_name": "home", "thread_id": thread, "run_id": "r-1", "status": "success",
            "created_at": "2026-11-29T15:00:00Z", "last_updated_at": "2026-11-29T15:00:00Z", **more}


OFFICIAL = ("task_id", "agent_name", "thread_id", "run_id", "status", "created_at", "last_updated_at", "last_checked_at")


class Turn:
    """One job-return turn: his ledger, the real gates and ledger middleware, and a stand-in home tool."""

    def __init__(self, *, clean=True, records=None, read=(), ledger=None):
        self.box = gate_box()
        self.ledger = ledger or MemoryHomeTaskLedger(clock=lambda: NOW)
        if ledger is None:
            self.ledger.save(OWNER, {r["task_id"]: r for r in (records or [record(**{ASKED_ON: "discord"})])})
        self.started, self.n = [], 0
        self.during, self.fail = None, None       # a hook run while the home tool is "on the wire"; how it fails
        self.box.gate.executors[HOME_JOB] = lambda row: (True, "ran on his tap")   # so the gate CAN ask him
        self.outer = outside_middleware(ReturnGate(self.box.gate))
        self.book = home_ledger_middleware(self.ledger, OWNER, {})
        self.second = home_job_middleware(self.box.gate)
        self.before_second = None                 # a hook run between the ledger taking the call and the second gate
        self.read = list(read)
        if clean:
            job_chain.screened_clean(RUN)
        self.open = open_follow_ups(self.ledger, OWNER, Notice(id=3, run_id=RUN, thread_id=JOB_THREAD, status="success",
                                                               received_at=NOW), THREAD)

    def close(self):
        job_chain.close_chain(THREAD)

    def _tool(self, request):
        call = request.tool_call
        self.n += 1
        if self.during:
            self.during()
        if self.fail == "raise":
            raise RuntimeError("the home server is down")
        if self.fail:
            return ToolMessage("That didn't start.", tool_call_id=call["id"], name=call["name"])
        if call["name"] == START:
            tid = f"new-{self.n}"
            task = record(tid, thread=f"thread-{tid}", status="running")
        else:
            tid = call["args"]["task_id"]
            # like the official tools: the record is rebuilt with their own fields only
            task = {**{k: v for k, v in request.runtime.state["async_tasks"][tid].items() if k in OFFICIAL},
                    "status": "running", "run_id": f"r-{self.n + 1}"}
        self.started.append((call["name"], dict(call["args"])))
        return Command(update={"messages": [ToolMessage("Started.", tool_call_id=call["id"], name=call["name"])],
                               "async_tasks": {tid: task}})

    def call(self, name, args, *, identity=None):
        from langchain.tools import ToolRuntime
        from langgraph.prebuilt.tool_node import ToolCallRequest

        messages = [HumanMessage(content="[A report from your home body]")]
        for i, tool in enumerate(self.read):                      # something else she read on this turn
            messages += [AIMessage(content="", tool_calls=[{"name": tool, "args": {}, "id": f"r{i}"}]),
                         ToolMessage("page text", tool_call_id=f"r{i}", name=tool)]
        state = {"messages": messages}
        config = {"configurable": {"thread_id": THREAD, "identity": identity or return_identity(OWNER),
                                   "outside_text": {"origin": [HOME_JOB_RETURN]}}}
        rt = ToolRuntime(state=state, context=None, stream_writer=lambda *_: None, store=None, tool_call_id="c1", config=config)
        req = ToolCallRequest(tool_call={"id": "c1", "name": name, "args": dict(args)}, tool=None, state=state, runtime=rt)
        before = len(self.box.approvals.rows)
        out = self.outer.wrap_tool_call(req, lambda r: self.book.wrap_tool_call(r, lambda r2: (self.before_second and self.before_second(), self.second.wrap_tool_call(r2, self._tool))[1]))
        text = out.update["messages"][0].content if isinstance(out, Command) else str(getattr(out, "content", out))
        return ("ran" if text == "Started." else "waits for his tap" if "aiting" in text else text), len(self.box.approvals.rows) - before

    def passes(self):
        return list((job_chain._OPEN.get(THREAD) or {}).get("passes", []))

    def card(self):
        row = self.box.approvals.rows[max(self.box.approvals.rows)]
        return f"{getattr(row, 'summary', '')} {getattr(row, 'detail', '')}"

    def rows(self):
        return {tid: task for tid, (who, task) in self.ledger.rows.items()}


@pytest.fixture(autouse=True)
def fresh_brake():
    job_chain._RAN.clear()
    yield
    job_chain.keep_in(None)
    job_chain._RAN.clear()
    assert job_chain._AIR == []


class Store:
    """v2_followup_state, as the brain uses it."""

    def __init__(self):
        self.rows, self.down = {}, False

    def get_state(self, key):
        if self.down:
            raise OSError("the database is away")
        return self.rows.get(key)

    def set_state(self, key, value, now):
        if self.down:
            raise OSError("the database is away")
        self.rows[key] = value


def restart(store):
    """The brain starts anew: its memory is gone, what is written is not."""
    job_chain.keep_in(None)
    job_chain._RAN.clear()
    job_chain._AIR.clear()
    job_chain.keep_in(store)


@pytest.fixture
def turn():
    made = []

    def make(**kw):
        made.append(Turn(**kw))
        return made[-1]
    yield make
    for t in made:
        t.close()


FOLLOW = {"description": "Sort the rest of the photos", "subagent_type": "home"}
DISCORD = {"user_id": OWNER, "platform": "discord", "display_name": "Chris"}


# --- the rule ----------------------------------------------------------------------------------------------

def test_a_follow_up_job_from_a_clean_report_starts_with_no_card(turn):
    t = turn()
    assert t.open is True and t.call(START, FOLLOW) == ("ran", 0)
    assert t.started == [(START, FOLLOW)] and t.passes() == []


def test_the_new_job_is_told_where_the_first_was_asked_and_nothing_else_is_written_on_it(turn):
    t = turn()
    t.call(START, FOLLOW)
    new = t.rows()["new-1"]
    assert new[ASKED_ON] == "discord" and set(new) - set(OFFICIAL) == {ASKED_ON}


def test_there_is_no_count(turn):
    """His ruling, 11/29 19:28 ("parity please"): the first build stopped her at three. Kael has no such
    count and he had not asked for one. Twelve follow-ups, twelve go, no card."""
    t = turn()
    for i in range(12):
        assert t.call(START, {**FOLLOW, "description": f"part {i}"}) == ("ran", 0), i
    assert len(t.started) == 12 and len(t.box.approvals.rows) == 0 and t.passes() == []


def test_the_runaway_brake_at_twenty_in_a_day_the_next_one_asks_him_and_the_card_says_why(turn):
    """His ruling, 19:32: a brake for a chain that loops with nobody in the room; "stricter, just not
    handicapped". Twenty go; the twenty-first raises his ordinary card, which says why."""
    t = turn()
    for i in range(job_chain.RUNAWAY):
        assert t.call(START, {**FOLLOW, "description": f"part {i}"}) == ("ran", 0), i
    assert job_chain.braked() is True
    assert t.call(START, {**FOLLOW, "description": "one more"}) == ("waits for his tap", 1)
    assert "20 follow-up jobs on her own in the last 24 hours" in t.card() and len(t.started) == job_chain.RUNAWAY
    assert job_chain.RUNAWAY == 20 and job_chain.RUNAWAY_WINDOW_S == 24 * 3600


def test_the_count_survives_a_restart(turn):
    """12/26, an outside check: it lived in the process, so every restart gave a loop twenty more."""
    store = Store()
    restart(store)
    t = turn()
    for i in range(12):
        assert t.call(START, {**FOLLOW, "description": f"part {i}"}) == ("ran", 0), i
    restart(store)
    for i in range(8):
        assert t.call(START, {**FOLLOW, "description": f"more {i}"}) == ("ran", 0), i
    restart(store)
    assert t.call(START, {**FOLLOW, "description": "one more"}) == ("waits for his tap", 1)
    assert "20 follow-up jobs on her own in the last 24 hours" in t.card() and len(t.started) == 20
    job_chain.keep_in(store)                                  # her stack built again in the same process: nothing twice
    assert job_chain.braked() is True and len(job_chain._RAN) == 20
    job_chain.resume()                                        # his tap, and it outlives a restart too
    restart(store)
    assert job_chain.braked() is False and t.call(START, {**FOLLOW, "description": "after"}) == ("ran", 0)


def test_starts_at_the_very_same_moment_are_all_counted_after_a_restart_and_old_ones_go_in_any_order(monkeypatch):
    store, now = Store(), 1_000_000.0
    monkeypatch.setattr(job_chain, "_now", lambda: now)
    store.rows[job_chain.COUNT] = json.dumps([now] * 20)
    restart(store)
    assert job_chain.braked() is True
    store.rows[job_chain.COUNT] = json.dumps([now] * 10 + [now - job_chain.RUNAWAY_WINDOW_S - 5] * 10)
    restart(store)
    assert job_chain.braked() is False and job_chain._recent() == 10


def test_a_follow_up_is_written_down_before_it_goes_and_taken_off_when_it_did_not(turn):
    store = Store()
    restart(store)
    t = turn()
    written = lambda: len(json.loads(store.rows.get(job_chain.COUNT) or "[]"))
    seen = []
    t.during = lambda: seen.append(written())
    t.fail = "raise"
    with pytest.raises(RuntimeError):
        t.call(START, FOLLOW)
    assert seen == [1] and written() == 0
    t.fail = None
    assert t.call(START, FOLLOW) == ("ran", 0) and seen == [1, 1] and written() == 1


def test_a_count_that_cannot_be_read_or_written_is_not_zero_the_next_one_asks_him(turn):
    store = Store()
    restart(store)
    store.down = True
    t = turn()
    assert t.call(START, FOLLOW) == ("waits for his tap", 1) and "can't be looked up or written down right now" in t.card() and t.started == []
    store.down = False                                       # and it is looked up again by itself
    assert t.call(START, {**FOLLOW, "description": "now"}) == ("ran", 0)
    real = store.set_state
    store.set_state = lambda *a: (_ for _ in ()).throw(OSError("read only"))
    assert t.call(START, {**FOLLOW, "description": "unwritten"}) == ("waits for his tap", 1)      # a card, not a refusal
    assert "written down right now" in t.card() and len(t.started) == 1 and t.passes() == []
    store.set_state = real
    assert t.call(START, {**FOLLOW, "description": "again"}) == ("ran", 0)
    for odd in ("not a list", "{}", '["a"]', "[true]", "null", "[NaN]", "[1e999]"):
        store.rows[job_chain.COUNT] = odd
        restart(store)
        assert job_chain.braked() is True, odd
    job_chain.resume()
    assert job_chain.braked() is False


def test_his_tap_means_carry_on_the_brake_starts_over(turn):
    t = turn()
    job_chain._RAN.extend([job_chain._now()] * job_chain.RUNAWAY)
    assert t.call(START, FOLLOW) == ("waits for his tap", 1)
    t.box.gate.executors[HOME_JOB] = home_job_executor(SimpleNamespace(tools=[SimpleNamespace(
        name=START, func=lambda *, description, subagent_type, runtime: Command(update={"async_tasks": {"tapped": record("tapped", status="running")}}))]),
        t.ledger, OWNER)
    t.box.tap()
    t.box.watcher.tick()
    assert "tapped" in t.rows() and job_chain.braked() is False
    assert t.call(START, {**FOLLOW, "description": "after his tap"}) == ("ran", 0)


def test_only_his_own_tap_restarts_the_brake_a_members_tap_and_a_stop_do_not(turn):
    def run(name, args, func):
        t = turn()
        job_chain._RAN.clear(); job_chain._RAN.extend([job_chain._now()] * job_chain.RUNAWAY)
        execute = home_job_executor(SimpleNamespace(tools=[SimpleNamespace(name=name, func=func)]), t.ledger, OWNER)
        t.ledger.save("member-1", {"hers": {**record("hers", status="running"), "owner": "member-1"}})
        execute(SimpleNamespace(id=1, thread_id="t", args={"tool": name, **args}))
        t.close()
        return job_chain.braked()

    started = lambda **kw: Command(update={"async_tasks": {"x": record("x", status="running")}})
    assert run(START, dict(FOLLOW), started) is False                                  # his tap: carry on
    assert run(START, dict(FOLLOW), lambda **kw: "the home server said no") is False   # he tapped; the server failing changes nothing
    assert run(START, {**FOLLOW, "_job_owner": "member-1"}, started) is True           # a member's tap is not his word
    assert run("cancel_async_task", {"task_id": "root-1"}, started) is True            # a stop is not "carry on"


def test_twenty_is_twenty_however_many_start_at_the_same_moment(turn):
    """12/26, the outside check's second look: a call on the wire wasn't counted, so 21 at once all went."""
    t = turn()
    job_chain._RAN.extend([job_chain._now()] * (job_chain.RUNAWAY - 1))
    out = {**FOLLOW, "description": "still out"}
    assert job_chain.grant(THREAD, START, out)                                           # the twentieth, not over yet
    assert t.call(START, FOLLOW) == ("waits for his tap", 1)
    job_chain.revoke(THREAD, START, out)                                                 # it didn't go after all: its place is free
    assert t.call(START, {**FOLLOW, "description": "instead"}) == ("ran", 0) and job_chain.braked() is True


def test_his_tap_starts_over_for_what_was_still_on_the_wire_too(turn):
    turn()
    store = Store()
    job_chain.keep_in(store)
    calls = [{**FOLLOW, "description": f"part {i}"} for i in range(job_chain.RUNAWAY)]
    assert all(job_chain.grant(THREAD, START, c) and job_chain.fly(THREAD, START, c) for c in calls) and job_chain.braked() is True
    job_chain.resume()
    assert job_chain.braked() is False
    for c in calls:
        job_chain.land(THREAD, START, c, went=True)
    assert job_chain._recent() == 0 and json.loads(store.rows[job_chain.COUNT]) == []


def test_a_turn_that_ends_or_is_forgotten_leaves_no_call_open_for_good(turn, monkeypatch):
    t = turn()
    count = lambda: (len(job_chain._RAN), len(job_chain._AIR))
    assert job_chain.grant(THREAD, START, FOLLOW) and count() == (0, 1)
    job_chain.close_chain(THREAD)
    assert count() == (0, 0)
    job_chain.open_chain(THREAD)
    assert job_chain.grant(THREAD, START, FOLLOW) and job_chain.fly(THREAD, START, FOLLOW)
    job_chain.close_chain(THREAD)
    assert count() == (0, 1)                                   # still on the wire
    job_chain.open_chain(THREAD)                               # its turn is replaced: it may have gone, so it counts
    assert count() == (1, 0)
    assert job_chain.grant(THREAD, START, FOLLOW)
    monkeypatch.setattr(job_chain, "_KEPT", 1)
    job_chain.open_chain("home-return:other")
    assert count() == (1, 0)
    job_chain.close_chain("home-return:other")


def test_the_brake_forgets_what_is_older_than_a_day_and_never_counts_a_call_that_did_not_go(turn, monkeypatch):
    t = turn()
    clock = {"t": 1_000_000.0}
    monkeypatch.setattr(job_chain, "_now", lambda: clock["t"])
    job_chain._RAN.extend([clock["t"]] * job_chain.RUNAWAY)
    assert job_chain.braked() is True
    clock["t"] += job_chain.RUNAWAY_WINDOW_S + 1
    assert job_chain.braked() is False and t.call(START, FOLLOW) == ("ran", 0) and len(job_chain._RAN) == 1
    t.fail = "message"
    t.call(START, {**FOLLOW, "description": "fails"})
    t.fail = None
    t.read = ["search_web"]
    t.call(START, {**FOLLOW, "description": "waits"})                 # a card: not hers alone, not counted
    assert len(job_chain._RAN) == 1


def test_the_brake_is_about_her_own_follow_ups_only_his_own_jobs_never_meet_it(turn):
    from langchain.tools import ToolRuntime
    from langgraph.prebuilt.tool_node import ToolCallRequest

    t = turn()
    job_chain._RAN.extend([job_chain._now()] * job_chain.RUNAWAY)
    config = {"configurable": {"thread_id": "person:him", "identity": DISCORD}}
    rt = ToolRuntime(state={"messages": []}, context=None, stream_writer=lambda *_: None, store=None, tool_call_id="c", config=config)
    req = ToolCallRequest(tool_call={"id": "c", "name": START, "args": dict(FOLLOW)}, tool=None, state={"messages": []}, runtime=rt)
    out = t.book.wrap_tool_call(req, lambda r: t.second.wrap_tool_call(r, t._tool))
    assert out.update["messages"][0].content == "Started." and len(job_chain._RAN) == job_chain.RUNAWAY


def test_she_may_change_any_job_of_his_not_only_the_one_that_came_back(turn):
    """The same ruling: the first build let a change go only to jobs "of the same ask". Not asked for."""
    t = turn(records=[record(**{ASKED_ON: "discord"}), record("other", status="running"), record("older", status="success")])
    assert t.call(UPDATE, {"task_id": "root-1", "message": "and the attic"}) == ("ran", 0)
    assert t.call(UPDATE, {"task_id": "other", "message": "use the new folder names"}) == ("ran", 0)
    assert t.call(START, FOLLOW) == ("ran", 0)
    assert t.call(UPDATE, {"task_id": "new-3", "message": "start with 2024"}) == ("ran", 0)
    assert [n for n, _ in t.started] == [UPDATE, UPDATE, START, UPDATE]


@pytest.mark.parametrize("read", [["search_web"], ["check_async_task"], ["list_async_tasks"]])
def test_once_she_has_read_anything_else_from_outside_on_that_turn_his_tap_stays(turn, read):
    t = turn(read=read)
    assert t.call(START, FOLLOW) == ("waits for his tap", 1) and t.started == []


def test_a_report_that_was_not_screened_clean_opens_no_pass(turn):
    t = turn(clean=False)
    assert t.open is False and t.call(START, FOLLOW) == ("waits for his tap", 1)


def test_a_returning_job_that_is_not_on_his_record_opens_no_pass(turn):
    t = turn(records=[record("someone-elses", thread="another-thread")])
    assert t.open is False and t.call(START, FOLLOW) == ("waits for his tap", 1)


def test_a_returning_job_that_is_a_household_members_opens_no_pass(turn):
    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    ledger.save("member-1", {"root-1": record()})
    t = turn(ledger=ledger)
    assert t.open is False and t.call(START, FOLLOW)[0] != "ran"


def test_a_record_that_cannot_be_read_keeps_every_tap(turn):
    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    ledger.save(OWNER, {"root-1": record()})
    ledger.record_on = lambda thread: (_ for _ in ()).throw(ConnectionError("db away"))
    t = turn(ledger=ledger)
    assert t.open is False and t.call(START, FOLLOW) == ("waits for his tap", 1)


def test_the_pass_ends_with_the_turn(turn):
    t = turn()
    t.close()
    assert t.call(START, FOLLOW) == ("waits for his tap", 1)


def test_a_clean_mark_is_used_once(turn):
    turn()
    assert job_chain.take_clean(RUN) is False


# --- the pass, piece by piece ---------------------------------------------------------------------------------

def test_the_second_gate_passes_only_the_exact_call_the_first_one_let_through_and_the_ledger_has_in_hand():
    X = "home-return:x"
    job_chain.open_chain(X)
    try:
        assert job_chain.grant(X, START, FOLLOW) is True
        assert job_chain.granted(X, START, FOLLOW) is False            # let through only: the ledger has not taken it
        assert job_chain.fly(X, START, {**FOLLOW, "description": "something else"}) is False
        assert job_chain.fly("home-return:other", START, FOLLOW) is False
        assert job_chain.fly(X, START, FOLLOW) is True and job_chain.fly(X, START, FOLLOW) is False
        assert job_chain.granted(X, START, FOLLOW) is True
        assert job_chain.granted(X, START, {**FOLLOW, "description": "something else"}) is False
        assert job_chain.mark(X, START, FOLLOW) == {"asked_on": None}
        job_chain.land(X, START, FOLLOW)
        assert job_chain.granted(X, START, FOLLOW) is False and job_chain.mark(X, START, FOLLOW) is None
    finally:
        job_chain.close_chain(X)


def test_nothing_passes_outside_an_open_turn():
    assert job_chain.grant("home-return:none", START, FOLLOW) is False and job_chain.is_open("home-return:none") is False
    job_chain.open_chain("home-return:y")
    job_chain.close_chain("home-return:y")
    assert job_chain.grant("home-return:y", START, FOLLOW) is False and job_chain.is_open("home-return:y") is False


def test_where_he_asked_is_carried_by_every_writer_and_a_follow_up_fills_it_only_when_missing():
    old = {"t": {**record("t"), ASKED_ON: "discord"}}
    rebuilt = {"t": record("t", status="running")}
    assert keep_asked_on(rebuilt, old)["t"][ASKED_ON] == "discord"
    assert keep_asked_on(rebuilt, old, chain={"asked_on": "voice"})["t"][ASKED_ON] == "discord"
    assert keep_asked_on({"n": record("n")}, {}, chain={"asked_on": "voice"})["n"][ASKED_ON] == "voice"
    assert ASKED_ON not in keep_asked_on({"n": record("n")}, {}, chain={"asked_on": None})["n"]


# --- the first review's findings that were about correctness, not about limiting her ---------------------------

def test_a_follow_up_still_on_the_wire_when_the_turn_ends_is_written_as_hers(turn):
    """Her turn's time runs out while the home server is still answering: the job that then starts is
    still recorded as the follow-up it was (told where the first was asked), and the ended turn holds nothing."""
    t = turn()
    t.during = lambda: job_chain.close_chain(THREAD)
    assert t.call(START, FOLLOW) == ("ran", 0)
    assert t.rows()["new-1"][ASKED_ON] == "discord" and THREAD not in job_chain._OPEN


def test_a_household_members_project_is_never_started_from_a_job_return(turn):
    t = turn()
    t.box.gate.members = {"member-1": "her-home"}
    tried = []
    real = t.box.gate._direct
    t.box.gate._direct = lambda name, args: tried.append(name) or real(name, args)
    out, cards = t.call(START, {"description": "Tidy her folders", "subagent_type": "her-home"})
    assert "household member's own project" in out and cards == 0 and t.started == []
    assert tried == [] and t.passes() == []                           # refused at the first gate: nothing of his retired


def test_the_second_gate_keeps_the_members_fence_even_for_a_call_that_holds_a_pass():
    box = gate_box()
    box.gate.members = {"member-1": "her-home"}
    args = {"description": "Tidy her folders", "subagent_type": "her-home"}
    job_chain.open_chain(THREAD)
    try:
        assert job_chain.grant(THREAD, START, args) and job_chain.fly(THREAD, START, args)
        verdict = box.gate.home_job(return_identity(OWNER), THREAD, START, args, {}, tainted=[HOME_JOB_RETURN])
        assert verdict.go is False and "household member's own project" in verdict.text
    finally:
        job_chain.close_chain(THREAD)
        job_chain.land(THREAD, START, args)


def test_a_pass_is_honoured_only_on_a_job_return_turn(turn):
    """The second gate is shared by every graph: a pass in flight on a return turn's thread must mean
    nothing to a turn that is not a job return, whatever thread name it carries."""
    t = turn()
    job_chain.grant(THREAD, START, FOLLOW)
    job_chain.fly(THREAD, START, FOLLOW)
    try:
        verdict = t.box.gate.home_job(DISCORD, THREAD, START, dict(FOLLOW), {}, tainted=["a web page"])
        assert verdict.go is False and len(t.box.approvals.rows) == 1          # his card, as for any tainted turn
        assert t.box.gate.home_job(return_identity(OWNER), "person:someone", START, dict(FOLLOW), {},
                                   tainted=[HOME_JOB_RETURN]).go is False       # nor on any other thread
    finally:
        job_chain.land(THREAD, START, FOLLOW)


@pytest.mark.parametrize("fail", ["message", "raise", "ledger"])
def test_a_call_that_fails_after_the_gate_passed_it_leaves_no_pass_behind(turn, fail):
    t = turn()
    if fail == "ledger":
        real = t.ledger.locked
        t.ledger.locked = lambda person: (_ for _ in ()).throw(ConnectionError("db away"))
    else:
        t.fail = fail
    try:
        out = t.call(START, FOLLOW)[0]
    except RuntimeError:
        out = "raised"
    assert out != "ran" and t.passes() == []
    if fail == "ledger":
        t.ledger.locked = real
    t.fail = None
    assert t.call(START, FOLLOW) == ("ran", 0)                        # and the turn goes on


def test_his_waiting_card_is_never_retired_for_a_call_that_then_gets_no_pass(turn, monkeypatch):
    """The pass is taken first; only then is the direct path (which withdraws a card of his waiting for the
    same call) taken."""
    t = turn()
    tried = []
    real = t.box.gate._direct
    t.box.gate._direct = lambda name, args: tried.append(name) or real(name, args)
    monkeypatch.setattr(job_chain, "grant", lambda *a, **k: False)   # the turn ended meanwhile
    assert t.call(START, FOLLOW) == ("waits for his tap", 1) and tried == []


def test_a_call_the_direct_path_refuses_leaves_no_pass_behind(turn):
    from aerys_v2.hands_gate import Verdict

    t = turn()
    t.box.gate._direct = lambda name, args: Verdict(False, "That's already being done; it isn't done twice.")
    assert t.call(START, FOLLOW)[0] == "That's already being done; it isn't done twice."
    assert t.passes() == [] and t.started == []


def test_a_turn_whose_time_ran_out_between_the_two_gates_starts_nothing_and_raises_no_card(turn):
    from aerys_v2.wakeups import TIME_UP_ANY

    t = turn()
    t.before_second = lambda: job_chain.close_chain(THREAD)
    assert t.call(START, FOLLOW) == (TIME_UP_ANY, 0) and t.started == [] and THREAD not in job_chain._OPEN


def test_only_a_job_return_turn_can_take_a_pass_in_hand(turn):
    t = turn()
    assert job_chain.grant(THREAD, START, FOLLOW)
    t.outer = SimpleNamespace(wrap_tool_call=lambda req, handler: handler(req))      # a turn that skipped the first gate
    t.call(START, FOLLOW, identity=DISCORD)
    assert [p["state"] for p in t.passes()] == [job_chain.RESERVED]   # untouched: neither used nor thrown away


def test_the_async_path_lands_its_pass_too(turn):
    import asyncio

    from langchain.tools import ToolRuntime
    from langgraph.prebuilt.tool_node import ToolCallRequest

    t = turn()
    config = {"configurable": {"thread_id": THREAD, "identity": return_identity(OWNER), "outside_text": {"origin": [HOME_JOB_RETURN]}}}
    state = {"messages": [HumanMessage(content="[A report from your home body]")]}
    rt = ToolRuntime(state=state, context=None, stream_writer=lambda *_: None, store=None, tool_call_id="c1", config=config)
    req = ToolCallRequest(tool_call={"id": "c1", "name": START, "args": dict(FOLLOW)}, tool=None, state=state, runtime=rt)

    async def tool(r):
        return t._tool(r)

    async def go():
        return await t.outer.awrap_tool_call(req, lambda r: t.book.awrap_tool_call(r, lambda r2: t.second.awrap_tool_call(r2, tool)))

    out = asyncio.run(go())
    assert out.update["messages"][0].content == "Started." and t.passes() == [] and t.rows()["new-1"][ASKED_ON] == "discord"


@pytest.mark.parametrize("on_loop", [False, True])
def test_her_home_server_hears_that_a_follow_up_is_hers_and_a_tapped_one_is_his(turn, home, on_loop):  # noqa: F811
    """#324: his word gives a job its money again; hers doesn't. Through the official tools and the real SDK client."""
    import asyncio

    from langchain.tools import ToolRuntime
    from langgraph.prebuilt.tool_node import ToolCallRequest

    official = home_subagent_middleware(HOME_URL, TOKEN)
    tools = {x.name: x for x in official.tools}
    t = turn()

    def go(name, args):
        config = {"configurable": {"thread_id": THREAD, "identity": return_identity(OWNER), "outside_text": {"origin": [HOME_JOB_RETURN]}}}
        state = {"messages": [HumanMessage(content="[A report from your home body]")]}
        rt = ToolRuntime(state=state, context=None, stream_writer=lambda *_: None, store=None, tool_call_id="c1", config=config)
        req = ToolCallRequest(tool_call={"id": "c1", "name": name, "args": dict(args)}, tool=None, state=state, runtime=rt)
        home.own = "nothing was sent"
        if not on_loop:
            return t.outer.wrap_tool_call(req, lambda r: t.book.wrap_tool_call(r, lambda r2: t.second.wrap_tool_call(
                r2, lambda r3: tools[name].func(**args, runtime=r3.runtime))))

        async def tool(r3):
            return await tools[name].coroutine(**args, runtime=r3.runtime)

        async def run():
            return await t.outer.awrap_tool_call(req, lambda r: t.book.awrap_tool_call(r, lambda r2: t.second.awrap_tool_call(r2, tool)))
        return asyncio.run(run())

    assert isinstance(go(START, FOLLOW), Command) and home.own == "1"
    job = next(iter(home.threads))
    change = {"task_id": job, "message": "and the attic"}
    assert isinstance(go(UPDATE, change), Command) and home.own == "1"

    t.box.gate.executors[HOME_JOB] = home_job_executor(official, t.ledger, OWNER)
    t.read = ["search_web"]                                # she read a page as well: this one waits for his tap
    assert t.call(UPDATE, change) == ("waits for his tap", 1)
    home.own = "nothing was sent"
    t.box.tap()
    t.box.watcher.tick()
    assert home.own is None


# --- what she is told -------------------------------------------------------------------------------------------

def test_her_note_says_what_she_may_do_on_this_turn_and_never_that_a_running_job_waits_on_him():
    opened, shut = return_note(True), return_note(False)
    assert "start or change a home job yourself, with no tap" in opened
    assert "say that it is running, not that it waits on him" in opened
    assert " more for this job" not in opened and "3" not in opened          # no count is told, because there is none
    assert "with no tap" not in shut and "also waits for his tap on this turn" in shut and shut == return_note(None)
    assert "{" not in opened and "{" not in shut and "anything that reaches other people waits for his tap" in opened


# --- the whole path, and what the pass does NOT cover ---------------------------------------------------------------

def test_the_real_turn_opens_the_pass_while_it_runs_and_closes_it_when_it_ends():
    from aerys_v2.home_notices import Job, return_turn_for
    from test_home_job_return import EARLIER, SETTINGS, HisThread

    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    ledger.save(OWNER, {"root-1": record(**{ASKED_ON: "discord"})})
    seen = {}

    def invoke(state, config):
        thread = config["configurable"]["thread_id"]
        seen.update(thread=thread, open=job_chain.is_open(thread), note=state["messages"][-1].content)
        return {"messages": [*state["messages"], AIMessage(content="Done.")]}

    turn_ = return_turn_for(SETTINGS, HisThread(EARLIER), SimpleNamespace(return_graph=SimpleNamespace(invoke=invoke)), ledger)
    notice = Notice(id=9, run_id="run-open", thread_id=JOB_THREAD, status="success", received_at=NOW)
    job_chain.screened_clean("run-open")
    assert turn_(notice, Job(task="Sort the photos", result="done"), "the report")[0] == "Done."
    assert seen["thread"] == "home-return:run-open" and seen["open"] is True and FOLLOW_UPS_OPEN in seen["note"]
    assert job_chain.is_open("home-return:run-open") is False             # closed with the turn
    # the same turn for a report that was NOT screened clean: no pass, and she is told so
    assert turn_(Notice(id=10, run_id="run-shut", thread_id=JOB_THREAD, status="success", received_at=NOW),
                 Job(task="Sort the photos", result="done"), "the report")[0] == "Done."
    assert seen["open"] is False and FOLLOW_UPS_SHUT in seen["note"]


@pytest.mark.parametrize("verdict,turns,opened", [("clean", 1, True), ("unknown", 0, None), ("instructions", 0, None),
                                                  ("a-word-the-screen-never-says", 1, False)])
def test_only_a_report_the_screen_read_as_clean_opens_a_pass_through_the_real_worker(verdict, turns, opened):
    """The worker's own path: screen -> (clean only) her turn -> open_follow_ups. A report in doubt, or one
    that reads like orders, never reaches a turn that could pass anything."""
    from aerys_v2.home_notices import Returns, return_turn_for
    from test_home_job_return import EARLIER, SETTINGS, Back, HisThread
    from test_home_notices import note

    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    seen = {"turns": 0}

    def invoke(state, config):
        thread = config["configurable"]["thread_id"]
        seen.update(turns=seen["turns"] + 1, open=job_chain.is_open(thread))
        return {"messages": [*state["messages"], AIMessage(content="Done.")]}

    real_turn = return_turn_for(SETTINGS, HisThread(EARLIER), SimpleNamespace(return_graph=SimpleNamespace(invoke=invoke)), ledger)
    h = Back(verdicts=(verdict,))
    h.notices.returns = Returns(screen=h.screen, turn=lambda n, j, r, spoken=True: real_turn(n, j, r), send_back=h.send_back_leg)
    payload = note()
    ledger.save(OWNER, {"root-1": record(thread=payload["thread_id"], **{ASKED_ON: "discord"})})
    h.notices.receive(payload)
    h.notices.tick()
    assert (seen["turns"], seen.get("open")) == (turns, opened)
    assert job_chain.take_clean(payload["run_id"]) is False and not any(not c["closed"] for c in job_chain._OPEN.values())


def test_an_open_pass_covers_home_jobs_only_everything_that_reaches_people_still_waits():
    from test_home_job_return import run_one

    thread = "home-return:table"
    job_chain.open_chain(thread)
    try:
        out, rows, ran, sent, _ = run_one([
            ("email", "send_email", {"to": "someone@example.test", "subject": "hi", "body": "the result"}),
            ("friend", "send_message", {"to": "friend_b", "text": "hello"}),
            ("sticky", "sticky_note", {"value": "note"})])
        assert out == {"email": "waits for his tap", "friend": "waits for his tap", "sticky": "waits for his tap"}
        assert rows == 3 and sent == [] and "send_email" not in ran
    finally:
        job_chain.close_chain(thread)


def test_a_stop_is_not_a_follow_up(turn):
    t = turn(records=[record(status="running", **{ASKED_ON: "discord"})])
    assert t.call("cancel_async_task", {"task_id": "root-1"}) == ("waits for his tap", 1)   # his to approve, as before
    assert t.passes() == []


def test_keep_going_on_a_job_is_never_hers_to_give_on_a_job_return_even_with_a_pass_open(turn):
    from langchain.tools import ToolRuntime

    from aerys_v2.home_jobs import continue_home_job_tool
    from aerys_v2.wakeups import fenced

    running = record("f1", status="running")
    t = turn(records=[record(**{ASKED_ON: "discord"}), running])
    ran = []
    tool_ = continue_home_job_tool(url="http://home.invalid", token="t", ledger=t.ledger, owner_person_id=OWNER,
                                   subagents=SimpleNamespace(tools=[SimpleNamespace(
                                       name=UPDATE, func=lambda **kw: ran.append(kw) or Command(update={"async_tasks": {"f1": record("f1")}}))]))
    config = {"configurable": {"thread_id": THREAD, "identity": return_identity(OWNER), "outside_text": {"origin": [HOME_JOB_RETURN]}}}
    rt = ToolRuntime(state={"messages": []}, context=None, stream_writer=lambda *_: None, store=None, tool_call_id="c", config=config)
    assert str(tool_.func(task_id="f1", runtime=rt)).startswith("NOT DONE") and ran == [] and t.rows()["f1"] == running
    assert fenced("continue_home_job", {"task_id": "f1"}) and return_identity(OWNER).get("unattended") is True


def test_his_tap_on_a_card_from_a_turn_that_read_a_page_runs_it_once(turn):
    t = turn(read=["search_web"])
    assert t.call(START, FOLLOW) == ("waits for his tap", 1)
    ran = []

    def start(*, description, subagent_type, runtime):
        ran.append(description)
        return Command(update={"async_tasks": {"tapped": record("tapped", thread="thread-tapped", status="running")}})

    t.box.gate.executors[HOME_JOB] = home_job_executor(
        SimpleNamespace(tools=[SimpleNamespace(name=START, func=start)]), t.ledger, OWNER)
    t.box.tap()
    t.box.watcher.tick()
    assert ran == [FOLLOW["description"]] and "tapped" in t.rows()
