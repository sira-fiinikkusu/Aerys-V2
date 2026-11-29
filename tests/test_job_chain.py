"""Follow-up home jobs she starts on her own when a job reports back (board #276; job_chain.py).

Chris, 11/29 16:54: "do we really need a tap for chained jobs?"; 17:02: "chained jobs, yes build that."
The rule under test: from a job-return turn a START or CHANGE of a home job goes with no card when the only
outside text the turn has read is the returned job's own report (screened clean) and fewer than CHAIN_MAX
follow-ups have been made on her own for the job he asked for. Everything else still asks him.

These tests run the REAL middlewares in their real order (the outside guard with the job-return gate, then the
ledger, then the second hands gate) around a stand-in for the official tool."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from aerys_v2 import job_chain
from aerys_v2.hands_gate import HOME_JOB, START, UPDATE, home_job_middleware
from aerys_v2.home_jobs import (ASKED_ON, MemoryHomeTaskLedger, chain_root, home_job_executor,
                                home_ledger_middleware, keep_asked_on)
from aerys_v2.home_notices import (FOLLOW_UPS_OPEN, FOLLOW_UPS_SHUT, Notice, open_follow_ups, return_note)
from aerys_v2.job_chain import CHAIN_MAX, CHAIN_ROOT, CHAIN_STEPS
from aerys_v2.outside_guard import HOME_JOB_RETURN, outside_middleware
from aerys_v2.wakeups import ReturnGate, return_identity
from test_home_job_return import NOW
from test_wakeups import OWNER, gate_box

RUN, THREAD, JOB_THREAD = "run-7", "home-return:run-7", "job-thread-1"


def record(tid="root-1", thread=None, **more):
    thread = thread or (JOB_THREAD if tid == "root-1" else f"thread-{tid}")
    return {"task_id": tid, "agent_name": "home", "thread_id": thread, "run_id": "r-1", "status": "success",
            "created_at": "2026-11-29T15:00:00Z", "last_updated_at": "2026-11-29T15:00:00Z", **more}


class Turn:
    """One job-return turn: his ledger, the real gates and ledger middleware, and a stand-in home tool."""

    def __init__(self, *, clean=True, records=None, read=(), ledger=None):
        self.box = gate_box()
        self.ledger = ledger or MemoryHomeTaskLedger(clock=lambda: NOW)
        if ledger is None:
            self.ledger.save(OWNER, {r["task_id"]: r for r in (records or [record(**{ASKED_ON: "discord"})])})
        self.started, self.n = [], 0
        self.box.gate.executors[HOME_JOB] = lambda row: (True, "ran on his tap")   # so the gate CAN ask him
        self.outer = outside_middleware(ReturnGate(self.box.gate))
        self.book = home_ledger_middleware(self.ledger, OWNER, {})
        self.second = home_job_middleware(self.box.gate)
        self.read = list(read)
        if clean:
            job_chain.screened_clean(RUN)
        self.left = open_follow_ups(self.ledger, OWNER, Notice(id=3, run_id=RUN, thread_id=JOB_THREAD, status="success",
                                                               received_at=NOW), THREAD)

    def close(self):
        job_chain.close_chain(THREAD)

    def _tool(self, request):
        call = request.tool_call
        self.n += 1
        if call["name"] == START:
            tid = f"new-{self.n}"
            task = record(tid, thread=f"thread-{tid}", status="running")
        else:
            tid = call["args"]["task_id"]
            task = {**request.runtime.state["async_tasks"][tid], "status": "running", "run_id": f"r-{self.n + 1}"}
        self.started.append((call["name"], dict(call["args"])))
        return Command(update={"messages": [ToolMessage("Started.", tool_call_id=call["id"], name=call["name"])],
                               "async_tasks": {tid: task}})

    def call(self, name, args):
        from langchain.tools import ToolRuntime
        from langgraph.prebuilt.tool_node import ToolCallRequest

        messages = [HumanMessage(content="[A report from your home body]")]
        for i, tool in enumerate(self.read):                      # something else she read on this turn
            messages += [AIMessage(content="", tool_calls=[{"name": tool, "args": {}, "id": f"r{i}"}]),
                         ToolMessage("page text", tool_call_id=f"r{i}", name=tool)]
        state = {"messages": messages}
        config = {"configurable": {"thread_id": THREAD, "identity": return_identity(OWNER),
                                   "outside_text": {"origin": [HOME_JOB_RETURN]}}}
        rt = ToolRuntime(state=state, context=None, stream_writer=lambda *_: None, store=None, tool_call_id="c1", config=config)
        req = ToolCallRequest(tool_call={"id": "c1", "name": name, "args": dict(args)}, tool=None, state=state, runtime=rt)
        before = len(self.box.approvals.rows)
        out = self.outer.wrap_tool_call(req, lambda r: self.book.wrap_tool_call(r, lambda r2: self.second.wrap_tool_call(r2, self._tool)))
        text = out.update["messages"][0].content if isinstance(out, Command) else str(getattr(out, "content", out))
        return ("ran" if text == "Started." else "waits for his tap" if "aiting" in text else text), len(self.box.approvals.rows) - before

    def card(self):
        row = self.box.approvals.rows[max(self.box.approvals.rows)]
        return f"{getattr(row, 'summary', '')} {getattr(row, 'detail', '')}"

    def rows(self):
        return {tid: task for tid, (who, task) in self.ledger.rows.items()}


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


def test_a_follow_up_job_from_a_clean_report_starts_with_no_card(turn):
    t = turn()
    assert t.left == CHAIN_MAX
    assert t.call(START, FOLLOW) == ("ran", 0)                       # BOTH gates passed it: no approval row
    assert t.started == [(START, FOLLOW)]


def test_the_count_is_written_on_the_new_jobs_own_record_and_it_is_told_where_the_first_was_asked(turn):
    t = turn()
    t.call(START, FOLLOW)
    new = t.rows()["new-1"]
    assert new[CHAIN_ROOT] == "root-1" and new[CHAIN_STEPS] == 1 and new[ASKED_ON] == "discord"
    assert CHAIN_ROOT not in t.rows()["root-1"]                      # the job he asked for is its own root


def test_three_follow_ups_run_and_the_fourth_raises_his_card_saying_why(turn):
    t = turn()
    assert [t.call(START, {**FOLLOW, "description": f"part {i}"}) for i in range(3)] == [("ran", 0)] * 3
    assert t.call(START, {**FOLLOW, "description": "part 4"}) == ("waits for his tap", 1)
    assert len(t.started) == 3 and job_chain.limit_note() in t.card()
    assert f"{CHAIN_MAX} follow-ups" in job_chain.limit_note()


def test_the_count_is_read_from_the_ledger_so_a_restart_or_a_later_return_cannot_reset_it(turn):
    first = turn()
    first.call(START, FOLLOW); first.call(START, {**FOLLOW, "description": "second"})
    first.close()
    # The first follow-up job reports back later (a new process may be running by then): its record names the root.
    job_chain.screened_clean("run-8")
    left = open_follow_ups(first.ledger, OWNER, Notice(id=4, run_id="run-8", thread_id="thread-new-1", status="success",
                                                       received_at=NOW), "home-return:run-8")
    job_chain.close_chain("home-return:run-8")
    assert left == CHAIN_MAX - 2                                     # two used for this ask, whichever job returns


def test_a_change_to_a_job_counts_like_a_start(turn):
    t = turn(records=[record(**{ASKED_ON: "voice"})])
    assert t.call(UPDATE, {"task_id": "root-1", "message": "also crop them"}) == ("ran", 0)
    row = t.rows()["root-1"]
    assert row[CHAIN_ROOT] == "root-1" and row[CHAIN_STEPS] == 1 and t.ledger.chain_used(OWNER, "root-1") == 1


@pytest.mark.parametrize("read", [["search_web"], ["check_async_task"], ["list_async_tasks"]])
def test_once_she_has_read_anything_else_from_outside_on_that_turn_his_tap_stays(turn, read):
    t = turn(read=read)
    assert t.call(START, FOLLOW) == ("waits for his tap", 1) and t.started == []


def test_a_report_that_was_not_screened_clean_opens_no_pass(turn):
    t = turn(clean=False)
    assert t.left is None and t.call(START, FOLLOW) == ("waits for his tap", 1) and t.started == []


def test_a_returning_job_that_is_not_on_his_record_opens_no_pass(turn):
    t = turn(records=[record("other", thread="some-other-thread")])
    assert t.left is None and t.call(START, FOLLOW) == ("waits for his tap", 1)


def test_a_count_that_cannot_be_read_keeps_every_tap(turn):
    class Broken(MemoryHomeTaskLedger):
        def chain_used(self, owner, root):
            raise ConnectionError("database down")

    ledger = Broken(clock=lambda: NOW)
    ledger.save(OWNER, {"root-1": record()})
    t = turn(ledger=ledger)
    assert t.left is None and job_chain.left(THREAD) is None and t.call(START, FOLLOW) == ("waits for his tap", 1)


def test_the_pass_ends_with_the_turn(turn):
    t = turn()
    t.close()
    assert t.call(START, FOLLOW) == ("waits for his tap", 1)


def test_a_clean_mark_is_used_once(turn):
    turn()
    assert job_chain.take_clean(RUN) is False


def test_the_second_gate_passes_only_the_exact_call_the_first_one_let_through():
    job_chain.open_chain("home-return:x", root="root-1", used=0)
    try:
        assert job_chain.grant("home-return:x", START, FOLLOW) is True
        assert job_chain.granted("home-return:x", START, FOLLOW) is True
        assert job_chain.granted("home-return:x", START, {**FOLLOW, "description": "something else"}) is False
        assert job_chain.granted("home-return:other", START, FOLLOW) is False
        assert job_chain.take("home-return:x", START, FOLLOW) == {"root": "root-1", "asked_on": None}
        assert job_chain.granted("home-return:x", START, FOLLOW) is False and job_chain.take("home-return:x", START, FOLLOW) is None
    finally:
        job_chain.close_chain("home-return:x")


def test_nothing_is_granted_past_the_ceiling_or_outside_an_open_turn():
    assert job_chain.grant("home-return:none", START, FOLLOW) is False and job_chain.left("home-return:none") is None
    job_chain.open_chain("home-return:y", root="r", used=CHAIN_MAX)
    try:
        assert job_chain.left("home-return:y") == 0 and job_chain.grant("home-return:y", START, FOLLOW) is False
    finally:
        job_chain.close_chain("home-return:y")


# --- every writer of a job's record carries the count, or resets it on purpose ---------------------------------

OLD = {"t": {**record("t"), CHAIN_ROOT: "root-1", CHAIN_STEPS: 2, ASKED_ON: "discord"}}
REBUILT = {"t": record("t", status="running")}                       # the official tools write their own fields only


def test_a_check_the_record_closer_and_the_brains_rewrite_keep_the_count():
    kept = keep_asked_on(REBUILT, OLD)["t"]
    assert kept[CHAIN_ROOT] == "root-1" and kept[CHAIN_STEPS] == 2 and kept[ASKED_ON] == "discord"


def test_his_own_start_or_change_begins_a_fresh_count():
    kept = keep_asked_on(REBUILT, OLD, "discord", his=True)["t"]
    assert CHAIN_ROOT not in kept and CHAIN_STEPS not in kept and chain_root(kept) == "t"


def test_a_follow_up_on_a_record_of_the_same_ask_adds_one_and_on_another_ask_starts_at_one():
    same = keep_asked_on(REBUILT, OLD, chain={"root": "root-1", "asked_on": "voice"})["t"]
    assert same[CHAIN_STEPS] == 3 and same[ASKED_ON] == "discord"   # where he asked is kept when the record has it
    other = keep_asked_on(REBUILT, OLD, chain={"root": "root-9", "asked_on": None})["t"]
    assert other[CHAIN_ROOT] == "root-9" and other[CHAIN_STEPS] == 1


def test_his_tap_on_the_card_runs_it_once_and_begins_a_fresh_count(turn):
    t = turn()
    for i in range(3):
        t.call(START, {**FOLLOW, "description": f"part {i}"})
    t.call(START, {**FOLLOW, "description": "part 4"})               # his card
    ran = []

    def start(*, description, subagent_type, runtime):
        ran.append(description)
        return Command(update={"async_tasks": {"tapped": record("tapped", thread="thread-tapped", status="running")}})

    t.box.gate.executors[HOME_JOB] = home_job_executor(
        SimpleNamespace(tools=[SimpleNamespace(name=START, func=start)]), t.ledger, OWNER)
    t.box.tap()
    t.box.watcher.tick()
    assert ran == ["part 4"] and CHAIN_ROOT not in t.rows()["tapped"]
    assert t.ledger.chain_used(OWNER, "tapped") == 0 and t.ledger.chain_used(OWNER, "root-1") == 3


def test_the_ledger_counts_every_record_of_the_ask_however_old():
    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    old = record("ancient", created_at="2026-01-01T00:00:00Z", last_updated_at="2026-01-01T00:00:00Z")
    ledger.save(OWNER, {"ancient": {**old, CHAIN_ROOT: "root-1", CHAIN_STEPS: 2}, "b": {**record("b"), CHAIN_ROOT: "root-1", CHAIN_STEPS: 1},
                        "c": {**record("c"), CHAIN_ROOT: "root-2", CHAIN_STEPS: 5}, "root-1": record()})
    assert "ancient" not in ledger.load(OWNER)                        # too old for a turn to be shown
    assert ledger.chain_used(OWNER, "root-1") == 3 and ledger.chain_used("someone-else", "root-1") == 0
    assert ledger.record_on("thread-x") is None and ledger.record_on(JOB_THREAD)["task_id"] == "root-1"


# --- what she is told ---------------------------------------------------------------------------------------

def test_her_note_says_what_she_may_do_on_this_turn_and_never_that_a_running_job_waits_on_him():
    opened, shut = return_note(2), return_note(None)
    assert FOLLOW_UPS_OPEN.format(left=2) in opened and "say that it is running" in opened
    assert FOLLOW_UPS_SHUT in shut and FOLLOW_UPS_SHUT in return_note(0)
    assert "{" not in opened and "{" not in shut and "anything that reaches other people waits for his tap" in opened


# --- three rules a deliberate break showed were not pinned (11/29 mutation check) ------------------------------

def test_at_the_ceiling_the_gate_does_not_even_try_the_direct_path(turn):
    """At the ceiling nothing may be let through AND nothing queued may be retired on the way to asking him:
    the direct path withdraws a queued twin of the same request, which would cancel a card he has not tapped."""
    t = turn(records=[record(**{ASKED_ON: "discord"}), {**record("f1"), CHAIN_ROOT: "root-1", CHAIN_STEPS: CHAIN_MAX}])
    tried = []
    real = t.box.gate._direct
    t.box.gate._direct = lambda name, args: tried.append(name) or real(name, args)
    assert t.left == 0 and t.call(START, FOLLOW) == ("waits for his tap", 1) and tried == []


def test_his_tap_on_a_change_to_a_chained_job_begins_that_jobs_count_again(turn):
    chained = {**record("f1", status="running"), CHAIN_ROOT: "root-1", CHAIN_STEPS: CHAIN_MAX, ASKED_ON: "discord"}
    t = turn(records=[record(**{ASKED_ON: "discord"}), chained])
    assert t.call(UPDATE, {"task_id": "f1", "message": "one more pass"}) == ("waits for his tap", 1)

    def update(*, task_id, message, runtime):
        return Command(update={"async_tasks": {task_id: {**record(task_id, status="running"), "run_id": "r-9"}}})

    t.box.gate.executors[HOME_JOB] = home_job_executor(
        SimpleNamespace(tools=[SimpleNamespace(name=UPDATE, func=update)]), t.ledger, OWNER)
    t.box.tap()
    t.box.watcher.tick()
    row = t.rows()["f1"]
    assert row["run_id"] == "r-9" and CHAIN_ROOT not in row and CHAIN_STEPS not in row     # his tap: a fresh count
    assert row[ASKED_ON] == "discord" and t.ledger.chain_used(OWNER, "root-1") == 0


def test_the_real_turn_opens_the_pass_while_it_runs_and_closes_it_when_it_ends():
    from aerys_v2.home_notices import Job, return_turn_for
    from test_home_job_return import EARLIER, SETTINGS, HisThread

    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    ledger.save(OWNER, {"root-1": record(**{ASKED_ON: "discord"})})
    seen = {}

    def invoke(state, config):
        thread = config["configurable"]["thread_id"]
        seen.update(thread=thread, left=job_chain.left(thread), note=state["messages"][-1].content)
        return {"messages": [*state["messages"], AIMessage(content="Done.")]}

    turn_ = return_turn_for(SETTINGS, HisThread(EARLIER), SimpleNamespace(return_graph=SimpleNamespace(invoke=invoke)), ledger)
    notice = Notice(id=9, run_id="run-open", thread_id=JOB_THREAD, status="success", received_at=NOW)
    job_chain.screened_clean("run-open")
    assert turn_(notice, Job(task="Sort the photos", result="done"), "the report")[0] == "Done."
    assert seen["thread"] == "home-return:run-open" and seen["left"] == CHAIN_MAX
    assert FOLLOW_UPS_OPEN.format(left=CHAIN_MAX) in seen["note"]
    assert job_chain.left("home-return:run-open") is None                 # closed with the turn
    # the same turn for a report that was NOT screened clean: no pass, and she is told so
    assert turn_(Notice(id=10, run_id="run-shut", thread_id=JOB_THREAD, status="success", received_at=NOW),
                 Job(task="Sort the photos", result="done"), "the report")[0] == "Done."
    assert seen["left"] is None and FOLLOW_UPS_SHUT in seen["note"]
