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
from aerys_v2.home_jobs import (ASKED_ON, CHAIN_ASK, CHAIN_SPENT, MemoryHomeTaskLedger, chain_root, home_job_executor,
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
        self.left = open_follow_ups(self.ledger, OWNER, Notice(id=3, run_id=RUN, thread_id=JOB_THREAD, status="success",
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


def test_the_second_gate_passes_only_the_exact_call_the_first_one_let_through_and_the_ledger_has_in_hand():
    X = "home-return:x"
    job_chain.open_chain(X, root="root-1", used=0)
    try:
        assert job_chain.grant(X, START, FOLLOW) is True
        assert job_chain.granted(X, START, FOLLOW) is False            # reserved only: the ledger has not taken it
        assert job_chain.fly(X, START, {**FOLLOW, "description": "something else"}) is False
        assert job_chain.fly("home-return:other", START, FOLLOW) is False
        assert job_chain.fly(X, START, FOLLOW) is True and job_chain.fly(X, START, FOLLOW) is False
        assert job_chain.granted(X, START, FOLLOW) is True
        assert job_chain.granted(X, START, {**FOLLOW, "description": "something else"}) is False
        assert job_chain.mark(X, START, FOLLOW) == {"root": "root-1", "asked_on": None}
        assert job_chain.left(X) == CHAIN_MAX - 1                      # in flight: its place is still held
        job_chain.land(X, START, FOLLOW, wrote=["new-1"])
        assert job_chain.granted(X, START, FOLLOW) is False and job_chain.mark(X, START, FOLLOW) is None
        assert job_chain.ours(X, "new-1") is True and job_chain.ours(X, "elsewhere") is False
    finally:
        job_chain.close_chain(X)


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


def test_his_own_change_begins_a_fresh_count_for_that_job_and_keeps_what_it_spent_on_the_old_ask():
    kept = keep_asked_on(REBUILT, OLD, "discord", his=True)["t"]
    assert CHAIN_ROOT not in kept and CHAIN_STEPS not in kept
    assert kept[CHAIN_SPENT] == {"root-1": 2}                          # the old ask does not get its places back
    assert chain_root(kept) == "t#1"                                   # and this job is a new ask of its own
    again = keep_asked_on(REBUILT, {"t": kept}, his=True)["t"]
    assert chain_root(again) == "t#2" and again[CHAIN_SPENT] == {"root-1": 2}
    # every other writer carries both marks
    carried = keep_asked_on(REBUILT, {"t": kept})["t"]
    assert carried[CHAIN_SPENT] == {"root-1": 2} and chain_root(carried) == "t#1"
    # his own START of a new job has nothing to leave behind
    fresh = keep_asked_on({"n": record("n")}, {}, "discord", his=True)["n"]
    assert CHAIN_SPENT not in fresh and chain_root(fresh) == "n"


def test_a_follow_up_on_a_record_of_the_same_ask_adds_one_and_on_another_ask_starts_at_one():
    same = keep_asked_on(REBUILT, OLD, chain={"root": "root-1", "asked_on": "voice"})["t"]
    assert same[CHAIN_STEPS] == 3 and same[ASKED_ON] == "discord"   # where he asked is kept when the record has it
    other = keep_asked_on(REBUILT, OLD, chain={"root": "root-9", "asked_on": None})["t"]
    assert other[CHAIN_ROOT] == "root-9" and other[CHAIN_STEPS] == 1 and other[CHAIN_SPENT] == {"root-1": 2}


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
    assert ran == ["part 4"] and chain_root(t.rows()["tapped"]) == "tapped"      # the tapped job is an ask of its own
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
    assert "with no tap: 2 more for this job" in opened and "say that it is running, not that it waits on him" in opened
    assert "with no tap" not in shut and "with no tap" not in return_note(0)
    assert "also waits for his tap on this turn" in shut and "also waits for his tap on this turn" in return_note(0)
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
    assert row[ASKED_ON] == "discord" and chain_root(row) == "f1#1" and t.ledger.chain_used(OWNER, "f1#1") == 0
    # ...for THAT job. The ask it came from keeps what was spent on it (review finding 8).
    assert t.ledger.chain_used(OWNER, "root-1") == CHAIN_MAX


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


# --- the review of 11/29 (Gemini, eight findings): each is pinned here ------------------------------------------

DISCORD = {"user_id": OWNER, "platform": "discord", "display_name": "Chris"}


def test_a_follow_up_still_on_the_wire_when_the_turn_ends_is_written_as_a_follow_up_never_as_his(turn):
    """Finding 1. Her turn's time runs out while the home server is still answering: the job that then starts
    is hers, counted against the ask. It must not be filed as his own start (a fresh, uncounted ask)."""
    t = turn()
    t.during = lambda: job_chain.close_chain(THREAD)                 # the turn ends mid-call
    assert t.call(START, FOLLOW) == ("ran", 0)
    new = t.rows()["new-1"]
    assert new[CHAIN_ROOT] == "root-1" and new[CHAIN_STEPS] == 1 and t.ledger.chain_used(OWNER, "root-1") == 1
    assert THREAD not in job_chain._OPEN                             # and the ended turn holds nothing


def test_a_change_still_on_the_wire_when_the_turn_ends_keeps_the_jobs_count(turn):
    chained = {**record("f1", status="running"), CHAIN_ROOT: "root-1", CHAIN_STEPS: 1}
    t = turn(records=[record(**{ASKED_ON: "discord"}), chained])
    t.during = lambda: job_chain.close_chain(THREAD)
    assert t.call(UPDATE, {"task_id": "f1", "message": "and the last folder"}) == ("ran", 0)
    assert t.rows()["f1"][CHAIN_ROOT] == "root-1" and t.rows()["f1"][CHAIN_STEPS] == 2


def test_on_her_own_turn_a_call_with_no_pass_never_resets_a_count():
    """Finding 1, the rule under it: "his own change" is decided by whose turn it is."""
    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    ledger.save(OWNER, {"f1": {**record("f1", status="running"), CHAIN_ROOT: "root-1", CHAIN_STEPS: 2}})
    book = home_ledger_middleware(ledger, OWNER, {})

    def run(identity):
        from langchain.tools import ToolRuntime
        from langgraph.prebuilt.tool_node import ToolCallRequest

        config = {"configurable": {"thread_id": "home-return:lone", "identity": identity}}
        rt = ToolRuntime(state={"messages": []}, context=None, stream_writer=lambda *_: None, store=None, tool_call_id="c", config=config)
        req = ToolCallRequest(tool_call={"id": "c", "name": UPDATE, "args": {"task_id": "f1", "message": "m"}}, tool=None,
                              state={"messages": []}, runtime=rt)
        book.wrap_tool_call(req, lambda r: Command(update={"async_tasks": {"f1": record("f1", status="running")}}))
        return ledger.rows["f1"][1]

    assert run(return_identity(OWNER))[CHAIN_STEPS] == 2             # hers, no pass: what the record said is kept
    his = run(DISCORD)                                               # his own change: a fresh count for that job
    assert CHAIN_ROOT not in his and his[CHAIN_SPENT] == {"root-1": 2}


def test_a_household_members_project_is_never_started_from_a_job_return(turn):
    """Finding 2. The pass must not get past the fence around a household member's own project."""
    t = turn()
    t.box.gate.members = {"member-1": "her-home"}
    tried = []
    real = t.box.gate._direct
    t.box.gate._direct = lambda name, args: tried.append(name) or real(name, args)
    out, cards = t.call(START, {"description": "Tidy her folders", "subagent_type": "her-home"})
    assert "household member's own project" in out and cards == 0 and t.started == []
    assert tried == []                                                # refused at the first gate: nothing of his retired
    assert job_chain.left(THREAD) == CHAIN_MAX and t.passes() == []   # and no place was taken for it


def test_the_second_gate_keeps_the_members_fence_even_for_a_call_that_holds_a_pass():
    box = gate_box()
    box.gate.members = {"member-1": "her-home"}
    args = {"description": "Tidy her folders", "subagent_type": "her-home"}
    job_chain.open_chain(THREAD, root="root-1", used=0)
    try:
        assert job_chain.grant(THREAD, START, args) and job_chain.fly(THREAD, START, args)
        verdict = box.gate.home_job(return_identity(OWNER), THREAD, START, args, {}, tainted=[HOME_JOB_RETURN])
        assert verdict.go is False and "household member's own project" in verdict.text
    finally:
        job_chain.close_chain(THREAD)
        job_chain.land(THREAD, START, args)


def test_a_change_goes_with_no_card_only_to_a_job_of_the_same_ask(turn):
    """Finding 3. A change to some other job of his is not a follow-up of this one: his tap, and that
    job's own count is left exactly as it was."""
    other = {**record("job-b", status="running"), CHAIN_ROOT: "root-b", CHAIN_STEPS: CHAIN_MAX}
    mine = {**record("f1", status="running"), CHAIN_ROOT: "root-1", CHAIN_STEPS: 1}
    t = turn(records=[record(**{ASKED_ON: "discord"}), mine, other, record("unrelated", status="running")])
    assert t.call(UPDATE, {"task_id": "job-b", "message": "do more"}) == ("waits for his tap", 1)
    assert t.call(UPDATE, {"task_id": "unrelated", "message": "do more"}) == ("waits for his tap", 1)
    assert t.call(UPDATE, {"task_id": "no-such-job", "message": "x"})[0] != "ran"
    assert t.started == [] and t.rows()["job-b"] == other and t.ledger.chain_used(OWNER, "root-b") == CHAIN_MAX
    assert "follow-ups" not in t.card()                               # the count was not the reason
    # her own follow-up of this ask, and the job he asked for itself, are hers to change
    assert t.call(UPDATE, {"task_id": "f1", "message": "one more pass"}) == ("ran", 0)
    assert t.call(UPDATE, {"task_id": "root-1", "message": "and the attic"}) == ("ran", 0)


def test_she_may_change_a_job_she_started_earlier_on_the_same_turn_and_it_counts(turn):
    t = turn()
    assert t.call(START, FOLLOW) == ("ran", 0)
    assert t.call(UPDATE, {"task_id": "new-1", "message": "start with 2024"}) == ("ran", 0)
    assert t.rows()["new-1"][CHAIN_STEPS] == 2 and job_chain.left(THREAD) == CHAIN_MAX - 2


def test_a_pass_is_honoured_only_on_a_job_return_turn(turn):
    """Finding 4. The second gate is shared by every graph: a pass in flight on a return turn's thread must
    mean nothing to a turn that is not a job return, whatever thread name it carries."""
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
def test_a_call_that_fails_after_the_gate_passed_it_gives_its_place_back(turn, fail):
    """Finding 5. The home server says no, or throws, or her record can't be read: nothing started, so
    nothing is counted and no pass is left behind for anything else to use."""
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
    assert out != "ran" and t.passes() == [] and job_chain.left(THREAD) == CHAIN_MAX
    assert t.ledger.chain_used(OWNER, "root-1") == 0
    if fail == "ledger":
        t.ledger.locked = real
    t.fail = None
    assert t.call(START, FOLLOW) == ("ran", 0)                        # and the turn can still use its places


def test_his_waiting_card_is_never_retired_for_a_call_that_then_gets_no_place(turn, monkeypatch):
    """Finding 6. The place is reserved first; only then is the direct path (which withdraws a card of his
    waiting for the same call) taken."""
    t = turn()
    tried = []
    real = t.box.gate._direct
    t.box.gate._direct = lambda name, args: tried.append(name) or real(name, args)
    monkeypatch.setattr(job_chain, "grant", lambda *a, **k: False)   # another call took the last place meanwhile
    assert t.call(START, FOLLOW) == ("waits for his tap", 1) and tried == []


def test_a_call_the_direct_path_refuses_gives_its_place_back(turn):
    from aerys_v2.hands_gate import Verdict

    t = turn()
    t.box.gate._direct = lambda name, args: Verdict(False, "That's already being done; it isn't done twice.")
    assert t.call(START, FOLLOW)[0] == "That's already being done; it isn't done twice."
    assert t.passes() == [] and job_chain.left(THREAD) == CHAIN_MAX and t.started == []


def test_two_turns_for_the_same_ask_share_one_count(turn):
    """Finding 7. A second return for the same ask opens while the first still has calls out: together they
    get CHAIN_MAX, not CHAIN_MAX each. And what one writes, the other sees at once."""
    t = turn()
    other = "home-return:run-8"
    job_chain.open_chain(other, root="root-1", used=0, count=lambda: t.ledger.chain_used(OWNER, "root-1"))
    try:
        assert t.call(START, FOLLOW) == ("ran", 0)                    # written: the other turn's count sees it
        assert job_chain.left(other) == CHAIN_MAX - 1
        assert job_chain.grant(other, START, {**FOLLOW, "description": "b"}) is True      # reserved, not yet written
        assert job_chain.left(THREAD) == CHAIN_MAX - 2
        assert job_chain.grant(other, START, {**FOLLOW, "description": "c"}) is True
        assert job_chain.left(THREAD) == 0 and job_chain.left(other) == 0
        assert t.call(START, {**FOLLOW, "description": "d"}) == ("waits for his tap", 1)
        assert "follow-ups" in t.card()
    finally:
        job_chain.close_chain(other)


def test_a_count_that_stops_being_readable_mid_turn_passes_nothing(turn):
    t = turn()
    t.ledger.chain_used = lambda owner, root: (_ for _ in ()).throw(ConnectionError("db away"))
    assert job_chain.left(THREAD) == 0 and t.call(START, FOLLOW) == ("waits for his tap", 1)


def test_his_change_to_one_follow_up_does_not_hand_the_ask_its_places_back(turn):
    """Finding 8. Two follow-ups used all three places; he then changes one of them himself. That one begins
    its own count, and the ask it came from is still used up."""
    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    ledger.save(OWNER, {"root-1": record(**{ASKED_ON: "discord"}),
                        "c1": {**record("c1", status="running"), CHAIN_ROOT: "root-1", CHAIN_STEPS: 1},
                        "c2": {**record("c2", status="running"), CHAIN_ROOT: "root-1", CHAIN_STEPS: 2}})
    assert ledger.chain_used(OWNER, "root-1") == CHAIN_MAX
    ledger.save(OWNER, keep_asked_on({"c2": record("c2", status="running")}, ledger.load(OWNER), "discord", his=True))
    assert ledger.chain_used(OWNER, "root-1") == CHAIN_MAX and sorted(ledger.chain_ids(OWNER, "root-1")) == ["c1", "root-1"]
    t = turn(ledger=ledger)
    assert t.left == 0 and t.call(START, FOLLOW) == ("waits for his tap", 1)
    assert t.call(UPDATE, {"task_id": "c2", "message": "x"})[0] == "waits for his tap"   # c2 is no longer this ask's


def test_his_own_change_to_the_job_he_asked_for_is_a_new_ask_with_a_fresh_count(turn):
    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    ledger.save(OWNER, {"root-1": record(**{ASKED_ON: "discord"}),
                        "c1": {**record("c1"), CHAIN_ROOT: "root-1", CHAIN_STEPS: CHAIN_MAX}})
    ledger.save(OWNER, keep_asked_on({"root-1": record(status="running")}, ledger.load(OWNER), "discord", his=True))
    t = turn(ledger=ledger)
    assert t.left == CHAIN_MAX and t.call(START, FOLLOW) == ("ran", 0)
    assert t.rows()["new-1"][CHAIN_ROOT] == "root-1#1" and ledger.chain_used(OWNER, "root-1") == CHAIN_MAX
    assert t.call(UPDATE, {"task_id": "c1", "message": "x"})[0] == "waits for his tap"   # the earlier ask's job


# --- the writers of a job's record, each run for real (the review: the old test only called the helper) -----------

def test_a_check_through_the_ledger_keeps_the_count(turn):
    marks = {CHAIN_ROOT: "root-1", CHAIN_STEPS: 2, CHAIN_SPENT: {"old": 1}, CHAIN_ASK: 2}
    chained = {**record("f1", status="running"), **marks}
    t = turn(records=[record(**{ASKED_ON: "discord"}), chained])
    t.call("check_async_task", {"task_id": "f1"})
    row = t.rows()["f1"]
    assert row["run_id"] != chained["run_id"]                          # the stand-in rebuilt the record without them
    assert {k: row[k] for k in marks} == marks


def test_the_record_closer_and_the_brains_rewrite_request_keep_the_count():
    from datetime import timedelta

    from aerys_v2.home_notices import Job, record_closer_for, rewrite_sender_for
    from test_home_job_return import a_notice, ledger_with

    def official_update(task_id, message, runtime):                    # rebuilds the record, official fields only
        old = runtime.state["async_tasks"][task_id]
        return Command(update={"async_tasks": {task_id: {**{k: v for k, v in old.items() if k in OFFICIAL},
                                                         "run_id": "run-new", "status": "running"}}})

    marks = {CHAIN_ROOT: "root-1", CHAIN_STEPS: 2, CHAIN_SPENT: {"old": 1}, CHAIN_ASK: 2}
    ledger = ledger_with()
    ledger.rows["task-1"][1].update(marks)
    send = rewrite_sender_for(None, SimpleNamespace(middleware=[SimpleNamespace(tools=[SimpleNamespace(name=UPDATE, func=official_update)])]), ledger)
    assert send(a_notice(), Job(task="t", result="r"), NOW) == "sent"
    sent = ledger.rows["task-1"][1]
    assert sent["run_id"] == "run-new" and {k: sent[k] for k in marks} == marks
    ledger = ledger_with(status="running")
    ledger.rows["task-1"][1].update(marks)
    assert record_closer_for(ledger)(a_notice(), NOW + timedelta(minutes=1)) == "closed"
    closed = ledger.rows["task-1"][1]
    assert closed["status"] == "success" and {k: closed[k] for k in marks} == marks


def test_his_tap_on_a_change_runs_through_the_real_executor_and_resets_only_with_the_his_mark(turn):
    """The review: the START version of this test passed with the reset removed. A change to a job that
    already carries a count is the case that can fail."""
    chained = {**record("f1", status="running"), CHAIN_ROOT: "root-1", CHAIN_STEPS: 2}
    t = turn(records=[record(**{ASKED_ON: "discord"}), chained])
    t.read = ["search_web"]                                          # she read a page: this one needs him
    assert t.call(UPDATE, {"task_id": "f1", "message": "one more pass"}) == ("waits for his tap", 1)
    t.box.gate.executors[HOME_JOB] = home_job_executor(SimpleNamespace(tools=[SimpleNamespace(
        name=UPDATE, func=lambda *, task_id, message, runtime: Command(update={"async_tasks": {task_id: record(task_id, status="running")}}))]),
        t.ledger, OWNER)
    t.box.tap()
    t.box.watcher.tick()
    assert CHAIN_ROOT not in t.rows()["f1"] and t.rows()["f1"][CHAIN_SPENT] == {"root-1": 2}


# --- the whole path, and what the pass does NOT cover ---------------------------------------------------------------

@pytest.mark.parametrize("verdict,turns,left", [("clean", 1, CHAIN_MAX), ("unknown", 0, None), ("instructions", 0, None),
                                                ("a-word-the-screen-never-says", 1, None)])
def test_only_a_report_the_screen_read_as_clean_opens_a_pass_through_the_real_worker(verdict, turns, left):
    """The worker's own path: screen -> (clean only) her turn -> open_follow_ups. A report in doubt, or one
    that reads like orders, never reaches a turn that could pass anything."""
    from aerys_v2.home_notices import Job, Returns, return_turn_for
    from test_home_job_return import EARLIER, SETTINGS, Back, HisThread
    from test_home_notices import note

    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    seen = {"turns": 0}

    def invoke(state, config):
        thread = config["configurable"]["thread_id"]
        seen.update(turns=seen["turns"] + 1, left=job_chain.left(thread))
        return {"messages": [*state["messages"], AIMessage(content="Done.")]}

    real_turn = return_turn_for(SETTINGS, HisThread(EARLIER), SimpleNamespace(return_graph=SimpleNamespace(invoke=invoke)), ledger)
    h = Back(verdicts=(verdict,))
    h.notices.returns = Returns(screen=h.screen, turn=lambda n, j, r, spoken=True: real_turn(n, j, r), send_back=h.send_back_leg)
    payload = note()
    ledger.save(OWNER, {"root-1": record(thread=payload["thread_id"], **{ASKED_ON: "discord"})})
    h.notices.receive(payload)
    h.notices.tick()
    assert (seen["turns"], seen.get("left")) == (turns, left)
    assert job_chain.take_clean(payload["run_id"]) is False and not any(not c["closed"] for c in job_chain._OPEN.values())


def test_an_open_pass_covers_home_jobs_only_everything_that_reaches_people_still_waits():
    from test_home_job_return import run_one

    thread = "home-return:table"
    job_chain.open_chain(thread, root="root-1", used=0)
    try:
        out, rows, ran, sent, _ = run_one([
            ("email", "send_email", {"to": "someone@example.test", "subject": "hi", "body": "the result"}),
            ("friend", "send_message", {"to": "friend_b", "text": "hello"}),
            ("sticky", "sticky_note", {"value": "note"})])
        assert out == {"email": "waits for his tap", "friend": "waits for his tap", "sticky": "waits for his tap"}
        assert rows == 3 and sent == [] and "send_email" not in ran and job_chain.left(thread) == CHAIN_MAX
    finally:
        job_chain.close_chain(thread)


def test_a_stop_is_not_a_follow_up_and_takes_no_place(turn):
    t = turn(records=[record(status="running", **{ASKED_ON: "discord"})])
    out, cards = t.call("cancel_async_task", {"task_id": "root-1"})
    assert (out, cards) == EXPECTED_STOP, (out, cards)
    assert t.passes() == [] and job_chain.left(THREAD) == CHAIN_MAX and CHAIN_STEPS not in t.rows()["root-1"]


EXPECTED_STOP = ("waits for his tap", 1)        # a stop from her own turn is his to approve, as before


# --- the second review (11/29): one more hole, and what it called weak ----------------------------------------------

def test_the_job_he_asked_for_belongs_to_an_ask_only_while_that_is_the_ask_it_is_on(turn):
    """He changed the first job himself after it had a follow-up: the job is a new ask now. The old ask's
    follow-up, coming back later, may not change it with no card (it is not the old ask's any more); a
    follow-up of the NEW ask may."""
    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    ledger.save(OWNER, {"root-1": {**record(status="running", **{ASKED_ON: "discord"}), CHAIN_ASK: 1},
                        "c1": {**record("c1", thread=JOB_THREAD + "-c1"), CHAIN_ROOT: "root-1", CHAIN_STEPS: 1},
                        "n1": {**record("n1", thread=JOB_THREAD + "-n1"), CHAIN_ROOT: "root-1#1", CHAIN_STEPS: 1}})
    assert ledger.chain_ids(OWNER, "root-1") == ["c1"] and sorted(ledger.chain_ids(OWNER, "root-1#1")) == ["n1", "root-1"]
    old = Turn(ledger=ledger, clean=False)
    job_chain.screened_clean(RUN)
    old.left = open_follow_ups(ledger, OWNER, Notice(id=4, run_id=RUN, thread_id=JOB_THREAD + "-c1", status="success", received_at=NOW), THREAD)
    try:
        assert old.left == CHAIN_MAX - 1
        assert old.call(UPDATE, {"task_id": "root-1", "message": "x"}) == ("waits for his tap", 1)
        assert CHAIN_ROOT not in old.rows()["root-1"] and old.started == []
    finally:
        old.close()
    job_chain.screened_clean(RUN)
    assert open_follow_ups(ledger, OWNER, Notice(id=5, run_id=RUN, thread_id=JOB_THREAD + "-n1", status="success", received_at=NOW), THREAD) == CHAIN_MAX - 1
    try:
        assert old.call(UPDATE, {"task_id": "root-1", "message": "x"}) == ("ran", 0)
        assert old.rows()["root-1"][CHAIN_ROOT] == "root-1#1" and old.rows()["root-1"][CHAIN_ASK] == 1
    finally:
        job_chain.close_chain(THREAD)


def test_a_job_that_went_but_could_not_be_written_down_still_counts_on_that_turn(turn):
    t = turn()
    real = t.ledger.save
    t.ledger.save = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("db away"))
    out = t.call(START, FOLLOW)[0]
    t.ledger.save = real
    assert "Started." in out and t.started and t.ledger.chain_used(OWNER, "root-1") == 0   # it ran; no record has it
    assert job_chain.left(THREAD) == CHAIN_MAX - 1 and t.passes() == []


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


def test_many_calls_at_once_get_exactly_the_places_there_are():
    import threading

    ledger = MemoryHomeTaskLedger(clock=lambda: NOW)
    X = "home-return:many"
    job_chain.open_chain(X, root="root-1", used=1, count=lambda: ledger.chain_used(OWNER, "root-1") + 1)
    got = []
    try:
        threads = [threading.Thread(target=lambda i=i: got.append(job_chain.grant(X, START, {**FOLLOW, "description": str(i)})))
                   for i in range(12)]
        [th.start() for th in threads]
        [th.join() for th in threads]
        assert sorted(got) == [False] * 10 + [True] * 2 and job_chain.left(X) == 0
    finally:
        job_chain.close_chain(X)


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
    assert out.update["messages"][0].content == "Started." and t.passes() == []
    assert t.rows()["new-1"][CHAIN_ROOT] == "root-1" and job_chain.left(THREAD) == CHAIN_MAX - 1


def test_keep_going_on_a_job_is_never_hers_to_give_on_a_job_return_even_with_a_pass_open(turn):
    """"Keep going" saves the record as HIS change (a fresh count). From her own turn that would make the
    chain endless, so it must stay refused there whatever the pass allows."""
    from langchain.tools import ToolRuntime

    from aerys_v2.home_jobs import continue_home_job_tool
    from aerys_v2.wakeups import fenced

    chained = {**record("f1", status="running"), CHAIN_ROOT: "root-1", CHAIN_STEPS: 2}
    t = turn(records=[record(**{ASKED_ON: "discord"}), chained])
    ran = []
    tool_ = continue_home_job_tool(url="http://home.invalid", token="t", ledger=t.ledger, owner_person_id=OWNER,
                                   subagents=SimpleNamespace(tools=[SimpleNamespace(
                                       name=UPDATE, func=lambda **kw: ran.append(kw) or Command(update={"async_tasks": {"f1": record("f1")}}))]))
    config = {"configurable": {"thread_id": THREAD, "identity": return_identity(OWNER), "outside_text": {"origin": [HOME_JOB_RETURN]}}}
    rt = ToolRuntime(state={"messages": []}, context=None, stream_writer=lambda *_: None, store=None, tool_call_id="c", config=config)
    out = tool_.func(task_id="f1", runtime=rt)
    assert str(out).startswith("NOT DONE") and ran == []
    assert t.rows()["f1"] == chained and job_chain.left(THREAD) == CHAIN_MAX - 2 and t.passes() == []
    assert fenced("continue_home_job", {"task_id": "f1"}) and return_identity(OWNER).get("unattended") is True
