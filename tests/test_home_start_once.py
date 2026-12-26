"""A start or a change of a home job whose answer got lost (#335 reviews, 12/26): it is one job, it is on his list in every process
of hers, and when nobody can say what became of it she says that, never that it failed.

Through her real loop, the official tools and the real SDK client; Line is the road to her home server, which loses answers. With
USES_IDS the server behind it makes a job under the id it is given, as home/server.py does; without, it is one from before that."""

from __future__ import annotations

import asyncio
import gc
import re
import weakref
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage
from test_home_checkin import setup_job
from test_home_jobs import (DM_THREAD, OWNER, START, TEXT, TOKEN, UNSURE, VOICE_THREAD, Box, _ledger_request, call,
                            home, tool_texts)

from aerys_v2 import home_jobs
from aerys_v2.hands_gate import CARD_GONE
from aerys_v2.home_jobs import CHANGE_UNSURE, EXTEND_UNSURE, START_UNSURE, UNKNOWN
from aerys_v2.outside_guard import unwrap_outside

LOST = httpx.RemoteProtocolError("Server disconnected without sending a response.")
NO = "Failed to launch async subagent 'home': "
THREADS, RUNS, ASK, EXTEND = "POST /threads$", "POST .*/runs$", "GET .*/runs/", "POST .*/extend$"


@pytest.fixture(autouse=True)
def she_asks_once(monkeypatch):
    monkeypatch.setattr(home_jobs, "ASK_S", 0.2)


class Line:
    def __init__(self, home, *, uses_ids=True):
        self.serve, self.sent, self.looks = home.handler, [], []
        self.lose, self.how, self.then_down, self.away, self.down = [], LOST, False, 99, 0      # DOWN: how many tries find nobody there
        self.drop = False                                          # what is lost next never got there at all
        self.paused, self.extended = False, 0
        home.uses_ids, home.handler = uses_ids, self

    def __call__(self, request):
        path, what = request.url.path, f"{request.method} {request.url.path}"
        if self.down:
            self.down -= 1
            raise httpx.ConnectError("connection refused")
        lost = bool(self.lose) and re.match(self.lose[0], what)
        if path.endswith("/extend") and not (lost and self.drop):
            answer = httpx.Response(200 if self.paused else 409, json={})
            self.extended += self.paused
            self.paused = False
        else:
            (self.looks if request.method != "POST" else self.sent).append((path, request.headers.get("x-home-start")))
            assert request.headers["authorization"] == f"Bearer {TOKEN}"
            answer = None if lost and self.drop else self.serve(request)
        if lost:
            self.lose.pop(0)
            self.down = self.away if self.then_down else 0
            raise self.how
        return answer


def turn(b, name, args, on_loop=False):
    """What she is told. Her own loop is sync; ON_LOOP goes through the async side of the same middleware and tool."""
    if not on_loop:
        return unwrap_outside(tool_texts(b.turn([call(name, args), AIMessage(content="Said.")], TEXT)[0])[0])
    ledger, gate, subagents = b.jobs.middleware[:3]
    official = next(t for t in subagents.tools if t.name == name)

    async def tool(request):
        return await official.coroutine(**args, runtime=request.runtime)

    request = _ledger_request(TEXT, name, args, thread=DM_THREAD)
    result = asyncio.run(ledger.awrap_tool_call(request, lambda r: gate.awrap_tool_call(r, tool)))
    return result if isinstance(result, str) else result.update["messages"][0].content


def statuses(home):
    return [r["status"] for r in home.runs.values()]


def on_record(b):
    (job,) = b.ledger.load(OWNER).values()
    return job


@pytest.mark.parametrize("on_loop", [False, True])
@pytest.mark.parametrize("lost", [THREADS, RUNS])
@pytest.mark.parametrize("how", [LOST, httpx.ReadTimeout("timed out"), httpx.ReadError("reset")])
def test_a_start_whose_answer_was_lost_is_one_job_and_on_his_list(home, on_loop, lost, how):
    b, line = Box(), Line(home)
    line.lose, line.how = [lost], how
    said = turn(b, "start_async_task", START, on_loop)
    (run,), (thread,) = home.runs, home.threads
    job = on_record(b)
    assert said == f"Launched async subagent. task_id: {thread}" and statuses(home) == ["running"]
    assert (job["task_id"], job["thread_id"], job["run_id"]) == (thread, thread, run) and {i for _, i in line.sent} == {run}
    assert (job["status"], job["agent_name"], job["asked_on"]) == ("running", "home", "discord")
    assert home.created("run")[0][2]["input"]["messages"] == [{"role": "user", "content": START["description"]}]
    assert "status: running" in turn(b, "list_async_tasks", {})            # and the official tools read that record


@pytest.mark.parametrize("on_loop", [False, True])
@pytest.mark.parametrize("drop", [False, True])
def test_a_change_whose_answer_was_lost_reaches_the_job_once(home, on_loop, drop):
    b, line = Box(), Line(home)
    turn(b, "start_async_task", START, on_loop)
    line.lose, line.drop = [RUNS], drop
    change = {"task_id": on_record(b)["task_id"], "message": "Make it blue."}
    assert turn(b, "update_async_task", change, on_loop) == f"Updated async subagent. task_id: {change['task_id']}"
    assert statuses(home) == ["interrupted", "running"] and on_record(b)["run_id"] == list(home.runs)[1]
    assert (on_record(b)["agent_name"], on_record(b)["asked_on"]) == ("home", "discord")
    body = home.created("run")[-1][2]
    assert body["multitask_strategy"] == "interrupt" and body["input"]["messages"] == [{"role": "user", "content": "Make it blue."}]


@pytest.mark.parametrize("lost", [[RUNS, ASK], [THREADS, RUNS], [THREADS, ASK, RUNS]])
def test_one_lost_answer_after_another_is_still_one_job_that_started(home, monkeypatch, lost):
    monkeypatch.setattr(home_jobs, "ASK_S", 3.0)
    b, line = Box(), Line(home)
    line.lose = list(lost)
    assert "Launched" in turn(b, "start_async_task", START)
    assert not line.lose and statuses(home) == ["running"] and on_record(b)["status"] == "running"


@pytest.mark.parametrize("gone", ["nobody there", "a proxy that says 502"])
def test_a_home_machine_that_is_just_restarting_is_waited_for(home, monkeypatch, gone):
    monkeypatch.setattr(home_jobs, "ASK_S", 3.0)
    b, line = Box(), Line(home)
    answers = [httpx.Response(502), httpx.Response(502)]
    if gone == "nobody there":
        line.lose, line.then_down, line.away = [RUNS], True, 1
    else:                                   # it says so to the start itself, which did get there, and to the first question
        def proxy(request):
            answer = line(request)
            return answers.pop() if re.search("/runs", request.url.path) and answers else answer
        home.handler = proxy
    assert "Launched" in turn(b, "start_async_task", START) and statuses(home) == ["running"]


def test_a_job_that_ended_before_its_answer_was_found_is_not_on_record_as_running(home):
    b, line = Box(), Line(home)
    line.lose, line.how = [RUNS], httpx.ReadTimeout("timed out")
    serve = line.serve
    line.serve = lambda request: (serve(request), home.finish())[0]
    assert "Launched" in turn(b, "start_async_task", START) and on_record(b)["status"] == "success"


def test_the_question_ends_in_time_however_the_home_machine_is_silent(monkeypatch):
    now, given = [100.0], []
    monkeypatch.setattr(home_jobs, "ASK_S", 9.0)
    monkeypatch.setattr(home_jobs, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))
    def silent(timeout):
        given.append(timeout)
        now[0] += 2 * timeout              # it takes all it may to connect, and again to say nothing
        raise httpx.ReadTimeout("timed out")
    assert home_jobs._insist(silent) is None and now[0] <= 109.0 and given == [2.0, 2.0]
    now[0] = 100.0
    assert home_jobs._insist(silent, 3.0) is None and now[0] <= 103.0


# --- nobody can say what became of it --------------------------------------------------------------------------


@pytest.mark.parametrize("on_loop", [False, True])
def test_a_start_nobody_can_account_for_is_on_record_in_every_process_of_hers(home, on_loop):
    """Review 3: it was kept in the memory of the process that sent it, and Discord's list was empty after his tap by voice."""
    b, line = Box(), Line(home)
    discord = Box(ledger=b.ledger)
    line.lose, line.then_down = [RUNS], True
    assert turn(b, "start_async_task", START, on_loop) == START_UNSURE
    job = on_record(b)
    assert (job["status"], job["agent_name"], job["asked_on"]) == (UNKNOWN, "home", "discord")
    line.down = 0
    for process in (discord, b):
        said = turn(process, "list_async_tasks", {}, on_loop)
        assert "1 tracked task" in said and job["task_id"] in said and "status: running" in said and "never" not in said
    assert on_record(b)["status"] == "running" and statuses(home) == ["running"]


@pytest.mark.parametrize("name, args, says", [("check_async_task", {}, '"status": "running"'), ("cancel_async_task", {}, "Cancelled"),
                                              ("update_async_task", {"message": "Make it blue."}, "Updated")])
def test_the_ordinary_tools_work_on_it_from_another_process(home, name, args, says):
    b, line = Box(), Line(home)
    line.lose, line.then_down = [RUNS], True
    turn(b, "start_async_task", START)
    line.down = 0
    assert says in turn(Box(ledger=b.ledger), name, {"task_id": on_record(b)["task_id"], **args})
    assert statuses(home) == {"check_async_task": ["running"], "cancel_async_task": ["cancelled"],
                              "update_async_task": ["interrupted", "running"]}[name]


def test_it_stays_on_the_list_however_long_nobody_looked(home):
    b, line = Box(), Line(home)
    line.lose, line.then_down = [RUNS], True
    turn(b, "start_async_task", START)
    old = "2026-11-01T10:00:00Z"
    b.ledger.save(OWNER, {on_record(b)["task_id"]: {**on_record(b), "created_at": old, "last_updated_at": old}})
    line.down = 0
    assert "1 tracked task" in turn(b, "list_async_tasks", {})


def test_while_her_home_machine_is_away_it_stays_not_known(home):
    b, line = Box(), Line(home)
    line.lose, line.then_down = [RUNS], True
    turn(b, "start_async_task", START)
    said = turn(b, "list_async_tasks", {})
    assert f"status: {UNKNOWN}" in said and "never" not in said and on_record(b)["status"] == UNKNOWN


@pytest.mark.parametrize("look", ["list_async_tasks", "check_async_task"])
def test_a_start_that_never_got_there_is_said_once_her_home_machine_can(home, look):
    b, line = Box(), Line(home)
    line.lose, line.then_down, line.drop = [THREADS], True, True
    assert turn(b, "start_async_task", START) == START_UNSURE
    line.down, tid = 0, on_record(b)["task_id"]
    said = turn(Box(ledger=b.ledger), look, {"task_id": tid} if look == "check_async_task" else {})
    assert f"Job {tid} never got to the home machine: nothing was started" in said and not home.runs
    assert on_record(b)["status"] == "error" and "never" not in turn(b, "list_async_tasks", {})       # said once, and over


@pytest.mark.parametrize("on_loop", [False, True])
@pytest.mark.parametrize("came", [True, False])
def test_a_change_nobody_can_account_for_settles_at_the_next_look(home, on_loop, came):
    b, line = Box(), Line(home)
    turn(b, "start_async_task", START, on_loop)
    tid, first = on_record(b)["task_id"], on_record(b)["run_id"]
    line.lose, line.then_down, line.drop = [RUNS], True, not came
    assert turn(b, "update_async_task", {"task_id": tid, "message": "Make it blue."}, on_loop) == CHANGE_UNSURE
    assert on_record(b)["status"] == UNKNOWN and on_record(b)["run_id"] != first and on_record(b)["asked_on"] == "discord"
    assert turn(b, "update_async_task", {"task_id": tid, "message": "And the header."}, on_loop).startswith("Failed to update")  # away
    line.down = 0
    said = turn(b, "check_async_task", {"task_id": tid}, on_loop)
    assert '"status": "running"' in said and ("The last change to job" in said) is not came
    assert on_record(b)["status"] == "running" and on_record(b)["run_id"] == list(home.runs)[-1]
    assert statuses(home) == (["interrupted", "running"] if came else ["running"])


def test_a_change_after_a_change_nobody_could_account_for_goes_back_to_the_run_that_was(home):
    b, line = Box(), Line(home)
    turn(b, "start_async_task", START)
    tid, first = on_record(b)["task_id"], on_record(b)["run_id"]
    line.then_down, line.drop = True, True
    for words in ("Make it blue.", "Make it red."):
        line.lose, line.down = [RUNS], 0
        assert turn(b, "update_async_task", {"task_id": tid, "message": words}) == CHANGE_UNSURE
    line.down = 0
    assert '"status": "running"' in turn(b, "check_async_task", {"task_id": tid}) and on_record(b)["run_id"] == first


@pytest.mark.parametrize("on_loop", [False, True])
def test_a_home_server_from_before_the_ids_never_gets_it_twice(home, on_loop):
    b, line = Box(), Line(home, uses_ids=False)
    line.lose = [RUNS]
    assert turn(b, "start_async_task", START, on_loop) == START_UNSURE
    assert len(line.sent) == 2 and statuses(home) == ["running"] and b.ledger.load(OWNER) == {}
    assert "Launched" in turn(b, "start_async_task", {**START, "description": "Something else"}, on_loop)
    line.lose = [RUNS]
    assert turn(b, "update_async_task", {"task_id": "t-2", "message": "Make it blue."}, on_loop) == CHANGE_UNSURE
    assert statuses(home) == ["running", "interrupted", "running"] and on_record(b)["run_id"] == "r-2"


def test_a_job_he_tapped_is_one_job_too_or_he_hears_that_nobody_knows(home):
    b, line = Box(), Line(home)
    told = []
    b.jobs.watcher.owner_notice = lambda key, text: told.append(text)
    def tapped(what):
        b.turn([call("start_async_task", {**START, "description": what}), AIMessage(content="Asked him.")], UNSURE, thread=VOICE_THREAD)
        (row,) = b.actions.waiting()
        b.tap(row.approval_id)
        line.lose = [RUNS]
        return b.jobs.watcher.tick()
    assert tapped("Build a page")["done"] == 1 and on_record(b)["status"] == "running" and not told
    line.then_down = True
    assert tapped("Sort the photos")["failed"] == 1
    for text in (told[0], b.notes[-1][1]):
        assert START_UNSURE.rstrip(".") + "." in text and "didn't go through" not in text and "didn't take" not in text
    line.down = 0
    said = turn(Box(ledger=b.ledger), "list_async_tasks", {})
    assert "2 tracked task" in said and said.count("status: running") == 2


def test_a_card_that_went_for_a_start_nobody_can_account_for_is_said_too(home):
    b, line = Box(), Line(home)
    b.turn([call("start_async_task", START), AIMessage(content="Asked him.")], UNSURE, thread=VOICE_THREAD)
    line.lose, line.then_down = [RUNS], True
    assert turn(b, "start_async_task", START) == START_UNSURE + CARD_GONE and on_record(b)["status"] == UNKNOWN


# --- keep going, and stop --------------------------------------------------------------------------------------


@pytest.mark.parametrize("lost", [[EXTEND], [RUNS], [EXTEND, EXTEND, RUNS]])
def test_one_keep_going_is_enough_whatever_answer_is_lost(home, monkeypatch, lost):
    monkeypatch.setattr(home_jobs, "ASK_S", 3.0)
    b, tid, line = paused_job(home, monkeypatch)
    line.lose = list(lost)
    assert "Updated" in turn(b, "continue_home_job", {"task_id": tid})
    assert statuses(home) == ["check_in", "running"] and line.extended == 1 and not line.lose


@pytest.mark.parametrize("on_the_way", [False, True])
def test_a_keep_going_that_a_proxy_answered_with_502_is_not_called_undone(home, monkeypatch, on_the_way):
    monkeypatch.setattr(home_jobs, "ASK_S", 3.0)
    b, tid, line = paused_job(home, monkeypatch)
    answers = [httpx.Response(502)]
    def proxy(request):
        answer = line(request) if on_the_way or not answers else None
        return answers.pop() if answers else answer
    home.handler = proxy
    assert "Updated" in turn(b, "continue_home_job", {"task_id": tid}) and line.extended == 1


def test_a_keep_going_whose_time_nobody_can_account_for_can_be_said_again(home, monkeypatch):
    b, tid, line = paused_job(home, monkeypatch)
    line.lose, line.then_down = [EXTEND], True
    assert turn(b, "continue_home_job", {"task_id": tid}) == EXTEND_UNSURE
    line.down = 0
    assert "Updated" in turn(b, "continue_home_job", {"task_id": tid})
    assert statuses(home) == ["check_in", "running"] and line.extended == 1


@pytest.mark.parametrize("then", ["check_async_task", "continue_home_job", None])
def test_after_a_keep_going_nobody_can_account_for_stop_still_stops_it(home, monkeypatch, then):
    """Review 3: her record named the paused run, she said "Cancelled", and the job ran on with its new time and money."""
    b, tid, line = paused_job(home, monkeypatch)
    line.lose, line.then_down = [RUNS], True
    assert turn(b, "continue_home_job", {"task_id": tid}) == CHANGE_UNSURE
    line.down = 0
    if then == "continue_home_job":
        b.ledger.rows[tid] = (OWNER, {**on_record(b), "run_id": "r-1", "status": "check_in"})     # as an older brain left it
        assert turn(b, then, {"task_id": tid}) == "NOT DONE: that job isn't waiting at a check-in."
    elif then:
        assert '"status": "running"' in turn(b, then, {"task_id": tid})
    if then:
        assert (on_record(b)["run_id"], on_record(b)["status"]) == (list(home.runs)[1], "running")
    assert turn(b, "cancel_async_task", {"task_id": tid}).startswith("Cancelled")
    assert "running" not in statuses(home) and on_record(b)["status"] == "cancelled"


@pytest.mark.parametrize("stands", ["running", "success", "error", "cancelled"])
def test_keep_going_starts_nothing_on_a_job_that_isnt_paused(home, monkeypatch, stands):
    b, tid, line = paused_job(home, monkeypatch)
    line.paused, home.runs["r-1"]["status"] = False, stands
    assert turn(b, "continue_home_job", {"task_id": tid}) == "NOT DONE: that job isn't waiting at a check-in."
    assert len(home.runs) == 1 and on_record(b)["status"] == stands


def paused_job(home, monkeypatch):
    b, tid, _ = setup_job(home, monkeypatch)
    line = Line(home)
    line.paused, home.runs["r-1"]["status"] = True, "check_in"
    plain = httpx.Client(transport=httpx.MockTransport(lambda request: home.handler(request)))
    monkeypatch.setattr(httpx, "get", plain.get)
    monkeypatch.setattr(httpx, "post", plain.post)
    return b, tid, line


# --- what is not lost ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("on_loop", [False, True])
@pytest.mark.parametrize("code", [400, 409, 429])
def test_an_answer_that_says_no_is_not_tried_again(home, code, on_loop):
    b, line = Box(), Line(home)
    serve = line.serve
    line.serve = lambda r: httpx.Response(code, json={"detail": "no"}) if r.url.path.endswith("/runs") else serve(r)
    assert turn(b, "start_async_task", START, on_loop) == NO + "no" and len(line.sent) == 2 and not line.looks
    line.lose = [THREADS]                            # and so when only the thread's answer was lost
    assert turn(b, "start_async_task", START, on_loop) == NO + f'HTTP {code} {{"detail":"no"}}'
    assert not home.runs and b.ledger.load(OWNER) == {}


def test_a_home_machine_that_is_away_isnt_asked(home):
    b, line = Box(), Line(home)
    line.how, line.lose = httpx.ConnectTimeout("timed out"), [THREADS]
    assert turn(b, "start_async_task", START) == NO + "timed out" and not line.looks and len(line.sent) == 1


def test_the_same_words_asked_twice_are_two_jobs(home):
    b, line = Box(), Line(home)
    turn(b, "start_async_task", START)
    turn(b, "start_async_task", START)
    assert len(home.runs) == 2 and len(b.ledger.load(OWNER)) == 2 and len({i for _, i in line.sent}) == 2


def test_nothing_of_one_call_is_left_for_the_next(home):
    """The watcher starts what he tapped one after the other in one thread, where a turn's calls each have their own context."""
    b, line = Box(), Line(home, uses_ids=False)
    tools = {t.name: t.func for t in b.jobs.middleware[2].tools}
    runtime = _ledger_request(TEXT, "start_async_task", START, thread=DM_THREAD).runtime
    line.lose = [RUNS]
    assert tools["start_async_task"](**START, runtime=runtime) == START_UNSURE and len(line.looks) == 1
    (job,) = tools["start_async_task"](**START, runtime=runtime).update["async_tasks"].values()
    assert len(line.looks) == 1 and len(line.sent) == 4              # this one's answer came: nothing to ask, nothing sent again
    runtime.state["async_tasks"] = {job["task_id"]: job}
    tools["check_async_task"](task_id=job["task_id"], runtime=runtime)
    tools["cancel_async_task"](task_id=job["task_id"], runtime=runtime)
    assert line.looks[1:] and {i for _, i in line.looks[1:]} == {None} and line.sent[-1] == ("/threads/t-2/runs/r-2/cancel", None)


def test_a_follow_up_of_her_own_that_nobody_can_account_for_counts_for_the_brake(home):
    from aerys_v2 import job_chain
    from test_job_chain import FOLLOW, START as NAME, Turn

    job_chain._RAN.clear()
    t, line = Turn(), Line(home)
    try:
        tools = {x.name: x.func for x in Box().jobs.middleware[2].tools}
        t._tool = lambda request: tools[NAME](**FOLLOW, runtime=request.runtime)
        line.lose, line.then_down = [RUNS], True
        assert t.call(NAME, FOLLOW)[0] == START_UNSURE and len(job_chain._RAN) == 1
        (job,) = [task for task in t.rows().values() if task["status"] == UNKNOWN]
        assert job["asked_on"] == "discord" and home.own == "1"             # told where the first one was asked; and not his word
    finally:
        t.close()
        job_chain._RAN.clear()


@pytest.mark.parametrize("on_loop", [False, True])
def test_an_id_for_every_start_leaves_no_client_behind(home, monkeypatch, on_loop):
    import deepagents.middleware.async_subagents as official

    made = []
    for name in ("get_sync_client", "get_client"):
        def tracked(*, _make=getattr(official, name), **kw):
            client = _make(**kw)
            made.append(weakref.ref(client))
            return client
        monkeypatch.setattr(official, name, tracked)
    b = Box()
    Line(home)
    for _ in range(3):
        assert "Launched" in turn(b, "start_async_task", START, on_loop)
    gc.collect()
    assert len(made) == 3 and [ref() for ref in made] == [None] * 3
